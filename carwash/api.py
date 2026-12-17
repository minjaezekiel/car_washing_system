"""HTTP API and the operator GUI.

FastAPI, with a plain HTML/CSS/JS front end and no build step. That combination is the
long-term-support choice: there is no npm tree to rot, no framework migration due every
two years, and the whole GUI is three static files a maintainer can read.

The browser gets the live camera as MJPEG (``<img src="/api/stream.mjpg">``), which needs
no JavaScript, no WebRTC negotiation and no codec support beyond JPEG, and degrades to a
still image on a bad connection instead of failing.

Everything the GUI can do is also a documented REST endpoint, so a till, an accounting
integration or a phone app can do the same things later without touching this layer.
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               PlainTextResponse, StreamingResponse)
from fastapi.staticfiles import StaticFiles

from . import __version__
from .camera import CameraError, probe_sources
from .config import Settings, save_settings
from .currency import CURRENCIES, UnknownCurrency
from .detection import available_backends
from .models import JobStatus, PaymentStatus
from .modeldl import MODEL_REGISTRY, ModelError, verify_file
from .money import format_money
from .pipeline import Pipeline, PipelineError
from .pricing import PricingError
from .render import encode_jpeg
from .storage import Repository
from .zones import ZoneMap, save_zones

log = logging.getLogger(__name__)

__all__ = ["create_app"]

WEB_DIR = Path(__file__).parent / "web"


def _parse_day(value: str | None) -> date | None:
    if not value or value.lower() == "all":
        return None
    if value.lower() == "today":
        return datetime.now().date()
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(400, f"invalid date {value!r}; expected YYYY-MM-DD") from exc



def _connection_advice(camera: Any) -> str:
    """What to actually go and check, given how this camera is attached."""
    from .camera import infer_connection

    attached = getattr(camera, "connection", "auto") or "auto"
    if attached == "auto":
        attached = infer_connection(camera.source)
    if attached in {"wifi", "network"}:
        return ("Check the camera has power and is on the network: ping its address, and "
                "check its Wi-Fi signal and password")
    if attached == "ethernet":
        return "Check the camera's power, its cable and its switch port"
    if attached == "usb":
        return ("Check the camera is plugged in and no other program is using it — only "
                "one program can open a USB camera at a time")
    if attached == "file":
        return "Check the video file still exists at that path"
    return "Check the camera is connected and not in use by another app"

def create_app(pipeline: Pipeline, settings: Settings,
               repository: Repository | None = None) -> FastAPI:
    """Build the web application around an already-constructed pipeline."""
    repo = repository or pipeline.repository

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Startup is the caller's business: the pipeline is already running when it is
        # handed to us, so a failed camera surfaces at the command line rather than as
        # an opaque HTTP 500. On the way down, stop it so open jobs are finalised.
        yield
        pipeline.stop()

    app = FastAPI(
        title="Car Wash Monitor",
        version=__version__,
        description="Camera-driven vehicle detection, wash verification and billing.",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.settings = settings

    # -- GUI -----------------------------------------------------------------
    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index() -> HTMLResponse:
        index_file = WEB_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>GUI files are missing</h1>", status_code=500)
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    # -- status and health ----------------------------------------------------
    @app.get("/api/status", tags=["status"])
    async def status() -> dict[str, Any]:
        """Everything the dashboard polls: camera, detector, vehicles on site, totals."""
        return pipeline.status()

    @app.get("/api/health", tags=["status"])
    async def health() -> dict[str, Any]:
        # A stalled camera counts as unhealthy: the service is up but blind, which is
        # the exact state the original system reported as working.
        stalled = pipeline.is_stalled
        return {"ok": pipeline.is_running and not stalled,
                "running": pipeline.is_running,
                "stalled": stalled,
                "version": __version__}

    @app.get("/api/doctor", tags=["status"])
    async def doctor() -> dict[str, Any]:
        """Check every part that can silently fail, and say which one has.

        This endpoint exists because the original system's defining failure mode was
        running perfectly while detecting nothing. Each check reports ``ok``, a
        human-readable ``detail``, and where relevant what to do about it.
        """
        checks: list[dict[str, Any]] = []

        # Model files: the exact failure that broke the original.
        for name, spec in MODEL_REGISTRY.items():
            path = spec.path_in(settings.models_path)
            if not path.exists():
                checks.append({"name": f"model:{name}", "ok": False,
                               "detail": f"{path.name} is not installed",
                               "fix": "Run 'carwash model fetch'"})
                continue
            try:
                verify_file(path, spec)
            except ModelError as exc:
                checks.append({"name": f"model:{name}", "ok": False,
                               "detail": str(exc),
                               "fix": "Run 'carwash model fetch' to replace it"})
            else:
                checks.append({"name": f"model:{name}", "ok": True,
                               "detail": f"{path.name} verified "
                                         f"({spec.size_bytes:,} bytes, SHA-256 matches)"})

        backends = available_backends()
        checks.append({
            "name": "onnxruntime", "ok": backends["onnx"],
            "detail": "installed" if backends["onnx"] else "not installed",
            "fix": None if backends["onnx"] else "pip install onnxruntime",
        })

        detector_info = pipeline.detector.info if pipeline.detector else None
        if detector_info is None:
            checks.append({"name": "detector", "ok": False,
                           "detail": "no detector is loaded",
                           "fix": "Start the pipeline"})
        else:
            checks.append({
                "name": "detector", "ok": detector_info.classifies_vehicles,
                "detail": (f"{detector_info.backend} ({detector_info.model})"
                           + ("" if detector_info.classifies_vehicles
                              else " — " + detector_info.notes)),
                "fix": (None if detector_info.classifies_vehicles
                        else "Install a detection model for reliable results"),
            })

        camera_open = bool(pipeline.grabber and pipeline.grabber.is_open)
        camera_stats = pipeline.grabber.stats if pipeline.grabber else None
        checks.append({
            "name": "camera", "ok": camera_open,
            "detail": (f"{settings.camera.source} open at "
                       f"{camera_stats.extra.get('resolution', '?')}, "
                       f"{camera_stats.fps:.1f} fps" if camera_open and camera_stats
                       else f"{settings.camera.source} is not open"
                            + (f": {camera_stats.error}" if camera_stats
                               and camera_stats.error else "")),
            "fix": None if camera_open else _connection_advice(settings.camera),
        })

        # A camera that keeps reconnecting is working, so it is not a failure — but on
        # Wi-Fi it is the early warning for a feed that will drop out overnight.
        if camera_open and camera_stats and camera_stats.reconnects >= 3:
            attached = settings.camera.connection
            checks.append({
                "name": "camera:link", "ok": False,
                "detail": f"reconnected {camera_stats.reconnects} times since starting",
                "fix": ("Wi-Fi signal at the camera is marginal: move it, add an access "
                        "point, or run a cable" if attached == "wifi" else
                        "Check the cable and the switch port" if attached == "ethernet"
                        else "Check the camera's network link; set camera.connection to "
                             "wifi or ethernet for better advice"),
            })

        if pipeline.is_stalled:
            # A feed can hold its socket open and still deliver nothing. That looks
            # healthy from the outside and is why the original system "worked" blind.
            checks.append({
                "name": "camera:frames", "ok": False,
                "detail": (f"no new frames for over "
                           f"{settings.camera.stall_timeout_s:.0f}s — the feed is open "
                           f"but delivering nothing"),
                "fix": _connection_advice(settings.camera),
            })

        checks.append({
            "name": "zones", "ok": bool(pipeline.zones.bays),
            "detail": (f"{len(pipeline.zones)} zone(s), "
                       f"{len(pipeline.zones.bays)} wash bay(s)"),
            "fix": None if pipeline.zones.bays else
                   "Draw at least one wash bay zone; without one no wash can be detected",
        })

        try:
            version = repo.schema_version
            checks.append({"name": "database", "ok": True,
                           "detail": f"{settings.database_path.name} at schema "
                                     f"version {version}"})
        except Exception as exc:
            checks.append({"name": "database", "ok": False, "detail": str(exc),
                           "fix": "Check file permissions on the data directory"})

        try:
            rate = pipeline.catalogue.exchange_rate
            checks.append({
                "name": "pricing", "ok": True,
                "detail": (f"{len(pipeline.catalogue)} service(s), charging in "
                           f"{pipeline.catalogue.currency}"
                           + (f" at {rate} per {pipeline.catalogue.price_currency.code}"
                              if pipeline.catalogue.converts else "")),
            })
        except Exception as exc:
            checks.append({"name": "pricing", "ok": False, "detail": str(exc),
                           "fix": "Set an exchange rate for the billing currency"})

        return {"ok": all(c["ok"] for c in checks), "checks": checks}

    # -- live video -------------------------------------------------------------
    @app.get("/api/stream.mjpg", include_in_schema=False)
    async def stream(request: Request, overlay: bool = True) -> StreamingResponse:
        """Multipart MJPEG stream of the annotated camera view."""
        boundary = "frame"
        interval = 1.0 / max(1.0, settings.server.stream_fps)

        async def frames() -> Any:
            while True:
                if await request.is_disconnected():
                    break
                image = pipeline.render_frame(with_overlay=overlay)
                if image is not None:
                    payload = encode_jpeg(image, settings.server.stream_quality,
                                          settings.server.stream_width)
                    if payload:
                        yield (b"--" + boundary.encode() + b"\r\n"
                               b"Content-Type: image/jpeg\r\n"
                               b"Content-Length: " + str(len(payload)).encode()
                               + b"\r\n\r\n" + payload + b"\r\n")
                await asyncio.sleep(interval)

        return StreamingResponse(
            frames(),
            media_type=f"multipart/x-mixed-replace; boundary={boundary}",
            headers={"Cache-Control": "no-store, no-cache", "Pragma": "no-cache"},
        )

    @app.get("/api/snapshot.jpg", include_in_schema=False)
    async def snapshot(overlay: bool = True) -> Any:
        """A single annotated frame. Used by the zone editor as a still backdrop."""
        image = pipeline.render_frame(with_overlay=overlay)
        if image is None:
            raise HTTPException(503, "no camera frame is available yet")
        payload = encode_jpeg(image, 85, settings.server.stream_width)
        if payload is None:
            raise HTTPException(500, "could not encode the frame")
        from fastapi.responses import Response
        return Response(content=payload, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/snapshots/{path:path}", include_in_schema=False)
    async def saved_snapshot(path: str) -> FileResponse:
        """Serve a stored snapshot, refusing anything outside the data directory."""
        root = settings.data_path.resolve()
        target = (root / path).resolve()
        # Path traversal guard: a crafted ../ must not reach the filesystem at large.
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(404, "snapshot not found")
        return FileResponse(target, media_type="image/jpeg")

    # -- jobs ------------------------------------------------------------------
    @app.get("/api/jobs", tags=["jobs"])
    async def list_jobs(
        day: str | None = Query("today", description="YYYY-MM-DD, 'today' or 'all'"),
        status: str | None = None,
        payment: str | None = None,
        plate: str | None = None,
        limit: int = Query(200, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        """List jobs, newest first."""
        try:
            statuses = [JobStatus(s) for s in status.split(",")] if status else None
            payments = [PaymentStatus(p) for p in payment.split(",")] if payment else None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        jobs = repo.list_jobs(day=_parse_day(day), statuses=statuses,
                              payment_statuses=payments, plate=plate,
                              limit=limit, offset=offset)
        return {"jobs": [j.to_dict() for j in jobs], "count": len(jobs)}

    @app.get("/api/jobs/{job_id}", tags=["jobs"])
    async def get_job(job_id: int) -> dict[str, Any]:
        job = repo.get_job(job_id)
        if job is None:
            raise HTTPException(404, f"job {job_id} does not exist")
        return {**job.to_dict(), "events": repo.job_events(job_id)}

    @app.post("/api/jobs/{job_id}/confirm", tags=["jobs"])
    async def confirm(job_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Confirm or reject a detected wash, and price it.

        Body: ``{"washed": true, "service_code": "full", "actor": "name", "note": ""}``
        """
        if "washed" not in payload:
            raise HTTPException(400, "'washed' is required (true or false)")
        try:
            job = pipeline.confirm_wash(
                job_id, bool(payload["washed"]),
                service_code=payload.get("service_code"),
                actor=str(payload.get("actor") or "operator"),
                note=payload.get("note"))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except PricingError as exc:
            raise HTTPException(400, str(exc)) from exc
        return job.to_dict()

    @app.post("/api/jobs/{job_id}/payment", tags=["jobs"])
    async def payment_endpoint(job_id: int,
                               payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Record payment. Body: ``{"status": "paid", "method": "cash"}``"""
        try:
            job = pipeline.set_payment(
                job_id, payload.get("status", "paid"),
                method=payload.get("method"),
                actor=str(payload.get("actor") or "operator"))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return job.to_dict()

    @app.patch("/api/jobs/{job_id}", tags=["jobs"])
    async def edit_job(job_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Correct a plate, vehicle class, service or note."""
        try:
            job = pipeline.update_job(
                job_id,
                plate_number=payload.get("plate_number"),
                vehicle_class=payload.get("vehicle_class"),
                service_code=payload.get("service_code"),
                notes=payload.get("notes"),
                actor=str(payload.get("actor") or "operator"))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except PricingError as exc:
            raise HTTPException(400, str(exc)) from exc
        return job.to_dict()

    @app.post("/api/jobs/{job_id}/cancel", tags=["jobs"])
    async def cancel(job_id: int,
                     payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
        try:
            job = pipeline.cancel_job(job_id, reason=str(payload.get("reason", "")),
                                      actor=str(payload.get("actor") or "operator"))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return job.to_dict()

    # -- reporting -----------------------------------------------------------------
    @app.get("/api/summary", tags=["reporting"])
    async def summary(day: str | None = "today") -> dict[str, Any]:
        return pipeline.daily_summary(_parse_day(day))

    @app.get("/api/revenue", tags=["reporting"])
    async def revenue(days: int = Query(14, ge=1, le=365)) -> dict[str, Any]:
        rows = repo.revenue_by_day(days)
        currency = pipeline.catalogue.currency
        for row in rows:
            row["billed_display"] = format_money(row["billed_cents"], currency)
            row["collected_display"] = format_money(row["collected_cents"], currency)
        return {"days": rows, "currency": currency}

    @app.get("/api/export.csv", tags=["reporting"])
    async def export_csv(day: str | None = "all") -> PlainTextResponse:
        """Export jobs as CSV, with money as both an exact integer and a display string."""
        jobs = repo.list_jobs(day=_parse_day(day), limit=100_000)
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow([
            "ID", "Plate", "Vehicle", "Entry (UTC)", "Exit (UTC)", "On site (s)",
            "In bay (s)", "Washed", "Confirmed by human", "Service", "Amount",
            "Amount (minor units)", "Currency", "Status", "Payment", "Method", "Notes",
        ])
        for job in jobs:
            writer.writerow([
                job.id, job.plate_number or "", job.vehicle_class,
                job.entry_time.isoformat() if job.entry_time else "",
                job.exit_time.isoformat() if job.exit_time else "",
                round(job.site_seconds, 1), round(job.bay_seconds, 1),
                "yes" if job.was_washed else "no",
                "" if job.wash_confirmed is None else ("yes" if job.wash_confirmed else "no"),
                job.service_code or "",
                format_money(job.amount_due, job.currency, with_symbol=False),
                job.amount_due, job.currency,
                str(job.status), str(job.payment_status), job.payment_method or "",
                (job.notes or "").replace("\n", " "),
            ])
        return PlainTextResponse(
            buffer.getvalue(), media_type="text/csv",
            headers={"Content-Disposition":
                     f'attachment; filename="carwash-{day or "all"}.csv"'})

    # -- configuration -----------------------------------------------------------
    @app.get("/api/services", tags=["config"])
    async def services(vehicle_class: str = "car") -> dict[str, Any]:
        """The price list, priced for a vehicle class, plus currency information."""
        return {"services": pipeline.catalogue.to_list(vehicle_class),
                **pipeline.catalogue.describe()}

    @app.get("/api/currencies", tags=["config"])
    async def currencies() -> dict[str, Any]:
        return {"currencies": CURRENCIES.to_list(),
                "charge_currency": pipeline.catalogue.charge_currency.code,
                "price_currency": pipeline.catalogue.price_currency.code}

    @app.put("/api/currency", tags=["config"])
    async def set_currency(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Change the billing currency.

        Body: ``{"charge_currency": "TZS"}``. Existing jobs keep the currency they were
        priced in — repricing history at a new rate would rewrite what customers were
        actually quoted.
        """
        code = payload.get("charge_currency")
        if not code:
            raise HTTPException(400, "'charge_currency' is required")
        try:
            pipeline.catalogue.set_charge_currency(str(code))
        except UnknownCurrency as exc:
            raise HTTPException(400, str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(400, str(exc)) from exc
        settings.pricing.charge_currency = str(code).upper()
        save_settings(settings)
        return pipeline.catalogue.describe()

    @app.put("/api/rates", tags=["config"])
    async def set_rates(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Update exchange rates. Body: ``{"rates": {"TZS": "2650"}}``"""
        rates = payload.get("rates")
        if not isinstance(rates, dict) or not rates:
            raise HTTPException(400, "'rates' must be a non-empty object")
        provider = pipeline.catalogue.rate_provider
        if not hasattr(provider, "set"):
            raise HTTPException(400, "this installation's rate source is not editable")
        for code, value in rates.items():
            try:
                provider.set(str(code), str(value))
            except (ValueError, ArithmeticError) as exc:
                raise HTTPException(400, f"rate for {code}: {exc}") from exc
            settings.pricing.exchange_rates[str(code).upper()] = str(value)
        save_settings(settings)
        return pipeline.catalogue.describe()

    @app.get("/api/zones", tags=["config"])
    async def get_zones() -> dict[str, Any]:
        return {"zones": pipeline.zones.to_list()}

    @app.put("/api/zones", tags=["config"])
    async def put_zones(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Replace the zone layout. Body: ``{"zones": [{name, role, polygon}, ...]}``"""
        raw = payload.get("zones")
        if not isinstance(raw, list):
            raise HTTPException(400, "'zones' must be a list")
        try:
            zone_map = ZoneMap.from_list(raw)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(400, f"invalid zones: {exc}") from exc
        pipeline.set_zones(zone_map)
        save_zones(zone_map, settings.zones_path)
        return {"zones": zone_map.to_list()}

    @app.get("/api/cameras", tags=["config"])
    async def cameras() -> dict[str, Any]:
        """Probe for local camera devices. Slow; the GUI calls it only on demand.

        Network cameras are not probed here: finding them means waiting on a multicast
        reply, which does not belong in a page load. See ``/api/cameras/discover``.
        """
        from .camera import infer_connection
        camera = settings.camera
        return {
            "current": camera.source,
            "connection": camera.connection,
            "attached_as": (infer_connection(camera.source)
                            if camera.connection == "auto" else camera.connection),
            "devices": probe_sources(),
        }

    @app.get("/api/cameras/discover", tags=["config"])
    async def discover_cameras(
            timeout: float = Query(3.0, ge=0.5, le=15.0)) -> dict[str, Any]:
        """Find network cameras — Wi-Fi or wired — on this network, by ONVIF discovery.

        Takes a few seconds by design: it asks and then waits for whatever answers.
        """
        from .camera import discover_network_cameras
        try:
            found = await asyncio.to_thread(discover_network_cameras, timeout)
        except CameraError as exc:
            raise HTTPException(503, str(exc)) from exc
        return {
            "found": found,
            "note": ("Nothing found does not mean nothing is there: a camera on another "
                     "subnet, on guest Wi-Fi, or without ONVIF will not answer. Enter "
                     "its address by hand." if not found else
                     "A camera's video address is not always the address below — check "
                     "its manual or app if the picture does not come through."),
        }

    @app.get("/api/cameras/makes", tags=["config"])
    async def camera_makes() -> dict[str, Any]:
        """Address recipes, so nobody has to find the RTSP path in a manual."""
        from .camera import STREAM_TEMPLATES
        return {"makes": [{"brand": t.brand, "label": t.label, "port": t.port,
                           "notes": t.notes, "example": t.build(
                               "192.168.1.50", username="user", password="password")}
                          for t in STREAM_TEMPLATES.values()],
                "bluetooth": ("Bluetooth cannot carry a camera feed — it is used to pair "
                              "and configure a camera, after which the video comes over "
                              "Wi-Fi at one of the addresses above.")}

    @app.post("/api/cameras/url", tags=["config"])
    async def camera_url(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Build a stream address from a make, a host and a login."""
        from .camera import build_stream_url
        try:
            url = build_stream_url(
                str(payload.get("brand", "")), str(payload.get("host", "")),
                username=str(payload.get("username", "")),
                password=str(payload.get("password", "")),
                port=int(payload["port"]) if payload.get("port") else None,
                channel=int(payload.get("channel", 1)))
        except (CameraError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"source": url}

    @app.put("/api/camera", tags=["config"])
    async def set_camera(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        """Switch camera source. Body: ``{"source": "rtsp://...", "name": "Bay cam"}``"""
        source = payload.get("source")
        if not source:
            raise HTTPException(400, "'source' is required")
        settings.camera.source = str(source)
        if payload.get("name"):
            settings.camera.name = str(payload["name"])
        save_settings(settings)
        try:
            pipeline.stop()
            pipeline._grabber = None  # rebuilt from the new settings on start
            pipeline.start()
        except PipelineError as exc:
            raise HTTPException(400, f"could not switch camera: {exc}") from exc
        return {"camera": settings.camera.source, "running": pipeline.is_running}

    # -- control --------------------------------------------------------------------
    @app.post("/api/control/{action}", tags=["control"])
    async def control(action: str) -> dict[str, Any]:
        if action == "start":
            if not pipeline.is_running:
                try:
                    pipeline.start()
                except PipelineError as exc:
                    raise HTTPException(500, str(exc)) from exc
        elif action == "stop":
            pipeline.stop()
        elif action == "prune":
            return {"pruned_folders": pipeline.prune_snapshots()}
        else:
            raise HTTPException(400,
                                f"unknown action {action!r}; expected start, stop or prune")
        return {"running": pipeline.is_running}

    return app
