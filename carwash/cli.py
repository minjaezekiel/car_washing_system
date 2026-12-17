"""Command line interface.

``carwash run`` is what an operator's shortcut points at; the rest exists so the things
that silently broke in the original are now directly inspectable from a terminal.
"""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import DEFAULT_CONFIG_PATH, load_settings, save_settings
from .currency import CURRENCIES
from .detection import available_backends, build_detector
from .detection.base import DetectorError
from .modeldl import MODEL_REGISTRY, ModelError, ensure_model, sha256_of, verify_file
from .money import format_money
from .pipeline import Pipeline, PipelineError
from .pricing import ServiceCatalogue
from .storage import Repository
from .zones import load_zones, save_zones

log = logging.getLogger("carwash")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


def _progress(downloaded: int, total: int) -> None:
    if total <= 0:
        return
    percent = downloaded / total
    width = 34
    filled = int(width * percent)
    sys.stdout.write(
        f"\r  [{'=' * filled}{' ' * (width - filled)}] {percent:5.1%} "
        f"({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)")
    sys.stdout.flush()
    if downloaded >= total:
        sys.stdout.write("\n")


def _build(settings) -> tuple[Repository, ServiceCatalogue, Pipeline]:
    settings.ensure_dirs()
    repository = Repository(settings.database_path)
    catalogue = ServiceCatalogue.from_settings(settings.pricing)
    zones = load_zones(settings.zones_path)
    if not settings.zones_path.exists():
        save_zones(zones, settings.zones_path)
        log.info("Wrote a starter zone layout to %s — adjust it in the Setup tab",
                 settings.zones_path)
    from .plates import build_plate_reader
    pipeline = Pipeline(settings, repository, catalogue, zones,
                        plate_reader=build_plate_reader("none"))
    return repository, catalogue, pipeline


# -- commands -------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> int:
    """Start monitoring and serve the operator interface."""
    import uvicorn
    from .api import create_app

    settings = load_settings(args.config)
    if args.camera:
        settings.camera.source = args.camera
    if args.port:
        settings.server.port = args.port
    if args.host:
        settings.server.host = args.host

    _repo, _cat, pipeline = _build(settings)

    try:
        pipeline.start()
    except PipelineError as exc:
        log.error("%s", exc)
        log.error("Run 'carwash doctor' to see what is wrong.")
        return 1

    app = create_app(pipeline, settings)
    url = f"http://{settings.server.host}:{settings.server.port}/"
    print(f"\n  Car Wash Monitor {__version__}")
    print(f"  Operator interface: {url}")
    print(f"  Detector: {pipeline.detector.info.backend} "
          f"({pipeline.detector.info.model})")
    print(f"  Camera:   {settings.camera.source}")
    print("  Press Ctrl+C to stop.\n")
    if args.open_browser:
        webbrowser.open(url)

    try:
        uvicorn.run(app, host=settings.server.host, port=settings.server.port,
                    log_level=settings.log_level.lower(), access_log=False)
    except KeyboardInterrupt:  # pragma: no cover
        pass
    finally:
        pipeline.stop()
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check every part that can fail silently."""
    settings = load_settings(args.config)
    settings.ensure_dirs()
    ok = True

    print(f"Car Wash Monitor {__version__}")
    print(f"Config:  {args.config or DEFAULT_CONFIG_PATH}"
          f"{'' if (args.config or DEFAULT_CONFIG_PATH).exists() else '  (not created yet; using defaults)'}"
          if isinstance(args.config or DEFAULT_CONFIG_PATH, Path)
          else f"Config:  {args.config}")
    print(f"Data:    {settings.data_path}\n")

    backends = available_backends()
    print(f"[{'ok ' if backends['onnx'] else 'MISS'}] onnxruntime "
          f"{'installed' if backends['onnx'] else 'NOT installed (pip install onnxruntime)'}")
    ok &= backends["onnx"]

    for name, spec in MODEL_REGISTRY.items():
        path = spec.path_in(settings.models_path)
        if not path.exists():
            print(f"[MISS] model {name}: not installed → run 'carwash model fetch'")
            ok = False
            continue
        try:
            verify_file(path, spec)
        except ModelError as exc:
            print(f"[BAD ] model {name}: {exc}")
            print(f"       → run 'carwash model fetch' to replace it")
            ok = False
        else:
            print(f"[ok  ] model {name}: verified ({spec.size_bytes:,} bytes)")

    try:
        detector = build_detector(settings.detector, settings.models_path,
                                  allow_download=False)
        detector.warmup()
        info = detector.info
        flag = "ok  " if info.classifies_vehicles else "WARN"
        print(f"[{flag}] detector: {info.backend} ({info.model})"
              + ("" if info.classifies_vehicles else f" — {info.notes}"))
        detector.close()
    except DetectorError as exc:
        print(f"[BAD ] detector: {exc}")
        ok = False

    from .camera import CameraError, FrameGrabber
    try:
        grabber = FrameGrabber(settings.camera).start()
        frame = grabber.wait_for_frame(timeout=6.0)
        if frame is None:
            print(f"[BAD ] camera {settings.camera.source}: no frame within 6 s"
                  + (f" ({grabber.stats.error})" if grabber.stats.error else ""))
            ok = False
        else:
            print(f"[ok  ] camera {settings.camera.source}: "
                  f"{frame.size[0]}x{frame.size[1]}")
        grabber.stop()
    except CameraError as exc:
        print(f"[BAD ] camera: {exc}")
        ok = False

    try:
        repository = Repository(settings.database_path)
        print(f"[ok  ] database: schema version {repository.schema_version} "
              f"at {settings.database_path}")
    except Exception as exc:
        print(f"[BAD ] database: {exc}")
        ok = False

    zones = load_zones(settings.zones_path)
    if zones.bays:
        print(f"[ok  ] zones: {len(zones)} area(s), {len(zones.bays)} wash bay(s)")
    else:
        print("[BAD ] zones: no wash bay defined, so no wash can ever be detected")
        ok = False

    try:
        catalogue = ServiceCatalogue.from_settings(settings.pricing)
        detail = f"{len(catalogue)} service(s), charging in {catalogue.currency}"
        if catalogue.converts:
            detail += (f" at {catalogue.exchange_rate} per "
                       f"{catalogue.price_currency.code}")
        print(f"[ok  ] pricing: {detail}")
        for service in catalogue:
            print(f"         {service.name:22s} "
                  f"{format_money(catalogue.price_for(service.code), catalogue.currency)}")
    except Exception as exc:
        print(f"[BAD ] pricing: {exc}")
        ok = False

    print("\n" + ("All checks passed." if ok else
                  "Some checks failed — see the lines marked BAD or MISS above."))
    return 0 if ok else 1


def cmd_model(args: argparse.Namespace) -> int:
    """Fetch or verify detection models."""
    settings = load_settings(args.config)
    settings.ensure_dirs()

    if args.model_action == "list":
        for name, spec in MODEL_REGISTRY.items():
            path = spec.path_in(settings.models_path)
            state = "installed" if path.exists() else "not installed"
            print(f"{name:12s} {spec.size_bytes / 1e6:6.1f} MB  {state}")
            print(f"             {spec.description}")
            print(f"             licence: {spec.licence}")
        return 0

    name = args.name or settings.detector.model_name
    spec = MODEL_REGISTRY.get(name)
    if spec is None:
        print(f"Unknown model {name!r}. Known: {sorted(MODEL_REGISTRY)}")
        return 1

    if args.model_action == "verify":
        path = spec.path_in(settings.models_path)
        if not path.exists():
            print(f"{path} is not installed.")
            return 1
        try:
            verify_file(path, spec)
        except ModelError as exc:
            print(f"FAILED: {exc}")
            print(f"  actual SHA-256:   {sha256_of(path)}")
            print(f"  expected SHA-256: {spec.sha256}")
            return 1
        print(f"{path.name} is intact ({spec.size_bytes:,} bytes, SHA-256 matches).")
        return 0

    # fetch
    print(f"Fetching {spec.name} ({spec.size_bytes / 1e6:.1f} MB)")
    print(f"  from {spec.url}")
    try:
        path = ensure_model(spec, settings.models_path, progress=_progress)
    except ModelError as exc:
        print(f"\nFailed: {exc}")
        return 1
    print(f"Installed and verified: {path}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    """Export records as CSV to stdout or a file."""
    import csv
    from datetime import date

    settings = load_settings(args.config)
    repository = Repository(settings.database_path)
    day = date.fromisoformat(args.date) if args.date else None
    jobs = repository.list_jobs(day=day, limit=1_000_000)

    stream = open(args.output, "w", newline="", encoding="utf-8") if args.output \
        else sys.stdout
    try:
        writer = csv.writer(stream)
        writer.writerow(["ID", "Plate", "Vehicle", "Entry (UTC)", "Exit (UTC)",
                         "In bay (s)", "Washed", "Service", "Amount",
                         "Minor units", "Currency", "Status", "Payment"])
        for job in jobs:
            writer.writerow([
                job.id, job.plate_number or "", job.vehicle_class,
                job.entry_time.isoformat() if job.entry_time else "",
                job.exit_time.isoformat() if job.exit_time else "",
                round(job.bay_seconds, 1), "yes" if job.was_washed else "no",
                job.service_code or "",
                format_money(job.amount_due, job.currency, with_symbol=False),
                job.amount_due, job.currency, str(job.status), str(job.payment_status),
            ])
    finally:
        if args.output:
            stream.close()
            print(f"Wrote {len(jobs)} record(s) to {args.output}", file=sys.stderr)
    return 0


def cmd_camera(args: argparse.Namespace) -> int:
    """Find cameras, and write their addresses, without reading a manual."""
    from .camera import (STREAM_TEMPLATES, CameraError, build_stream_url,
                         discover_network_cameras, infer_connection, probe_sources)

    settings = load_settings(Path(args.config) if args.config else None)

    if args.action == "list":
        camera = settings.camera
        attached = (infer_connection(camera.source) if camera.connection == "auto"
                    else camera.connection)
        print("\n  Configured:")
        print(f"    {camera.name:16} {attached:9} {camera.source}")
        print("\n  Plugged into this machine:")
        local = probe_sources()
        for device in local:
            print(f"    {device['spec']:16} usb       "
                  f"{device.get('resolution', 'camera')}")
        if not local:
            print("    none found")
        print()
        return 0

    if args.action == "makes":
        print("\n  Address recipes for common makes. Wi-Fi and wired models of the "
              "same\n  range use the same address.\n")
        for template in STREAM_TEMPLATES.values():
            print(f"    {template.brand:12} {template.label}")
            print(f"      {template.build('CAMERA-IP', username='USER', password='PASS')}")
            if template.notes:
                print(f"      {template.notes}")
        print("\n  Bluetooth is not in this list because Bluetooth cannot carry video."
              "\n  It pairs and configures a camera; the video then comes over Wi-Fi at"
              "\n  one of the addresses above.\n")
        return 0

    if args.action == "url":
        if not args.brand or not args.host:
            print("camera url needs --brand and --host "
                  f"(makes: {', '.join(sorted(STREAM_TEMPLATES))})", file=sys.stderr)
            return 2
        try:
            url = build_stream_url(args.brand, args.host, username=args.username or "",
                                   password=args.password or "", port=args.port,
                                   channel=args.channel)
        except CameraError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(url)
        return 0

    # discover
    print(f"\n  Looking for network cameras for {args.timeout:.0f}s "
          "(Wi-Fi and wired both answer)...\n")
    found = discover_network_cameras(timeout=args.timeout)
    if not found:
        print("  None answered.\n")
        print("  That does not mean there are none. A camera will not answer if it is")
        print("  on another subnet, on a guest network that blocks multicast, or does")
        print("  not speak ONVIF. Find its IP address in your router or its own app,")
        print("  then: carwash camera url --brand <make> --host <ip> --username ...\n")
        print(f"  Known makes: {', '.join(sorted(STREAM_TEMPLATES))}\n")
        return 0
    for entry in found:
        label = entry["name"] or entry["hardware"] or "camera"
        print(f"    {entry['address']:16} {label}")
        if entry["location"]:
            print(f"      location: {entry['location']}")
        for url in entry["service_urls"]:
            print(f"      onvif:    {url}")
        print(f"      try:      {entry['likely_source']}")
    print("\n  The video address is often not the one above — check the camera's manual")
    print("  or app, or try 'carwash camera makes' for your make.\n")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    """Show or initialise the settings file."""
    path = Path(args.config) if args.config else DEFAULT_CONFIG_PATH
    settings = load_settings(path)
    if args.config_action == "init":
        if path.exists() and not args.force:
            print(f"{path} already exists. Use --force to overwrite.")
            return 1
        save_settings(settings, path)
        print(f"Wrote default settings to {path}")
        return 0
    if args.config_action == "currencies":
        for currency in CURRENCIES:
            print(f"{currency.code}  {currency.name:24s} {currency.symbol:4s} "
                  f"{currency.exponent} dp"
                  + (f", rounds to {currency.cash_rounding}"
                     if currency.cash_rounding > 1 else ""))
        return 0
    import json
    print(json.dumps(settings.to_dict(), indent=2))
    return 0


def cmd_import_legacy(args: argparse.Namespace) -> int:
    """Import records from the original car_records database."""
    settings = load_settings(args.config)
    settings.ensure_dirs()
    repository = Repository(settings.database_path)
    count = repository.import_legacy(args.path, currency=settings.pricing.charge_currency)
    print(f"Imported {count} record(s) from {args.path}.")
    if count:
        print("Their charges were time-based and are marked unreviewed; see the notes "
              "field on each.")
    return 0


# -- argument parsing ---------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="carwash",
        description="Camera-driven car wash monitoring, wash verification and billing.")
    parser.add_argument("--version", action="version", version=f"carwash {__version__}")
    parser.add_argument("-c", "--config", type=Path, default=None,
                        help="path to settings.json")
    parser.add_argument("--log-level", default=None,
                        help="DEBUG, INFO, WARNING or ERROR")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="start monitoring and serve the web interface")
    run.add_argument("--camera", help="override the camera source")
    run.add_argument("--host", help="interface to bind")
    run.add_argument("--port", type=int, help="port to listen on")
    run.add_argument("--open", dest="open_browser", action="store_true",
                     help="open the interface in a browser")
    run.set_defaults(func=cmd_run)

    doctor = sub.add_parser("doctor", help="check models, camera, database and pricing")
    doctor.set_defaults(func=cmd_doctor)

    model = sub.add_parser("model", help="manage detection models")
    model.add_argument("model_action", choices=["list", "fetch", "verify"])
    model.add_argument("name", nargs="?", help="model name (default: the configured one)")
    model.set_defaults(func=cmd_model)

    camera = sub.add_parser("camera", help="find cameras and build their addresses")
    camera.add_argument("action", choices=["list", "discover", "makes", "url"],
                        help="list: what is configured and plugged in; "
                             "discover: find network cameras; "
                             "makes: address recipes; url: build one")
    camera.add_argument("--brand", help="for 'url': the make, e.g. hikvision")
    camera.add_argument("--host", help="for 'url': the camera's IP address")
    camera.add_argument("--username", help="for 'url'")
    camera.add_argument("--password", help="for 'url'")
    camera.add_argument("--port", type=int, help="for 'url': if not the default")
    camera.add_argument("--channel", type=int, default=1,
                        help="for 'url': which channel on a recorder (default 1)")
    camera.add_argument("--timeout", type=float, default=4.0,
                        help="for 'discover': seconds to wait for replies")
    camera.set_defaults(func=cmd_camera)

    export = sub.add_parser("export", help="export records as CSV")
    export.add_argument("--date", help="YYYY-MM-DD (default: all records)")
    export.add_argument("-o", "--output", help="file to write (default: stdout)")
    export.set_defaults(func=cmd_export)

    config = sub.add_parser("config", help="show or initialise settings")
    config.add_argument("config_action", choices=["show", "init", "currencies"],
                        nargs="?", default="show")
    config.add_argument("--force", action="store_true")
    config.set_defaults(func=cmd_config)

    legacy = sub.add_parser("import-legacy",
                            help="import records from the original database")
    legacy.add_argument("path", help="path to the old car_wash.db")
    legacy.set_defaults(func=cmd_import_legacy)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings_level = args.log_level or load_settings(args.config).log_level
    _setup_logging(settings_level)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:  # pragma: no cover
        print("\nInterrupted.")
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
