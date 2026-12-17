"""The HTTP API, exercised through FastAPI's TestClient.

Covers what the GUI depends on, plus the guards that matter for money and for serving
files off disk.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from carwash.api import create_app
from carwash.models import Job, JobStatus, PaymentStatus, utcnow
from carwash.pipeline import Pipeline
from conftest import DrivingDetector, ScriptedDetector


@pytest.fixture
def client(settings, repository, catalogue, bay_zones, fake_grabber):
    """A started pipeline behind a test client, with one finished job to work on."""
    pipe = Pipeline(settings, repository, catalogue, bay_zones,
                    detector=DrivingDetector(enter_calls=12, leave_after=40),
                    grabber=fake_grabber)
    pipe.start()
    time.sleep(2.2)          # let one vehicle arrive, be washed, and leave
    app = create_app(pipe, settings, repository)
    with TestClient(app) as test_client:
        test_client.pipeline = pipe
        yield test_client
    pipe.stop()


@pytest.fixture
def idle_client(settings, repository, catalogue, bay_zones, fake_grabber):
    """A pipeline with no traffic, for tests that do not need a job."""
    pipe = Pipeline(settings, repository, catalogue, bay_zones,
                    detector=ScriptedDetector([]), grabber=fake_grabber)
    pipe.start()
    app = create_app(pipe, settings, repository)
    with TestClient(app) as test_client:
        test_client.pipeline = pipe
        yield test_client
    pipe.stop()


class TestStatus:
    def test_status(self, idle_client):
        body = idle_client.get("/api/status").json()
        assert body["running"] is True
        assert "summary" in body
        assert "detector" in body
        assert "camera" in body

    def test_health(self, idle_client):
        body = idle_client.get("/api/health").json()
        assert body["ok"] is True
        assert body["version"]

    def test_the_gui_is_served(self, idle_client):
        response = idle_client.get("/")
        assert response.status_code == 200
        assert "Car Wash" in response.text
        assert "/static/app.js" in response.text

    def test_static_assets_are_served(self, idle_client):
        for path in ("/static/app.js", "/static/style.css"):
            assert idle_client.get(path).status_code == 200

    def test_openapi_schema_is_generated(self, idle_client):
        schema = idle_client.get("/openapi.json").json()
        assert "/api/jobs" in schema["paths"]


class TestDoctor:
    def test_every_subsystem_is_checked(self, idle_client):
        body = idle_client.get("/api/doctor").json()
        names = {check["name"] for check in body["checks"]}
        assert {"camera", "database", "zones", "pricing", "detector",
                "onnxruntime"} <= names
        assert isinstance(body["ok"], bool)

    def test_a_missing_model_is_reported_with_a_remedy(self, idle_client):
        """The failure that broke the original must now be visible and actionable."""
        checks = {c["name"]: c for c in idle_client.get("/api/doctor").json()["checks"]}
        model_check = checks["model:yolov10n"]
        assert model_check["ok"] is False          # tmp models dir is empty
        assert "carwash model fetch" in model_check["fix"]

    def test_a_missing_bay_is_flagged(self, settings, repository, catalogue,
                                      fake_grabber):
        from carwash.zones import ZoneMap
        pipe = Pipeline(settings, repository, catalogue, ZoneMap([]),
                        detector=ScriptedDetector([]), grabber=fake_grabber)
        pipe.start()
        with TestClient(create_app(pipe, settings, repository)) as client:
            checks = {c["name"]: c for c in client.get("/api/doctor").json()["checks"]}
            assert checks["zones"]["ok"] is False
            assert "no wash can be detected" in checks["zones"]["fix"]
        pipe.stop()


class TestJobs:
    def test_a_finished_visit_is_listed(self, client):
        body = client.get("/api/jobs?day=today").json()
        assert body["count"] >= 1
        job = body["jobs"][0]
        assert "amount_due_display" in job
        assert "wash_reasons" in job

    def test_filtering(self, client):
        assert client.get("/api/jobs?status=awaiting_review").status_code == 200
        assert client.get("/api/jobs?payment=unpaid").status_code == 200
        assert client.get("/api/jobs?day=all").status_code == 200
        assert client.get("/api/jobs?plate=NOSUCH").json()["count"] == 0

    def test_an_invalid_status_is_rejected(self, client):
        assert client.get("/api/jobs?status=nonsense").status_code == 400

    def test_an_invalid_date_is_rejected(self, client):
        assert client.get("/api/jobs?day=yesterday").status_code == 400

    def test_a_single_job_includes_its_audit_trail(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        body = client.get(f"/api/jobs/{job_id}").json()
        assert body["id"] == job_id
        assert any(event["kind"] == "created" for event in body["events"])

    def test_a_missing_job_is_404(self, client):
        assert client.get("/api/jobs/999999").status_code == 404


class TestReviewFlow:
    def test_confirming_a_wash(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        response = client.post(f"/api/jobs/{job_id}/confirm",
                               json={"washed": True, "service_code": "full",
                                     "actor": "zeke"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "completed"
        assert body["amount_due"] == 2500
        assert body["payment_status"] == "unpaid"

    def test_rejecting_a_wash_zeroes_the_charge(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        body = client.post(f"/api/jobs/{job_id}/confirm",
                           json={"washed": False}).json()
        assert body["amount_due"] == 0
        assert body["payment_status"] == "not_applicable"

    def test_washed_is_required(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        assert client.post(f"/api/jobs/{job_id}/confirm", json={}).status_code == 400

    def test_an_unknown_service_is_rejected(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        response = client.post(f"/api/jobs/{job_id}/confirm",
                               json={"washed": True, "service_code": "platinum"})
        assert response.status_code == 400
        assert "unknown service" in response.json()["detail"]

    def test_payment(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        client.post(f"/api/jobs/{job_id}/confirm",
                    json={"washed": True, "service_code": "basic"})
        body = client.post(f"/api/jobs/{job_id}/payment",
                           json={"status": "paid", "method": "cash"}).json()
        assert body["payment_status"] == "paid"
        assert body["payment_method"] == "cash"

    def test_payment_for_an_unserved_vehicle_is_refused(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        client.post(f"/api/jobs/{job_id}/confirm", json={"washed": False})
        response = client.post(f"/api/jobs/{job_id}/payment", json={"status": "paid"})
        assert response.status_code == 400
        assert "nothing to pay" in response.json()["detail"]

    def test_editing_a_plate(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        body = client.patch(f"/api/jobs/{job_id}",
                            json={"plate_number": "t 123 abc"}).json()
        assert body["plate_number"] == "T123ABC"

    def test_cancelling(self, client):
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        body = client.post(f"/api/jobs/{job_id}/cancel",
                           json={"reason": "staff car"}).json()
        assert body["status"] == "cancelled"
        assert body["amount_due"] == 0

    @pytest.mark.parametrize("path,method,payload", [
        ("/api/jobs/999999/confirm", "post", {"washed": True}),
        ("/api/jobs/999999/payment", "post", {"status": "paid"}),
        ("/api/jobs/999999", "patch", {"notes": "x"}),
        ("/api/jobs/999999/cancel", "post", {}),
    ])
    def test_actions_on_a_missing_job_are_404(self, client, path, method, payload):
        assert getattr(client, method)(path, json=payload).status_code == 404


class TestReporting:
    def test_summary(self, client):
        body = client.get("/api/summary").json()
        assert "total_vehicles" in body
        assert "billed_display" in body

    def test_revenue_series(self, client):
        body = client.get("/api/revenue?days=7").json()
        assert "days" in body
        assert body["currency"] == "USD"

    def test_csv_export_has_a_header_and_both_money_columns(self, client):
        response = client.get("/api/export.csv?day=all")
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        header = response.text.splitlines()[0]
        assert "Amount" in header
        assert "Amount (minor units)" in header   # exact integer for reconciliation
        assert "Currency" in header

    def test_csv_export_contains_the_job(self, client):
        rows = client.get("/api/export.csv?day=all").text.splitlines()
        assert len(rows) >= 2


class TestMoneyConfig:
    def test_services_are_listed_with_prices(self, idle_client):
        body = idle_client.get("/api/services").json()
        assert len(body["services"]) == 3
        assert body["charge_currency"]["code"] == "USD"
        assert body["services"][0]["price_display"].startswith("$")

    def test_services_can_be_priced_for_a_vehicle_class(self, idle_client):
        truck = idle_client.get("/api/services?vehicle_class=truck").json()
        full = next(s for s in truck["services"] if s["code"] == "full")
        assert full["charge_amount"] == 3250

    def test_currencies_are_listed(self, idle_client):
        body = idle_client.get("/api/currencies").json()
        codes = {c["code"] for c in body["currencies"]}
        assert {"USD", "TZS", "KES", "UGX"} <= codes
        tzs = next(c for c in body["currencies"] if c["code"] == "TZS")
        assert tzs["exponent"] == 0            # the detail that matters

    def test_the_billing_currency_can_be_changed(self, idle_client, settings):
        """Prices are in USD, so switching to TZS requires a rate, which is configured."""
        response = idle_client.put("/api/currency", json={"charge_currency": "TZS"})
        assert response.status_code == 200
        assert response.json()["charge_currency"]["code"] == "TZS"
        assert settings.pricing.charge_currency == "TZS"

        services = idle_client.get("/api/services").json()
        full = next(s for s in services["services"] if s["code"] == "full")
        assert full["charge_display"].startswith("TSh")

    def test_switching_to_a_currency_without_a_rate_is_refused(self, idle_client):
        response = idle_client.put("/api/currency", json={"charge_currency": "BRL"})
        assert response.status_code == 400

    def test_an_unknown_currency_is_refused(self, idle_client):
        response = idle_client.put("/api/currency", json={"charge_currency": "XXZ"})
        assert response.status_code == 400
        assert "unknown currency" in response.json()["detail"]

    def test_charge_currency_is_required(self, idle_client):
        assert idle_client.put("/api/currency", json={}).status_code == 400

    def test_rates_can_be_updated(self, idle_client, settings):
        response = idle_client.put("/api/rates", json={"rates": {"TZS": "2750"}})
        assert response.status_code == 200
        assert settings.pricing.exchange_rates["TZS"] == "2750"

    def test_an_invalid_rate_is_refused(self, idle_client):
        for bad in ("0", "-5", "abc"):
            assert idle_client.put("/api/rates",
                                   json={"rates": {"TZS": bad}}).status_code == 400

    def test_rates_must_be_an_object(self, idle_client):
        assert idle_client.put("/api/rates", json={"rates": []}).status_code == 400

    def test_existing_jobs_keep_the_currency_they_were_priced_in(self, client):
        """Repricing history at a new rate would rewrite what customers were quoted."""
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        client.post(f"/api/jobs/{job_id}/confirm",
                    json={"washed": True, "service_code": "full"})
        before = client.get(f"/api/jobs/{job_id}").json()
        client.put("/api/currency", json={"charge_currency": "TZS"})
        after = client.get(f"/api/jobs/{job_id}").json()
        assert after["currency"] == before["currency"] == "USD"
        assert after["amount_due"] == before["amount_due"]


class TestZonesEndpoint:
    def test_zones_are_returned(self, idle_client):
        body = idle_client.get("/api/zones").json()
        assert any(zone["role"] == "bay" for zone in body["zones"])

    def test_zones_can_be_replaced_and_are_persisted(self, idle_client, settings):
        new_zones = [{"name": "Bay A", "role": "bay",
                      "polygon": [[0.1, 0.5], [0.9, 0.5], [0.9, 0.95], [0.1, 0.95]]}]
        response = idle_client.put("/api/zones", json={"zones": new_zones})
        assert response.status_code == 200
        assert [z["name"] for z in response.json()["zones"]] == ["Bay A"]
        assert settings.zones_path.is_file()
        assert idle_client.pipeline.zones.get("Bay A") is not None

    @pytest.mark.parametrize("payload", [
        {"zones": "not a list"},
        {"zones": [{"name": "x", "role": "bay", "polygon": [[0, 0], [1, 1]]}]},
        {"zones": [{"name": "x", "role": "carpark",
                    "polygon": [[0, 0], [1, 0], [1, 1]]}]},
        {"zones": [{"name": "x", "role": "bay",
                    "polygon": [[0, 0], [640, 0], [640, 480]]}]},
        {},
    ])
    def test_invalid_zones_are_rejected(self, idle_client, payload):
        assert idle_client.put("/api/zones", json=payload).status_code == 400

    def test_a_rejected_layout_does_not_replace_the_live_one(self, idle_client):
        before = idle_client.get("/api/zones").json()
        idle_client.put("/api/zones", json={"zones": [{"name": "bad", "role": "bay",
                                                       "polygon": [[0, 0]]}]})
        assert idle_client.get("/api/zones").json() == before


class TestSnapshots:
    def test_a_stored_snapshot_is_served(self, client, settings):
        job = client.get("/api/jobs").json()["jobs"][0]
        if not job["snapshot_entry"]:
            pytest.skip("no snapshot was captured for this run")
        response = client.get(f"/api/snapshots/{job['snapshot_entry']}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"

    @pytest.mark.parametrize("path", [
        "../../../etc/passwd",
        "..%2f..%2f..%2fetc%2fpasswd",
        "snapshots/../../../../etc/hosts",
    ])
    def test_path_traversal_is_refused(self, client, path):
        """Nothing outside the data directory may be served."""
        response = client.get(f"/api/snapshots/{path}")
        assert response.status_code in (404, 400)
        assert b"root:" not in response.content

    def test_a_missing_snapshot_is_404(self, client):
        assert client.get("/api/snapshots/nope/absent.jpg").status_code == 404

    def test_a_live_still_is_produced(self, idle_client):
        response = idle_client.get("/api/snapshot.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert len(response.content) > 500


class TestControl:
    def test_stop_and_start(self, idle_client):
        assert idle_client.post("/api/control/stop").json()["running"] is False
        assert idle_client.post("/api/control/start").json()["running"] is True

    def test_prune(self, idle_client):
        assert "pruned_folders" in idle_client.post("/api/control/prune").json()

    def test_an_unknown_action_is_rejected(self, idle_client):
        assert idle_client.post("/api/control/explode").status_code == 400


class TestStream:
    def test_the_mjpeg_stream_serves_multipart_jpeg(self, idle_client):
        with idle_client.stream("GET", "/api/stream.mjpg") as response:
            assert response.status_code == 200
            assert "multipart/x-mixed-replace" in response.headers["content-type"]
            chunks = b""
            for chunk in response.iter_bytes():
                chunks += chunk
                if b"\xff\xd8" in chunks:        # a JPEG start-of-image marker
                    break
                if len(chunks) > 400_000:
                    break
        assert b"Content-Type: image/jpeg" in chunks
        assert b"\xff\xd8" in chunks


class TestSettledJobsOverHttp:
    """The re-pricing guard, as an operator's browser would meet it."""

    def _settled(self, client) -> int:
        job_id = client.get("/api/jobs").json()["jobs"][0]["id"]
        client.post(f"/api/jobs/{job_id}/confirm",
                    json={"washed": True, "service_code": "basic", "actor": "zeke"})
        client.post(f"/api/jobs/{job_id}/payment",
                    json={"status": "paid", "method": "cash", "actor": "zeke"})
        return job_id

    def test_repricing_a_paid_job_is_rejected_with_an_explanation(self, client):
        job_id = self._settled(client)
        response = client.post(f"/api/jobs/{job_id}/confirm",
                               json={"washed": True, "service_code": "premium"})
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "already marked paid" in detail
        assert "unpaid" in detail          # tells the operator what to do next

    def test_a_patch_that_would_reprice_a_paid_job_is_rejected(self, client):
        job_id = self._settled(client)
        response = client.patch(f"/api/jobs/{job_id}",
                                json={"service_code": "premium"})
        assert response.status_code == 400

    def test_the_summary_still_matches_the_cash_taken(self, client):
        job_id = self._settled(client)
        paid = client.get(f"/api/jobs/{job_id}").json()["amount_due"]
        client.post(f"/api/jobs/{job_id}/confirm",
                    json={"washed": True, "service_code": "premium"})
        summary = client.get("/api/summary").json()
        assert summary["collected_cents"] == paid
        assert summary["billed_cents"] == paid

    def test_the_documented_two_step_works_over_http(self, client):
        job_id = self._settled(client)
        assert client.post(f"/api/jobs/{job_id}/payment",
                           json={"status": "unpaid"}).status_code == 200
        upgraded = client.post(f"/api/jobs/{job_id}/confirm",
                               json={"washed": True, "service_code": "premium"})
        assert upgraded.status_code == 200
        assert upgraded.json()["payment_status"] == "unpaid"
        client.post(f"/api/jobs/{job_id}/payment", json={"status": "paid"})
        summary = client.get("/api/summary").json()
        assert summary["collected_cents"] == upgraded.json()["amount_due"]
        assert summary["outstanding_cents"] == 0

    def test_a_plate_correction_on_a_paid_job_still_works(self, client):
        job_id = self._settled(client)
        response = client.patch(f"/api/jobs/{job_id}",
                                json={"plate_number": "t 123 abc"})
        assert response.status_code == 200
        assert response.json()["plate_number"] == "T123ABC"


class TestCameraConnections:
    """Finding cameras and writing their addresses, from the Setup tab."""

    def test_the_camera_reports_how_it_is_attached(self, idle_client):
        body = idle_client.get("/api/cameras").json()
        assert body["connection"] == "auto"
        assert body["attached_as"] in ("usb", "network", "file")

    def test_the_makes_list_includes_an_example_address(self, idle_client):
        makes = idle_client.get("/api/cameras/makes").json()
        brands = {m["brand"]: m for m in makes["makes"]}
        assert brands["hikvision"]["example"].startswith("rtsp://")
        assert "Bluetooth cannot carry" in makes["bluetooth"]

    def test_an_address_can_be_built_from_a_make_and_a_host(self, idle_client):
        body = idle_client.post("/api/cameras/url", json={
            "brand": "reolink", "host": "192.168.1.51",
            "username": "view", "password": "p@ss"}).json()
        assert body["source"] == "rtsp://view:p%40ss@192.168.1.51:554/h264Preview_01_main"

    def test_an_unknown_make_is_a_clear_400(self, idle_client):
        response = idle_client.post("/api/cameras/url",
                                    json={"brand": "nikon", "host": "1.2.3.4"})
        assert response.status_code == 400
        assert "hikvision" in response.json()["detail"]

    def test_discovery_reports_what_answered(self, idle_client, monkeypatch):
        monkeypatch.setattr("carwash.camera.discover_network_cameras",
                            lambda timeout: [{"address": "192.168.1.50",
                                              "service_urls": [], "name": "Bay cam",
                                              "hardware": "", "location": "",
                                              "likely_source": "rtsp://192.168.1.50:554/",
                                              "note": "x"}])
        body = idle_client.get("/api/cameras/discover?timeout=1").json()
        assert body["found"][0]["name"] == "Bay cam"

    def test_finding_nothing_says_what_that_does_and_does_not_mean(self, idle_client,
                                                                   monkeypatch):
        monkeypatch.setattr("carwash.camera.discover_network_cameras",
                            lambda timeout: [])
        body = idle_client.get("/api/cameras/discover?timeout=1").json()
        assert body["found"] == []
        assert "another subnet" in body["note"]

    def test_a_network_that_blocks_discovery_is_a_503_not_a_crash(self, idle_client,
                                                                  monkeypatch):
        from carwash.camera import CameraError

        def refuse(timeout):
            raise CameraError("could not send a discovery probe on this network")

        monkeypatch.setattr("carwash.camera.discover_network_cameras", refuse)
        response = idle_client.get("/api/cameras/discover?timeout=1")
        assert response.status_code == 503

    def test_a_built_address_can_be_used_as_the_camera_source(self, idle_client):
        """The whole point: build it, then connect to it. A bad address must fail as a
        400 with a reason, not take the pipeline down."""
        built = idle_client.post("/api/cameras/url", json={
            "brand": "hikvision", "host": "127.0.0.1"}).json()["source"]
        response = idle_client.put("/api/camera", json={"source": built})
        assert response.status_code in (200, 400)
        assert idle_client.get("/api/status").status_code == 200


class TestConnectionAdvice:
    """A failing camera should send someone to the right place. Which place depends on
    how it is attached, and guessing wastes an afternoon on a forecourt."""

    @pytest.mark.parametrize("connection,expected", [
        ("wifi", "Wi-Fi signal"),
        ("ethernet", "cable"),
        ("usb", "one program can open a USB camera"),
        ("file", "video file still exists"),
    ])
    def test_the_advice_matches_how_the_camera_is_attached(self, connection, expected):
        from carwash.api import _connection_advice
        from carwash.config import CameraSettings
        advice = _connection_advice(CameraSettings(source="rtsp://cam/1",
                                                   connection=connection))
        assert expected in advice

    def test_auto_works_it_out_from_the_source(self):
        from carwash.api import _connection_advice
        from carwash.config import CameraSettings
        assert "USB" in _connection_advice(CameraSettings(source="0"))
        assert "network" in _connection_advice(
            CameraSettings(source="rtsp://cam/1"))

    def test_a_camera_that_keeps_reconnecting_is_flagged_before_it_fails(
            self, idle_client, settings):
        """Three reconnects is not a fault — it is the warning sign for a feed that
        drops out overnight and leaves a shift unbilled."""
        settings.camera.connection = "wifi"
        idle_client.pipeline.grabber.stats.reconnects = 4
        checks = {c["name"]: c for c in idle_client.get("/api/doctor").json()["checks"]}
        assert "camera:link" in checks
        assert "reconnected 4 times" in checks["camera:link"]["detail"]
        assert "Wi-Fi signal" in checks["camera:link"]["fix"]

    def test_a_steady_camera_is_not_flagged(self, idle_client):
        idle_client.pipeline.grabber.stats.reconnects = 0
        checks = {c["name"] for c in idle_client.get("/api/doctor").json()["checks"]}
        assert "camera:link" not in checks
