"""The ``carwash camera`` command: finding cameras and writing their addresses.

The rest of the CLI is covered by running it; these exist because this is the part a
forecourt owner uses before anything else works, and getting an address wrong is the most
common reason the system never starts at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from carwash.cli import build_parser, main


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "camera": {"source": "0", "name": "Bay cam"},
        "data_dir": str(tmp_path / "data"),
        "models_dir": str(tmp_path / "models"),
    }))
    return path


def run(config: Path, *argv: str) -> int:
    return main(["--config", str(config), *argv])


class TestParsing:
    def test_the_verb_is_registered(self):
        args = build_parser().parse_args(["camera", "discover"])
        assert args.action == "discover" and callable(args.func)

    def test_an_unknown_action_is_refused(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["camera", "sniff"])


class TestListing:
    def test_it_shows_the_configured_camera_and_how_it_is_attached(self, config,
                                                                   monkeypatch, capsys):
        monkeypatch.setattr("carwash.camera.probe_sources", lambda: [])
        assert run(config, "camera", "list") == 0
        out = capsys.readouterr().out
        assert "Bay cam" in out and "usb" in out

    def test_it_lists_what_is_plugged_in(self, config, monkeypatch, capsys):
        monkeypatch.setattr(
            "carwash.camera.probe_sources",
            lambda: [{"spec": "0", "kind": "device", "resolution": "1280x720"}])
        run(config, "camera", "list")
        assert "1280x720" in capsys.readouterr().out

    def test_it_says_so_when_nothing_is_plugged_in(self, config, monkeypatch, capsys):
        monkeypatch.setattr("carwash.camera.probe_sources", lambda: [])
        run(config, "camera", "list")
        assert "none found" in capsys.readouterr().out


class TestMakes:
    def test_a_recipe_is_printed_per_make(self, config, capsys):
        assert run(config, "camera", "makes") == 0
        out = capsys.readouterr().out
        assert "hikvision" in out and "rtsp://USER:PASS@CAMERA-IP" in out

    def test_it_explains_why_bluetooth_is_absent(self, config, capsys):
        run(config, "camera", "makes")
        assert "Bluetooth cannot carry video" in capsys.readouterr().out


class TestBuildingAnAddress:
    def test_it_builds_and_escapes(self, config, capsys):
        assert run(config, "camera", "url", "--brand", "hikvision",
                   "--host", "192.168.1.50", "--username", "admin",
                   "--password", "p@ss") == 0
        assert capsys.readouterr().out.strip() == \
            "rtsp://admin:p%40ss@192.168.1.50:554/Streaming/Channels/101"

    def test_a_missing_make_says_what_is_needed(self, config, capsys):
        assert run(config, "camera", "url", "--host", "1.2.3.4") == 2
        assert "--brand" in capsys.readouterr().err

    def test_an_unknown_make_lists_the_known_ones(self, config, capsys):
        assert run(config, "camera", "url", "--brand", "nikon",
                   "--host", "1.2.3.4") == 2
        assert "hikvision" in capsys.readouterr().err


class TestDiscovery:
    def test_it_reports_what_answered(self, config, monkeypatch, capsys):
        monkeypatch.setattr("carwash.camera.discover_network_cameras",
                            lambda timeout: [{
                                "address": "192.168.1.50", "name": "Forecourt",
                                "hardware": "DS-2CD", "location": "Bay 1",
                                "service_urls": ["http://192.168.1.50/onvif/x"],
                                "likely_source": "rtsp://192.168.1.50:554/",
                                "note": "x"}])
        assert run(config, "camera", "discover", "--timeout", "1") == 0
        out = capsys.readouterr().out
        assert "Forecourt" in out and "192.168.1.50" in out and "Bay 1" in out

    def test_finding_nothing_is_not_a_dead_end(self, config, monkeypatch, capsys):
        monkeypatch.setattr("carwash.camera.discover_network_cameras",
                            lambda timeout: [])
        assert run(config, "camera", "discover", "--timeout", "1") == 0
        out = capsys.readouterr().out
        assert "does not mean there are none" in out
        assert "camera url" in out
