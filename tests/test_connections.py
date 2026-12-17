"""How a camera is attached: USB, Wi-Fi, Ethernet — and why not Bluetooth.

A Wi-Fi camera is a network camera: it serves video at an rtsp:// or http:// address
exactly as a wired one does, and nothing on this side can tell them apart. What a
forecourt owner needs is help finding it and writing its address, which is what these
cover.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from carwash.camera import (CONNECTIONS, STREAM_TEMPLATES, CameraError, CameraSource,
                            SourceKind, _parse_discovery_reply, build_stream_url,
                            discover_network_cameras, infer_connection)
from carwash.config import CameraSettings, load_settings

PROBE_MATCH = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
            xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
 <e:Body><d:ProbeMatches><d:ProbeMatch>
  <d:Scopes>onvif://www.onvif.org/name/Bay%20Camera
            onvif://www.onvif.org/hardware/DS-2CD2043
            onvif://www.onvif.org/location/Forecourt</d:Scopes>
  <d:XAddrs>http://192.168.1.50/onvif/device_service</d:XAddrs>
 </d:ProbeMatch></d:ProbeMatches></e:Body>
</e:Envelope>"""


def write_config(tmp_path: Path, **camera: object) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"camera": camera}))
    return path


class TestBluetooth:
    """Bluetooth has no live-video profile in current use and nowhere near the
    bandwidth. Where a camera advertises Bluetooth it is for pairing, after which the
    video comes over Wi-Fi. Accepting a bluetooth:// source would promise something that
    cannot work."""

    @pytest.mark.parametrize("spec", [
        "bluetooth://00:11:22:33:44:55", "bt://camera", "ble://00:11:22",
        "rfcomm://00:11:22", "BLUETOOTH://AA:BB:CC",
    ])
    def test_a_bluetooth_source_is_refused(self, spec):
        with pytest.raises(CameraError, match="cannot carry a camera feed"):
            CameraSource.parse(spec)

    def test_the_refusal_says_what_to_do_instead(self):
        with pytest.raises(CameraError) as exc:
            CameraSource.parse("bluetooth://00:11:22:33:44:55")
        message = str(exc.value)
        assert "pair" in message and "Wi-Fi" in message and "rtsp://" in message

    def test_bluetooth_as_a_connection_setting_is_refused_too(self, tmp_path):
        config = write_config(tmp_path, source="rtsp://cam/1", connection="bluetooth")
        with pytest.raises(ValueError, match="cannot carry a camera feed"):
            load_settings(config)


class TestInferringTheConnection:
    @pytest.mark.parametrize("spec,expected", [
        ("0", "usb"), ("2", "usb"),
        ("rtsp://192.168.1.50:554/stream1", "network"),
        ("http://192.168.1.77:8080/video", "network"),
        ("/tmp/clip.mp4", "file"),
    ])
    def test_inference(self, spec, expected):
        assert infer_connection(spec) == expected

    def test_wifi_and_ethernet_are_both_offered_but_bluetooth_is_not(self):
        assert "wifi" in CONNECTIONS and "ethernet" in CONNECTIONS
        assert "bluetooth" not in CONNECTIONS


class TestConnectionSetting:
    def test_the_default_works_itself_out(self):
        assert CameraSettings().connection == "auto"

    @pytest.mark.parametrize("source,connection", [
        ("rtsp://cam/1", "wifi"), ("rtsp://cam/1", "ethernet"),
        ("http://phone:8080/video", "wifi"), ("0", "usb"), ("rtsp://cam/1", "auto"),
    ])
    def test_a_consistent_pair_is_accepted(self, tmp_path, source, connection):
        config = write_config(tmp_path, source=source, connection=connection)
        assert load_settings(config).camera.connection == connection

    def test_wifi_with_a_usb_index_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="connection is 'wifi'"):
            load_settings(write_config(tmp_path, source="0", connection="wifi"))

    def test_usb_with_a_network_address_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="network address"):
            load_settings(write_config(tmp_path, source="rtsp://cam/1",
                                       connection="usb"))

    def test_an_invented_connection_is_refused_with_the_real_ones(self, tmp_path):
        with pytest.raises(ValueError, match="wifi"):
            load_settings(write_config(tmp_path, source="rtsp://cam/1",
                                       connection="satellite"))

    def test_it_is_normalised_to_lower_case(self, tmp_path):
        config = write_config(tmp_path, source="rtsp://cam/1", connection="WiFi")
        assert load_settings(config).camera.connection == "wifi"

    def test_a_wifi_camera_is_still_just_a_stream_to_the_capture_code(self):
        source = CameraSource.parse("rtsp://192.168.1.50:554/stream1")
        assert source.kind == SourceKind.STREAM
        assert source.is_live is True


class TestAddressRecipes:
    def test_a_known_make_produces_its_address(self):
        assert build_stream_url("hikvision", "192.168.1.50", username="admin",
                                password="secret") == \
            "rtsp://admin:secret@192.168.1.50:554/Streaming/Channels/101"

    def test_the_password_is_escaped(self):
        """Camera passwords are full of @ and /. An unescaped one produces an address
        that silently points somewhere else."""
        url = build_stream_url("tapo", "192.168.1.52", username="cam",
                               password="p@ss/word")
        assert "p%40ss%2Fword" in url
        assert url.count("@") == 1

    def test_a_camera_with_no_login_is_fine(self):
        assert build_stream_url("ip_webcam", "192.168.1.77") == \
            "http://192.168.1.77:8080/video"

    def test_the_channel_is_applied_in_each_makes_own_dialect(self):
        assert build_stream_url("hikvision", "h", channel=2).endswith("/201")
        assert build_stream_url("reolink", "h", channel=2).endswith("_02_main")
        assert "channel=2" in build_stream_url("dahua", "h", channel=2)

    def test_an_unknown_make_lists_the_known_ones(self):
        with pytest.raises(CameraError, match="hikvision"):
            build_stream_url("nikon", "192.168.1.50")

    def test_a_missing_host_is_refused(self):
        with pytest.raises(CameraError, match="host"):
            build_stream_url("hikvision", "  ")

    def test_every_recipe_builds_something_parseable(self):
        for brand in STREAM_TEMPLATES:
            url = build_stream_url(brand, "192.168.1.50", username="u", password="p")
            assert CameraSource.parse(url).kind == SourceKind.STREAM


class TestDiscovery:
    def test_a_real_reply_is_read_correctly(self):
        entry = _parse_discovery_reply(PROBE_MATCH, "192.168.1.50")
        assert entry["name"] == "Bay Camera"              # percent-decoded
        assert entry["hardware"] == "DS-2CD2043"
        assert entry["location"] == "Forecourt"
        assert entry["service_urls"] == ["http://192.168.1.50/onvif/device_service"]

    def test_it_does_not_claim_the_onvif_address_is_the_video_address(self):
        entry = _parse_discovery_reply(PROBE_MATCH, "192.168.1.50")
        assert entry["likely_source"].startswith("rtsp://")
        assert "common default" in entry["note"]

    def test_something_that_is_not_a_camera_is_ignored(self):
        assert _parse_discovery_reply("<html>hello</html>", "10.0.0.9") is None

    def test_it_returns_a_list_and_stops_by_itself(self):
        assert isinstance(discover_network_cameras(timeout=0.5, probes=1), list)

    def test_replies_are_collected_and_deduplicated(self, monkeypatch):
        sent: list[tuple[bytes, tuple[str, int]]] = []
        replies = [
            (PROBE_MATCH.encode(), ("192.168.1.50", 3702)),
            (PROBE_MATCH.encode(), ("192.168.1.50", 3702)),
            (PROBE_MATCH.replace("192.168.1.50", "192.168.1.51").encode(),
             ("192.168.1.51", 3702)),
        ]

        class FakeSocket:
            def __init__(self, *_a, **_k): pass
            def setsockopt(self, *_a): pass
            def settimeout(self, _t): pass
            def bind(self, _a): pass
            def sendto(self, payload, address): sent.append((payload, address))
            def close(self): pass

            def recvfrom(self, _size):
                if replies:
                    return replies.pop(0)
                raise socket.timeout()

        monkeypatch.setattr(socket, "socket", FakeSocket)
        found = discover_network_cameras(timeout=0.6, probes=2)
        assert [f["address"] for f in found] == ["192.168.1.50", "192.168.1.51"]
        assert b"NetworkVideoTransmitter" in sent[0][0]
        assert sent[0][1] == ("239.255.255.250", 3702)

    def test_a_network_that_blocks_multicast_is_explained(self, monkeypatch):
        class RefusingSocket:
            def __init__(self, *_a, **_k): pass
            def setsockopt(self, *_a): pass
            def settimeout(self, _t): pass
            def bind(self, _a): pass
            def close(self): pass
            def sendto(self, *_a): raise OSError("network is unreachable")

        monkeypatch.setattr(socket, "socket", RefusingSocket)
        with pytest.raises(CameraError, match="multicast"):
            discover_network_cameras(timeout=0.5)
