"""Regression tests for the defect that broke the original system.

``models/yolov3.weights`` was 100 MB of a 248 MB file. OpenCV loaded it without
complaint, two of the three YOLO heads then emitted ``NaN``, every detection was
silently discarded, and because the download guard was ``os.path.exists()`` the corrupt
file was never re-fetched. See docs/DIAGNOSIS.md section 1.

These tests serve deliberately broken responses from a local HTTP server and assert that
each one is rejected, that nothing corrupt is ever left at the destination path, and that
an already-corrupt file is replaced rather than trusted.
"""

from __future__ import annotations

import hashlib
import http.server
import socket
import threading
from pathlib import Path

import pytest

from carwash.modeldl import (MODEL_REGISTRY, ChecksumError, ModelError, ModelSpec,
                             ensure_model, is_valid, sha256_of, verify_file)

PAYLOAD = b"MODEL-BYTES-" * 512          # 6144 bytes
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


class _Handler(http.server.BaseHTTPRequestHandler):
    """Serves whatever the test class asked for."""

    mode = "good"

    def do_GET(self) -> None:          # noqa: N802 - name fixed by the stdlib
        if self.mode == "missing":
            self.send_error(404)
            return
        body = {
            "good": PAYLOAD,
            "truncated": PAYLOAD[: len(PAYLOAD) // 3],   # the original's failure
            "wrong": b"X" * len(PAYLOAD),                # right size, wrong contents
        }[self.mode]
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        return None                    # keep the test output clean


@pytest.fixture
def server():
    """A local HTTP server whose response mode each test sets."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    httpd = http.server.HTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/model.bin"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def spec(server: str) -> ModelSpec:
    return ModelSpec(name="testmodel", filename="testmodel.onnx", url=server,
                     sha256=PAYLOAD_SHA, size_bytes=len(PAYLOAD))


def set_mode(mode: str) -> None:
    _Handler.mode = mode


class TestVerification:
    def test_accepts_an_intact_file(self, tmp_path: Path, spec: ModelSpec):
        path = tmp_path / spec.filename
        path.write_bytes(PAYLOAD)
        verify_file(path, spec)                 # must not raise
        assert is_valid(path, spec)

    def test_rejects_a_truncated_file_and_says_so_plainly(self, tmp_path, spec):
        """The exact shape of the original defect."""
        path = tmp_path / spec.filename
        path.write_bytes(PAYLOAD[:2048])
        with pytest.raises(ChecksumError) as exc:
            verify_file(path, spec)
        message = str(exc.value)
        assert "2,048 bytes" in message
        assert "6,144 bytes" in message
        assert "incomplete" in message
        assert "33%" in message                 # tells the operator how short it is

    def test_rejects_right_size_wrong_contents(self, tmp_path, spec):
        path = tmp_path / spec.filename
        path.write_bytes(b"X" * len(PAYLOAD))
        with pytest.raises(ChecksumError) as exc:
            verify_file(path, spec)
        assert "SHA-256" in str(exc.value)

    def test_rejects_a_missing_file(self, tmp_path, spec):
        with pytest.raises(ModelError):
            verify_file(tmp_path / "absent.onnx", spec)

    def test_sha256_is_chunked_and_correct(self, tmp_path):
        path = tmp_path / "f.bin"
        path.write_bytes(PAYLOAD)
        assert sha256_of(path) == PAYLOAD_SHA
        assert sha256_of(path, chunk_size=7) == PAYLOAD_SHA


class TestDownload:
    def test_downloads_and_verifies(self, tmp_path, spec):
        set_mode("good")
        path = ensure_model(spec, tmp_path)
        assert path.read_bytes() == PAYLOAD
        verify_file(path, spec)

    def test_reports_progress(self, tmp_path, spec):
        set_mode("good")
        seen: list[tuple[int, int]] = []
        ensure_model(spec, tmp_path, progress=lambda d, t: seen.append((d, t)))
        assert seen
        assert seen[-1][0] == len(PAYLOAD)

    def test_a_truncated_download_is_rejected(self, tmp_path, spec):
        set_mode("truncated")
        with pytest.raises(ModelError):
            ensure_model(spec, tmp_path, attempts=1)

    def test_a_truncated_download_leaves_nothing_behind(self, tmp_path, spec):
        """The heart of it: a bad download must not occupy the destination path.

        The original wrote straight to the final path, so a partial file satisfied the
        ``os.path.exists()`` guard forever and the real model was never fetched.
        """
        set_mode("truncated")
        with pytest.raises(ModelError):
            ensure_model(spec, tmp_path, attempts=1)
        assert not (tmp_path / spec.filename).exists()
        assert not (tmp_path / (spec.filename + ".part")).exists()
        assert list(tmp_path.iterdir()) == []

    def test_a_corrupt_download_leaves_nothing_behind(self, tmp_path, spec):
        set_mode("wrong")
        with pytest.raises(ModelError):
            ensure_model(spec, tmp_path, attempts=1)
        assert not (tmp_path / spec.filename).exists()

    def test_a_network_failure_leaves_nothing_behind(self, tmp_path, spec):
        set_mode("missing")
        with pytest.raises(ModelError):
            ensure_model(spec, tmp_path, attempts=1)
        assert not (tmp_path / spec.filename).exists()

    def test_retries_then_gives_up_with_a_useful_message(self, tmp_path, spec):
        set_mode("truncated")
        with pytest.raises(ModelError) as exc:
            ensure_model(spec, tmp_path, attempts=3)
        assert "3 attempts" in str(exc.value)

    def test_an_existing_valid_file_is_not_redownloaded(self, tmp_path, spec):
        path = tmp_path / spec.filename
        path.write_bytes(PAYLOAD)
        set_mode("missing")                     # any fetch would now fail
        assert ensure_model(spec, tmp_path) == path

    def test_an_existing_corrupt_file_is_replaced_not_trusted(self, tmp_path, spec):
        """A corrupt model must never be handed back just because it exists."""
        path = tmp_path / spec.filename
        path.write_bytes(PAYLOAD[:100])
        set_mode("good")
        result = ensure_model(spec, tmp_path)
        assert result.read_bytes() == PAYLOAD
        # The bad copy is kept beside it, in case it was a different model on purpose.
        assert (tmp_path / (spec.filename + ".corrupt")).read_bytes() == PAYLOAD[:100]

    def test_offline_mode_verifies_without_touching_the_network(self, tmp_path, spec):
        path = tmp_path / spec.filename
        path.write_bytes(PAYLOAD)
        set_mode("missing")
        assert ensure_model(spec, tmp_path, allow_download=False) == path

    def test_offline_mode_refuses_a_missing_file_with_the_url(self, tmp_path, spec):
        with pytest.raises(ModelError) as exc:
            ensure_model(spec, tmp_path, allow_download=False)
        assert spec.url in str(exc.value)

    def test_offline_mode_refuses_a_corrupt_file(self, tmp_path, spec):
        path = tmp_path / spec.filename
        path.write_bytes(PAYLOAD[:100])
        with pytest.raises(ChecksumError):
            ensure_model(spec, tmp_path, allow_download=False)

    def test_unknown_model_name_lists_what_is_known(self, tmp_path):
        with pytest.raises(ModelError) as exc:
            ensure_model("not-a-model", tmp_path)
        assert "yolov10n" in str(exc.value)


class TestRegistry:
    def test_the_bundled_spec_is_fully_specified(self):
        spec = MODEL_REGISTRY["yolov10n"]
        assert len(spec.sha256) == 64
        assert int(spec.sha256, 16) >= 0        # it is real hex
        assert spec.size_bytes > 0
        assert spec.licence                     # licensing must be recorded

    def test_model_urls_are_pinned_to_an_immutable_revision(self):
        """A branch URL can change under a recorded hash and fake a corruption."""
        for spec in MODEL_REGISTRY.values():
            if "huggingface.co" in spec.url:
                revision = spec.url.split("/resolve/")[1].split("/")[0]
                assert revision != "main", (
                    f"{spec.name} points at a mutable branch; pin it to a commit")
                assert len(revision) == 40, f"{spec.name} revision is not a full SHA"
