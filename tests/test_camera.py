"""Frame capture: source classification, file playback, and reconnection."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from carwash.camera import (CameraError, CameraSource, FrameGrabber, SourceKind,
                            _configure_ffmpeg_for_rtsp)
from carwash.config import CameraSettings


@pytest.fixture
def video(tmp_path: Path) -> Path:
    """A short clip with a rectangle moving left to right."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0,
                             (320, 240))
    assert writer.isOpened(), "could not open a VideoWriter for the test clip"
    for frame_number in range(40):
        frame = np.full((240, 320, 3), 40, np.uint8)
        cv2.rectangle(frame, (20 + frame_number * 5, 100),
                      (80 + frame_number * 5, 160), (0, 0, 220), -1)
        writer.write(frame)
    writer.release()
    assert path.stat().st_size > 0
    return path


class TestSourceClassification:
    @pytest.mark.parametrize("spec,kind", [
        ("0", SourceKind.DEVICE),
        ("1", SourceKind.DEVICE),
        ("  2  ", SourceKind.DEVICE),
        ("rtsp://user:pass@192.168.1.50:554/stream1", SourceKind.STREAM),
        ("http://cam.local/video.mjpg", SourceKind.STREAM),
        ("https://example.com/feed", SourceKind.STREAM),
    ])
    def test_classification(self, spec, kind):
        assert CameraSource.parse(spec).kind == kind

    def test_a_video_file_is_recognised(self, video):
        source = CameraSource.parse(str(video))
        assert source.kind == SourceKind.FILE
        assert source.is_live is False

    def test_live_sources_are_marked_live(self):
        assert CameraSource.parse("0").is_live is True
        assert CameraSource.parse("rtsp://x/y").is_live is True

    def test_a_nonexistent_path_is_rejected_at_parse_time(self):
        """Better than an opaque "could not open camera" later."""
        with pytest.raises(CameraError, match="does not exist"):
            CameraSource.parse("/no/such/video.mp4")

    def test_a_device_index_is_passed_to_opencv_as_an_int(self):
        assert CameraSource.parse("2").opencv_target == 2
        assert isinstance(CameraSource.parse("2").opencv_target, int)

    def test_a_url_is_passed_to_opencv_as_a_string(self):
        assert CameraSource.parse("rtsp://x/y").opencv_target == "rtsp://x/y"


class TestRtspOptions:
    def test_tcp_transport_is_requested(self, monkeypatch):
        """UDP loses packets under load and yields torn frames a detector reads as motion."""
        monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
        _configure_ffmpeg_for_rtsp("tcp")
        import os
        assert "rtsp_transport;tcp" in os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]

    def test_existing_options_are_preserved(self, monkeypatch):
        monkeypatch.setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "stimeout;5000000")
        _configure_ffmpeg_for_rtsp("tcp")
        import os
        value = os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"]
        assert "stimeout;5000000" in value and "rtsp_transport;tcp" in value

    def test_it_is_not_added_twice(self, monkeypatch):
        monkeypatch.delenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", raising=False)
        _configure_ffmpeg_for_rtsp("tcp")
        _configure_ffmpeg_for_rtsp("tcp")
        import os
        assert os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"].count("rtsp_transport") == 1


class TestFilePlayback:
    def test_frames_are_read(self, video):
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=False)).start()
        try:
            frame = grabber.wait_for_frame(timeout=5)
            assert frame is not None
            assert frame.size == (320, 240)
            assert frame.index >= 1
        finally:
            grabber.stop()

    def test_the_end_of_a_file_is_detected(self, video):
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=False)).start()
        deadline = time.monotonic() + 10
        while grabber.is_running and time.monotonic() < deadline:
            time.sleep(0.05)
        grabber.stop()
        assert grabber.stats.error == "end of file"
        assert grabber.stats.frames == 40

    def test_realtime_playback_is_paced_to_the_file_rate(self, video):
        """Without pacing a 4-second clip finishes instantly and every dwell time
        measured from it is meaningless."""
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=True)).start()
        try:
            grabber.wait_for_frame(timeout=5)
            time.sleep(1.0)
            # 10 fps for about a second; allow generous slack for a loaded machine.
            assert 3 <= grabber.stats.frames <= 22, \
                f"read {grabber.stats.frames} frames in 1 s; expected roughly 10"
        finally:
            grabber.stop()

    def test_latest_does_not_consume(self, video):
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=True)).start()
        try:
            grabber.wait_for_frame(timeout=5)
            first = grabber.latest()
            assert first is not None
            assert grabber.latest().index == first.index
        finally:
            grabber.stop()

    def test_newest_frame_wins(self, video):
        """The original blocked the newest frame and served a stale one."""
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=False)).start()
        try:
            time.sleep(0.6)
            assert grabber.stats.dropped > 0, "no frames were superseded"
            latest = grabber.latest()
            assert latest.index == grabber.stats.frames
        finally:
            grabber.stop()

    def test_stats_are_reported(self, video):
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=False)).start()
        time.sleep(0.5)
        grabber.stop()
        stats = grabber.stats.to_dict()
        assert stats["frames"] > 0
        assert stats["kind"] == SourceKind.FILE
        assert stats["resolution"] == "320x240"
        assert stats["opened_at"]

    def test_it_works_as_a_context_manager(self, video):
        with FrameGrabber(CameraSettings(source=str(video),
                                         realtime_file_playback=False)) as grabber:
            assert grabber.wait_for_frame(timeout=5) is not None
        assert grabber.is_open is False


class TestUnavailableSource:
    def test_a_dead_stream_retries_without_crashing(self):
        """An unreachable CCTV camera must not take the process down."""
        settings = CameraSettings(source="rtsp://127.0.0.1:9/nothing",
                                  reconnect_delay_s=0.1, reconnect_max_delay_s=0.2)
        grabber = FrameGrabber(settings).start()
        try:
            assert grabber.wait_for_frame(timeout=2.0) is None
            assert grabber.stats.failures >= 1
            assert grabber.stats.error
            assert grabber.is_running          # still trying
        finally:
            grabber.stop()

    def test_stop_is_safe_before_start(self):
        FrameGrabber(CameraSettings(source="0")).stop()

    def test_start_is_idempotent(self, video):
        grabber = FrameGrabber(CameraSettings(source=str(video),
                                              realtime_file_playback=True))
        grabber.start()
        grabber.start()
        try:
            assert grabber.is_running
        finally:
            grabber.stop()

    def test_wait_for_frame_times_out_cleanly(self):
        settings = CameraSettings(source="rtsp://127.0.0.1:9/nothing",
                                  reconnect_delay_s=0.1)
        grabber = FrameGrabber(settings).start()
        try:
            started = time.monotonic()
            assert grabber.wait_for_frame(timeout=0.4) is None
            assert time.monotonic() - started < 2.0
        finally:
            grabber.stop()
