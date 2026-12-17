"""Verified model downloads.

This module exists because of the single defect that stopped the original system from
working at all: ``models/yolov3.weights`` was 100 MB of a 248 MB file, OpenCV loaded it
without complaint, and the network then emitted ``NaN``. Because the download guard was
``os.path.exists()``, the corrupt file was never re-fetched. See docs/DIAGNOSIS.md
section 1.

The rules here are the inverse of that failure:

* Download to a temporary ``.part`` file, never to the destination path.
* Verify **byte length and SHA-256** before the file is allowed to exist at its real path.
* Move into place with ``os.replace``, which is atomic on POSIX — a reader either sees
  the old file or the complete new one, never a partial one.
* A file that fails verification is **deleted and re-fetched**, not trusted.
* Model URLs are pinned to an immutable commit, so "the upstream file changed" cannot
  silently invalidate a recorded hash.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

__all__ = ["ModelSpec", "MODEL_REGISTRY", "ensure_model", "verify_file",
           "sha256_of", "ModelError", "ChecksumError"]

ProgressFn = Callable[[int, int], None]

_CHUNK = 1 << 20  # 1 MiB


class ModelError(RuntimeError):
    """Raised when a model cannot be obtained."""


class ChecksumError(ModelError):
    """Raised when a file's contents do not match its specification."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """An exactly-identified model file."""

    name: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    #: What the network expects and emits, so the detector can decode it correctly.
    input_size: int = 640
    layout: str = "yolov10"
    description: str = ""
    licence: str = ""

    def path_in(self, directory: str | Path) -> Path:
        return Path(directory) / self.filename


#: Known-good models. Verified by download on 2026-12-17.
#:
#: The URL is pinned to a git commit rather than a branch: a ``resolve/main`` URL points
#: at a mutable ref, so the bytes behind it can change and turn a correct recorded hash
#: into a spurious corruption error.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "yolov10n": ModelSpec(
        name="yolov10n",
        filename="yolov10n.onnx",
        url=(
            "https://huggingface.co/onnx-community/yolov10n/resolve/"
            "57657320425ee34056408a57ad9d29c4d4815bd8/onnx/model.onnx"
        ),
        sha256="a77dd863933f184a19e84361c64b788228a7c7dacc2c78939239a96ad3efca3b",
        size_bytes=9_386_116,
        input_size=640,
        layout="yolov10",
        description=(
            "YOLOv10-nano, COCO-80. NMS-free: emits [x1,y1,x2,y2,score,class] already "
            "sorted by score. ~33 ms/frame on an i7-9750H at 640x640."
        ),
        licence="Model weights AGPL-3.0 (Ultralytics); onnxruntime is MIT.",
    ),
}


def sha256_of(path: str | Path, *, chunk_size: int = _CHUNK) -> str:
    """Hex SHA-256 of a file, read in chunks so model size does not drive memory use."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: str | Path, spec: ModelSpec) -> None:
    """Raise unless the file at ``path`` is exactly the file ``spec`` describes.

    Size is checked first because it is free and catches the truncation case with a
    message that says what actually went wrong, rather than an opaque hash mismatch.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise ModelError(f"{file_path} does not exist")

    actual_size = file_path.stat().st_size
    if actual_size != spec.size_bytes:
        raise ChecksumError(
            f"{file_path} is {actual_size:,} bytes but {spec.name} should be "
            f"{spec.size_bytes:,} bytes "
            f"({actual_size / spec.size_bytes:.0%} of the expected size) — "
            "the download was incomplete"
        )

    actual_hash = sha256_of(file_path)
    if actual_hash.lower() != spec.sha256.lower():
        raise ChecksumError(
            f"{file_path} has SHA-256 {actual_hash} but {spec.name} should be "
            f"{spec.sha256} — the file is corrupt or is not the expected model"
        )


def is_valid(path: str | Path, spec: ModelSpec) -> bool:
    """Non-raising form of :func:`verify_file`."""
    try:
        verify_file(path, spec)
    except ModelError:
        return False
    return True


def _download_to_temp(spec: ModelSpec, destination: Path,
                      progress: ProgressFn | None, timeout: float) -> Path:
    """Fetch into a sibling ``.part`` file and return its path."""
    part = destination.with_name(destination.name + ".part")
    part.unlink(missing_ok=True)
    request = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "carwash-model-fetch/1.0", "Accept": "*/*"},
    )
    downloaded = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            declared = response.headers.get("Content-Length")
            total = int(declared) if declared and declared.isdigit() else spec.size_bytes
            with open(part, "wb") as handle:
                while chunk := response.read(_CHUNK):
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        progress(downloaded, total)
                handle.flush()
                os.fsync(handle.fileno())  # the hash must cover what reached the disk
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        part.unlink(missing_ok=True)
        raise ModelError(f"could not download {spec.name} from {spec.url}: {exc}") from exc
    return part


def ensure_model(
    spec: ModelSpec | str,
    models_dir: str | Path,
    *,
    progress: ProgressFn | None = None,
    allow_download: bool = True,
    timeout: float = 60.0,
    attempts: int = 2,
) -> Path:
    """Return the path to a verified copy of ``spec``, downloading it if needed.

    Raises :class:`ModelError` rather than returning a path to a file that failed
    verification. Returning a bad path is what the original code did, and it is how a
    corrupt model becomes a system that runs but detects nothing.

    Set ``allow_download=False`` to verify an existing file without touching the network.
    """
    if isinstance(spec, str):
        try:
            spec = MODEL_REGISTRY[spec]
        except KeyError as exc:
            raise ModelError(
                f"unknown model {spec!r}; known models: {sorted(MODEL_REGISTRY)}"
            ) from exc

    directory = Path(models_dir)
    destination = spec.path_in(directory)

    if destination.exists():
        try:
            verify_file(destination, spec)
        except ChecksumError as exc:
            if not allow_download:
                raise
            # Do not trust it and do not leave it where it can be loaded again. Keep a
            # copy beside it so a genuinely different model is not destroyed silently.
            quarantine = destination.with_name(destination.name + ".corrupt")
            log.warning("%s; quarantining to %s and re-downloading", exc, quarantine.name)
            shutil.move(str(destination), str(quarantine))
        else:
            log.debug("%s already present and verified", destination)
            return destination

    if not allow_download:
        raise ModelError(
            f"{destination} is missing and downloads are disabled. "
            f"Fetch it manually from {spec.url}"
        )

    directory.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        log.info("Downloading %s (%.1f MB), attempt %d/%d",
                 spec.name, spec.size_bytes / 1e6, attempt, attempts)
        try:
            part = _download_to_temp(spec, destination, progress, timeout)
            verify_file(part, spec)
        except ModelError as exc:
            last_error = exc
            log.warning("Attempt %d failed: %s", attempt, exc)
            destination.with_name(destination.name + ".part").unlink(missing_ok=True)
            continue
        # Atomic on POSIX: no reader can observe a partially written model.
        os.replace(part, destination)
        log.info("%s verified and installed at %s", spec.name, destination)
        return destination

    raise ModelError(
        f"could not obtain a valid copy of {spec.name} after {attempts} attempts: "
        f"{last_error}"
    )
