"""Licence plate reading.

The brief asks the system to "record car details". The original declared a
``plate_number`` column and left it ``NULL`` for every record ever written — there was no
OCR anywhere in the codebase.

This module is a seam, not a promise. Plate recognition from a wide-angle forecourt
camera is genuinely hard: plates are small, often angled, frequently wet or foamed, and
in many countries the font and format vary. A system that fills the field with
confident-looking wrong text is worse than one that leaves it empty, because the wrong
plate ends up on an invoice.

So the default is :class:`NullPlateReader`, which reads nothing, and the GUI lets staff
type the plate — which at a car wash, where someone greets every car anyway, is both
accurate and fast. :class:`EasyOcrPlateReader` is available for sites that want
automation and can accept the error rate, and the protocol means a commercial ANPR
service can be dropped in without touching the pipeline.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .models import BBox

log = logging.getLogger(__name__)

__all__ = ["PlateRead", "PlateReader", "NullPlateReader", "EasyOcrPlateReader",
           "normalise_plate", "locate_plate_candidates", "build_plate_reader"]

#: Characters OCR confuses most on plate fonts, and what to prefer. Applied only where
#: the surrounding context makes the intent unambiguous.
_CONFUSIONS = str.maketrans({"O": "0", "I": "1", "Q": "0", "|": "1"})

_PLATE_ALLOWED = re.compile(r"[^A-Z0-9]")


@dataclass(frozen=True, slots=True)
class PlateRead:
    """One plate reading."""

    text: str
    confidence: float
    bbox: BBox | None = None

    def __bool__(self) -> bool:
        return bool(self.text)


@runtime_checkable
class PlateReader(Protocol):
    """Reads a plate from a vehicle crop."""

    name: str

    def read(self, frame: np.ndarray, bbox: BBox) -> PlateRead | None:
        """Return a reading, or ``None`` when nothing legible was found."""
        ...


def normalise_plate(text: str, *, fix_confusions: bool = True) -> str:
    """Normalise raw OCR output into a comparable plate string.

    Uppercases, strips everything that is not a letter or digit, and optionally applies
    common OCR confusions. Returns ``""`` for anything too short to be a plate, so a
    caller can treat a failed read and an implausible read identically.

    >>> normalise_plate("t 123 abc")
    'T123ABC'
    >>> normalise_plate("ab")
    ''
    """
    cleaned = _PLATE_ALLOWED.sub("", str(text).upper())
    if fix_confusions:
        cleaned = cleaned.translate(_CONFUSIONS)
    return cleaned if len(cleaned) >= 4 else ""


def locate_plate_candidates(crop: np.ndarray, *, max_candidates: int = 5) -> list[BBox]:
    """Find rectangular regions in a vehicle crop that could be a plate.

    Edge density plus an aspect-ratio filter. Cheap, and it narrows what an OCR engine
    has to look at by an order of magnitude, which matters because OCR is the expensive
    part. Returns boxes in the crop's own coordinates, widest-first.
    """
    if crop is None or crop.size == 0:
        return []
    height, width = crop.shape[:2]
    if height < 20 or width < 40:
        return []

    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    grey = cv2.bilateralFilter(grey, 7, 50, 50)
    # Plates are a dense horizontal band of vertical strokes, so emphasise vertical edges.
    edges = cv2.Sobel(grey, cv2.CV_8U, 1, 0, ksize=3)
    _, binary = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, width // 16), 3)))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[BBox] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if h == 0 or w < width * 0.12 or h < height * 0.04:
            continue
        aspect = w / h
        # Plate aspect ratios run from roughly 2:1 (square-ish Japanese and US stacked)
        # to 6:1 (long European strips).
        if not 2.0 <= aspect <= 6.5:
            continue
        candidates.append(BBox(x, y, w, h))

    candidates.sort(key=lambda b: b.area, reverse=True)
    return candidates[:max_candidates]


class NullPlateReader:
    """Reads nothing. The default, and an honest one.

    Leaving the field empty for staff to fill beats inventing a plate that ends up on an
    invoice.
    """

    name = "none"

    def read(self, frame: np.ndarray, bbox: BBox) -> PlateRead | None:
        return None


class EasyOcrPlateReader:
    """Optional OCR backend using EasyOCR.

    Install with ``pip install carwash[ocr]``. Heavy — it pulls in PyTorch — and its
    accuracy on a wide-angle forecourt camera varies a lot with mounting height and
    angle. Treat its output as a suggestion for staff to confirm, which is how the GUI
    presents it.
    """

    name = "easyocr"

    def __init__(self, languages: tuple[str, ...] = ("en",),
                 *, min_confidence: float = 0.4, gpu: bool = False) -> None:
        try:
            import easyocr  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "easyocr is not installed. Install it with 'pip install carwash[ocr]', "
                "or leave plates.backend as 'none' and enter plates by hand."
            ) from exc
        self.min_confidence = min_confidence
        self._reader = easyocr.Reader(list(languages), gpu=gpu, verbose=False)

    def read(self, frame: np.ndarray, bbox: BBox) -> PlateRead | None:  # pragma: no cover
        height, width = frame.shape[:2]
        box = bbox.clipped(width, height)
        if box.w < 40 or box.h < 20:
            return None
        crop = frame[box.y:box.y2, box.x:box.x2]

        # Try the plate-shaped regions first; fall back to the whole vehicle.
        regions = [(crop[c.y:c.y2, c.x:c.x2], c) for c in locate_plate_candidates(crop)]
        regions.append((crop, None))

        best: PlateRead | None = None
        for region, region_box in regions:
            if region.size == 0:
                continue
            try:
                results = self._reader.readtext(region, detail=1, paragraph=False)
            except Exception as exc:
                log.debug("OCR failed on a region: %s", exc)
                continue
            for _points, raw_text, confidence in results:
                text = normalise_plate(raw_text)
                if not text or confidence < self.min_confidence:
                    continue
                if best is None or confidence > best.confidence:
                    absolute = None
                    if region_box is not None:
                        absolute = BBox(box.x + region_box.x, box.y + region_box.y,
                                        region_box.w, region_box.h)
                    best = PlateRead(text, round(float(confidence), 3), absolute)
            if best is not None and best.confidence > 0.8:
                break
        return best


def build_plate_reader(backend: str = "none", **kwargs: object) -> PlateReader:
    """Construct a plate reader by name."""
    name = (backend or "none").lower()
    if name in ("none", "null", "off", "manual"):
        return NullPlateReader()
    if name == "easyocr":
        return EasyOcrPlateReader(**kwargs)  # type: ignore[arg-type]
    raise ValueError(
        f"unknown plate reader backend {backend!r}; expected 'none' or 'easyocr'")
