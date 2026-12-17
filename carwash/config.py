"""Configuration.

Two hard rules, both learned from the original ``config.py``:

1. **Importing this module performs no I/O.** The old module ran a 248 MB download from
   ``__post_init__`` at import time, which is why nothing could import it.
2. **There is exactly one source of truth.** The old module declared settings that the
   running program then re-declared and ignored.

Settings load from, in increasing precedence: built-in defaults, a JSON file, then
``CARWASH_*`` environment variables. JSON rather than TOML because the GUI writes this
file back, and the standard library can only read TOML.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

__all__ = ["Settings", "CameraSettings", "DetectorSettings", "TrackerSettings",
           "WashSettings", "PricingSettings", "ServerSettings", "load_settings",
           "save_settings", "DEFAULT_CONFIG_PATH"]

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "data" / "settings.json"


@dataclass(slots=True)
class CameraSettings:
    #: ``"0"`` for the first USB/built-in camera, an ``rtsp://``/``http://`` URL for a
    #: CCTV stream, or a path to a video file (useful for demos and tests).
    source: str = "0"
    name: str = "Main camera"
    #: How this camera is attached: ``"auto"`` (work it out from the source),
    #: ``"usb"``, ``"wifi"``, ``"ethernet"`` or ``"file"``.
    #:
    #: Wi-Fi and Ethernet cameras are identical to the capture code — both are a network
    #: stream at an ``rtsp://`` or ``http://`` address, and nothing on this side can tell
    #: them apart. Saying which it is changes no behaviour but a great deal of advice: a
    #: Wi-Fi camera on a forecourt that drops twice an hour has a signal problem, a wired
    #: one has a cable problem, and the doctor should not guess. Bluetooth is not an
    #: option because Bluetooth cannot carry video; see ``carwash/camera.py``.
    connection: str = "auto"
    width: int = 1280
    height: int = 720
    #: Re-open a dropped stream with exponential backoff between these bounds.
    reconnect_delay_s: float = 2.0
    reconnect_max_delay_s: float = 30.0
    #: Prefer TCP for RTSP. UDP drops packets under load and yields torn frames.
    rtsp_transport: str = "tcp"
    #: Replay video files at their natural frame rate instead of as fast as possible.
    realtime_file_playback: bool = True
    #: Treat the camera as stalled when no new frame has arrived for this long.
    #: On a stall the pipeline closes out the vehicles it was tracking, so a camera
    #: that drops overnight cannot leave a job pinned to the forecourt for ever.
    #: Must exceed the reconnect delay, or a routine reconnect looks like a stall.
    stall_timeout_s: float = 20.0


@dataclass(slots=True)
class DetectorSettings:
    #: ``"onnx"`` (recommended), ``"motion"`` (no model needed), or ``"auto"``.
    backend: str = "auto"
    model_name: str = "yolov10n"
    #: Long edge fed to the network. Detection runs on a downscaled copy and boxes are
    #: scaled back, which is ~4x less pixel work than detecting at 1280x720.
    input_size: int = 640
    confidence_threshold: float = 0.35
    nms_threshold: float = 0.45
    #: Detection rate in hertz, independent of the camera frame rate.
    detect_fps: float = 6.0
    #: Discard boxes smaller than this fraction of frame area (filters distant noise).
    min_area_fraction: float = 0.004
    onnx_threads: int = 4
    #: Extra ONNX Runtime execution providers to try before the CPU provider.
    onnx_providers: tuple[str, ...] = ()


@dataclass(slots=True)
class TrackerSettings:
    #: Minimum IoU for a detection to continue an existing track.
    iou_threshold: float = 0.25
    #: Fallback gate when IoU is zero: centre distance as a fraction of the frame
    #: diagonal. Resolution-independent, unlike the original fixed 100 px.
    center_gate_fraction: float = 0.06
    #: A track must be seen this many times AND this long before it can bill.
    min_hits: int = 3
    min_age_s: float = 1.0
    #: A track survives this long without a detection before it is retired. Must exceed
    #: the longest realistic occlusion (staff walking past) or cars get double-billed.
    max_age_s: float = 6.0


@dataclass(slots=True)
class WashSettings:
    #: Seconds in a bay zone before a wash is plausible.
    min_bay_seconds: float = 120.0
    #: Share of bay-ROI pixels showing motion, averaged over the visit: evidence that
    #: staff and equipment were actually working on the vehicle.
    min_activity_score: float = 0.02
    #: Histogram distance between the entry and exit crops of the vehicle.
    min_appearance_delta: float = 0.08
    #: Of {dwell, activity, appearance}, how many must pass for an automatic verdict.
    min_signals: int = 2
    #: Route every detected wash to a human before it is billed. Strongly recommended:
    #: a false positive otherwise bills a customer who was never served.
    require_confirmation: bool = True
    #: Sample bay activity at most this often, in hertz.
    activity_sample_fps: float = 2.0


@dataclass(slots=True)
class PricingSettings:
    """What is charged, and in what money.

    Two currencies, because they answer different questions:

    * ``price_currency`` — the currency the ``services`` prices below are *written in*.
    * ``charge_currency`` — the currency the customer is actually *billed in*.

    Leave them equal, which is the normal case: a Tanzanian site sets both to ``"TZS"``
    and writes shilling prices. Set them differently only to keep one price list and
    bill in another currency, in which case ``exchange_rates`` supplies the conversion.
    """

    #: Currency the ``services`` prices are expressed in.
    price_currency: str = "USD"
    #: Currency customers are billed and reported in. Equal to ``price_currency``
    #: unless you are deliberately converting.
    charge_currency: str = "USD"
    #: Units per 1 ``rate_base`` unit, as decimal strings. Only consulted when
    #: ``price_currency`` and ``charge_currency`` differ. Edited from the GUI.
    exchange_rates: dict[str, str] = field(default_factory=lambda: {
        "USD": "1", "TZS": "2600", "KES": "129.5", "UGX": "3700", "EUR": "0.92",
    })
    #: Currency the ``exchange_rates`` above are quoted against.
    rate_base: str = "USD"
    #: Add or override currency definitions: ``code -> {symbol, exponent,
    #: cash_rounding, ...}``. Lets a site use a currency this build has never heard of,
    #: or change how an existing one rounds, without a code change.
    custom_currencies: dict[str, dict[str, Any]] = field(default_factory=dict)

    #: Service code applied when a wash is detected but no specific service is chosen.
    default_service: str = "basic"
    #: ``code -> {name, price, description, minutes}``. Prices are decimal *strings*
    #: in ``price_currency``, parsed through ``Decimal`` — never floats.
    #: See carwash/money.py.
    services: dict[str, dict[str, Any]] = field(default_factory=lambda: {
        "basic": {"name": "Basic Wash", "price": "10.00",
                  "description": "Exterior rinse and dry", "minutes": 15},
        "full": {"name": "Full Wash", "price": "25.00",
                 "description": "Exterior wash, wheels, interior vacuum", "minutes": 30},
        "premium": {"name": "Premium Detail", "price": "45.00",
                    "description": "Full wash, wax, interior detail", "minutes": 60},
    })
    #: Multipliers by detected vehicle class, as decimal strings.
    vehicle_multipliers: dict[str, str] = field(default_factory=lambda: {
        "car": "1.00", "van": "1.20", "truck": "1.30", "bus": "1.50",
        "motorcycle": "0.60", "motorbike": "0.60",
    })

    @property
    def currency(self) -> str:
        """The currency amounts are stored and reported in."""
        return self.charge_currency

    @property
    def converts(self) -> bool:
        return self.price_currency.upper() != self.charge_currency.upper()


@dataclass(slots=True)
class ServerSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    #: JPEG quality for the live MJPEG stream, 1-100. Lower means less bandwidth.
    stream_quality: int = 70
    #: Cap the streamed frame rate; the pipeline keeps running at full speed regardless.
    stream_fps: float = 12.0
    stream_width: int = 960


@dataclass(slots=True)
class Settings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    detector: DetectorSettings = field(default_factory=DetectorSettings)
    tracker: TrackerSettings = field(default_factory=TrackerSettings)
    wash: WashSettings = field(default_factory=WashSettings)
    pricing: PricingSettings = field(default_factory=PricingSettings)
    server: ServerSettings = field(default_factory=ServerSettings)

    site_name: str = "Car Wash"
    #: IANA zone used to decide which calendar day a job belongs to, and for display.
    timezone: str = "local"
    data_dir: str = str(_PROJECT_ROOT / "data")
    models_dir: str = str(_PROJECT_ROOT / "models")
    log_level: str = "INFO"
    #: Keep snapshots for this many days; 0 disables pruning.
    snapshot_retention_days: int = 30

    # -- derived paths ----------------------------------------------------------
    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir)

    @property
    def database_path(self) -> Path:
        return self.data_path / "carwash.db"

    @property
    def snapshots_path(self) -> Path:
        return self.data_path / "snapshots"

    @property
    def zones_path(self) -> Path:
        return self.data_path / "zones.json"

    def ensure_dirs(self) -> None:
        """Create the directories this configuration refers to.

        Called explicitly by whoever is about to write, never at import time.
        """
        for path in (self.data_path, self.models_path, self.snapshots_path):
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(value: Any, target_type: Any) -> Any:
    """Best-effort coercion of a JSON/env value to a dataclass field's type."""
    origin = getattr(target_type, "__origin__", None)
    if origin is tuple:
        return tuple(value) if isinstance(value, (list, tuple)) else (value,)
    if target_type is bool or target_type == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    for caster in (int, float, str):
        if target_type is caster or target_type == caster.__name__:
            return caster(value)
    return value


def _apply_mapping(obj: Any, data: dict[str, Any]) -> None:
    """Recursively overlay a mapping onto a dataclass instance, ignoring unknown keys."""
    by_name = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        spec = by_name.get(key)
        if spec is None:
            continue
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply_mapping(current, value)
        elif isinstance(current, dict) and isinstance(value, dict):
            setattr(obj, key, value)
        else:
            setattr(obj, key, _coerce(value, spec.type))


def _apply_env(settings: Settings, environ: dict[str, str] | None = None) -> None:
    """Overlay ``CARWASH_SECTION_FIELD`` / ``CARWASH_FIELD`` environment variables.

    Example: ``CARWASH_CAMERA_SOURCE=rtsp://cam.local/stream`` or
    ``CARWASH_SERVER_PORT=9000``. Deployment knobs should not require editing a file.
    """
    env = os.environ if environ is None else environ
    sections = {f.name: getattr(settings, f.name)
                for f in fields(settings) if is_dataclass(getattr(settings, f.name))}
    for raw_key, raw_value in env.items():
        if not raw_key.startswith("CARWASH_"):
            continue
        suffix = raw_key[len("CARWASH_"):].lower()
        for section_name, section in sections.items():
            prefix = f"{section_name}_"
            if suffix.startswith(prefix):
                field_name = suffix[len(prefix):]
                spec = {f.name: f for f in fields(section)}.get(field_name)
                if spec is not None:
                    setattr(section, field_name, _coerce(raw_value, spec.type))
                break
        else:
            spec = {f.name: f for f in fields(settings)}.get(suffix)
            if spec is not None and not is_dataclass(getattr(settings, suffix)):
                setattr(settings, suffix, _coerce(raw_value, spec.type))


def load_settings(path: str | Path | None = None,
                  environ: dict[str, str] | None = None) -> Settings:
    """Load settings. Never raises on a missing file; does raise on malformed JSON.

    A missing config file is normal (first run). A corrupt one is not, and silently
    falling back to defaults would hide an operator's broken edit.
    """
    settings = Settings()
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if config_path.is_file():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{config_path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{config_path} must contain a JSON object")
        _apply_mapping(settings, data)
    _apply_env(settings, environ)
    _validate_connection(settings.camera)
    return settings


def _validate_connection(camera: CameraSettings) -> None:
    """Check ``connection`` against the source it claims to describe.

    A mismatch is almost always a copied-and-edited settings file, and it matters because
    every piece of troubleshooting advice downstream reads this field.
    """
    from .camera import CONNECTIONS, infer_connection

    value = str(camera.connection or "auto").strip().lower()
    if value not in CONNECTIONS:
        if value in {"bluetooth", "bt", "ble"}:
            raise ValueError(
                f"camera {camera.name!r}: Bluetooth cannot carry a camera feed. It is "
                "used to pair and configure a camera; the video then comes over Wi-Fi at "
                "an http:// or rtsp:// address. Set connection to 'wifi' and put that "
                "address in source.")
        raise ValueError(
            f"camera {camera.name!r}: connection must be one of "
            f"{', '.join(CONNECTIONS)}, not {value!r}")
    camera.connection = value
    if value == "auto":
        return

    actual = infer_connection(camera.source)
    expected = {"usb": "usb", "file": "file",
                "wifi": "network", "ethernet": "network"}[value]
    if actual != expected:
        looks_like = {"usb": "a USB or built-in camera index",
                      "network": "a network address",
                      "file": "a file path"}[actual]
        raise ValueError(
            f"camera {camera.name!r}: connection is {value!r} but its source "
            f"{camera.source!r} is {looks_like}. A Wi-Fi or Ethernet camera needs its "
            "rtsp:// or http:// address here; a USB camera needs a number such as '0'.")


def save_settings(settings: Settings, path: str | Path | None = None) -> Path:
    """Write settings as JSON, atomically, so a crash cannot truncate the file."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_suffix(config_path.suffix + ".tmp")
    tmp.write_text(json.dumps(settings.to_dict(), indent=2, sort_keys=False) + "\n",
                   encoding="utf-8")
    tmp.replace(config_path)
    return config_path
