"""Configuration loading, and the currency registry.

The original ``config.py`` performed a 248 MB download at import time and was then never
imported by anything, while the running program hardcoded its own copies of every setting
(docs/DIAGNOSIS.md sections 3.1 and 3.4).
"""

from __future__ import annotations

import json
import sys

import pytest

from carwash.config import (DEFAULT_CONFIG_PATH, CameraSettings, PricingSettings,
                            Settings, load_settings, save_settings)
from carwash.currency import (CURRENCIES, Currency, CurrencyRegistry, UnknownCurrency,
                              get_currency)


class TestNoImportSideEffects:
    def test_importing_config_does_no_network_io(self, monkeypatch):
        """The defect that made the original config module unusable."""
        import urllib.request

        def forbidden(*args, **kwargs):
            raise AssertionError("config performed network I/O at import time")

        monkeypatch.setattr(urllib.request, "urlopen", forbidden)
        monkeypatch.setattr(urllib.request, "urlretrieve", forbidden)
        for module in [m for m in sys.modules if m.startswith("carwash.config")]:
            del sys.modules[module]
        import carwash.config  # noqa: F401

    def test_constructing_settings_creates_no_directories(self, tmp_path):
        """Directory creation is explicit, via ensure_dirs()."""
        target = tmp_path / "nothing-here"
        Settings(data_dir=str(target))
        assert not target.exists()

    def test_ensure_dirs_creates_them(self, tmp_path):
        settings = Settings(data_dir=str(tmp_path / "d"),
                            models_dir=str(tmp_path / "m"))
        settings.ensure_dirs()
        assert settings.data_path.is_dir()
        assert settings.models_path.is_dir()
        assert settings.snapshots_path.is_dir()


class TestLoading:
    def test_defaults_when_no_file_exists(self, tmp_path):
        settings = load_settings(tmp_path / "absent.json", environ={})
        assert settings.server.port == 8000
        assert settings.pricing.charge_currency == "USD"
        assert settings.detector.backend == "auto"

    def test_a_file_overlays_the_defaults(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({
            "site_name": "Zeke Wash",
            "camera": {"source": "rtsp://cam/stream"},
            "server": {"port": 9000},
        }))
        settings = load_settings(path, environ={})
        assert settings.site_name == "Zeke Wash"
        assert settings.camera.source == "rtsp://cam/stream"
        assert settings.server.port == 9000
        assert settings.camera.width == 1280        # untouched keys keep their defaults

    def test_unknown_keys_are_ignored(self, tmp_path):
        """A newer settings file must not break an older build."""
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"future_feature": True,
                                    "camera": {"unknown": 1, "source": "3"}}))
        settings = load_settings(path, environ={})
        assert settings.camera.source == "3"

    def test_malformed_json_raises_rather_than_silently_defaulting(self, tmp_path):
        """An operator's broken edit must be reported, not quietly discarded."""
        path = tmp_path / "settings.json"
        path.write_text("{not valid")
        with pytest.raises(ValueError, match="not valid JSON"):
            load_settings(path, environ={})

    def test_a_non_object_document_is_refused(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text("[1, 2, 3]")
        with pytest.raises(ValueError, match="must contain a JSON object"):
            load_settings(path, environ={})


class TestEnvironmentOverrides:
    @pytest.mark.parametrize("variable,value,getter,expected", [
        ("CARWASH_SERVER_PORT", "9999", lambda s: s.server.port, 9999),
        ("CARWASH_CAMERA_SOURCE", "rtsp://x/y", lambda s: s.camera.source, "rtsp://x/y"),
        ("CARWASH_CAMERA_STALL_TIMEOUT_S", "45",
         lambda s: s.camera.stall_timeout_s, 45.0),
        ("CARWASH_SITE_NAME", "Zeke Wash", lambda s: s.site_name, "Zeke Wash"),
        ("CARWASH_DETECTOR_BACKEND", "motion", lambda s: s.detector.backend, "motion"),
        ("CARWASH_PRICING_CHARGE_CURRENCY", "TZS",
         lambda s: s.pricing.charge_currency, "TZS"),
        ("CARWASH_WASH_REQUIRE_CONFIRMATION", "false",
         lambda s: s.wash.require_confirmation, False),
        ("CARWASH_DETECTOR_CONFIDENCE_THRESHOLD", "0.6",
         lambda s: s.detector.confidence_threshold, 0.6),
    ])
    def test_overrides(self, tmp_path, variable, value, getter, expected):
        settings = load_settings(tmp_path / "absent.json", environ={variable: value})
        assert getter(settings) == expected

    def test_types_are_coerced_not_left_as_strings(self, tmp_path):
        settings = load_settings(tmp_path / "absent.json",
                                 environ={"CARWASH_SERVER_PORT": "9999"})
        assert isinstance(settings.server.port, int)

    def test_the_environment_wins_over_the_file(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"server": {"port": 9000}}))
        settings = load_settings(path, environ={"CARWASH_SERVER_PORT": "7777"})
        assert settings.server.port == 7777

    def test_unrelated_variables_are_ignored(self, tmp_path):
        settings = load_settings(tmp_path / "absent.json",
                                 environ={"PATH": "/usr/bin", "CARWASH_NOPE": "x"})
        assert settings.server.port == 8000


class TestSaving:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "settings.json"
        original = Settings(site_name="Zeke Wash")
        original.camera = CameraSettings(source="rtsp://cam/1", name="Bay")
        original.pricing.charge_currency = "TZS"
        save_settings(original, path)

        loaded = load_settings(path, environ={})
        assert loaded.site_name == "Zeke Wash"
        assert loaded.camera.source == "rtsp://cam/1"
        assert loaded.pricing.charge_currency == "TZS"

    def test_saving_is_atomic(self, tmp_path):
        path = tmp_path / "settings.json"
        save_settings(Settings(), path)
        save_settings(Settings(), path)
        assert not list(tmp_path.glob("*.tmp"))

    def test_the_file_is_human_readable(self, tmp_path):
        path = tmp_path / "settings.json"
        save_settings(Settings(), path)
        text = path.read_text()
        assert text.endswith("\n")
        assert "\n  " in text            # indented, not one long line


class TestDerivedPaths:
    def test_paths_hang_off_the_data_directory(self, tmp_path):
        settings = Settings(data_dir=str(tmp_path))
        assert settings.database_path == tmp_path / "carwash.db"
        assert settings.snapshots_path == tmp_path / "snapshots"
        assert settings.zones_path == tmp_path / "zones.json"

    def test_the_default_config_path_is_under_the_project(self):
        assert DEFAULT_CONFIG_PATH.name == "settings.json"


class TestPricingSettings:
    def test_a_single_currency_site_does_not_convert(self):
        pricing = PricingSettings(price_currency="TZS", charge_currency="TZS")
        assert pricing.converts is False
        assert pricing.currency == "TZS"

    def test_differing_currencies_convert(self):
        assert PricingSettings(price_currency="USD",
                               charge_currency="TZS").converts is True

    def test_case_is_ignored_when_comparing(self):
        assert PricingSettings(price_currency="usd",
                               charge_currency="USD").converts is False


class TestCurrencyRegistry:
    def test_east_african_currencies_are_built_in(self):
        for code in ("TZS", "KES", "UGX", "RWF", "ZAR", "NGN", "GHS", "ETB"):
            assert code in CURRENCIES

    @pytest.mark.parametrize("code,exponent", [
        ("USD", 2), ("EUR", 2), ("KES", 2), ("ZAR", 2),
        ("TZS", 0), ("UGX", 0), ("JPY", 0), ("RWF", 0),
        ("BHD", 3),
    ])
    def test_exponents_follow_iso_4217(self, code, exponent):
        assert get_currency(code).exponent == exponent

    def test_minor_per_major_derives_from_the_exponent(self):
        assert get_currency("USD").minor_per_major == 100
        assert get_currency("TZS").minor_per_major == 1
        assert get_currency("BHD").minor_per_major == 1000

    def test_shilling_currencies_round_to_practical_cash_amounts(self):
        assert get_currency("TZS").cash_rounding == 100
        assert get_currency("UGX").cash_rounding == 100
        assert get_currency("USD").cash_rounding == 1

    def test_an_unknown_code_explains_how_to_add_one(self):
        with pytest.raises(UnknownCurrency) as exc:
            get_currency("XXZ")
        assert "custom_currencies" in str(exc.value)

    def test_lookup_is_case_insensitive(self):
        assert get_currency("tzs").code == "TZS"

    def test_try_get_returns_a_default(self):
        assert CURRENCIES.try_get("XXZ") is None
        assert CURRENCIES.try_get("XXZ", get_currency("USD")).code == "USD"

    def test_an_invalid_exponent_is_refused(self):
        for exponent in (-1, 5):
            with pytest.raises(ValueError, match="exponent must be 0-4"):
                Currency("TST", "Test", "T", exponent=exponent)

    def test_negative_cash_rounding_is_refused(self):
        with pytest.raises(ValueError, match="cash_rounding cannot be negative"):
            Currency("TST", "Test", "T", cash_rounding=-1)

    def test_a_copy_is_independent(self):
        registry = CURRENCIES.copy()
        registry.register(Currency("XTS", "Test", "X"))
        assert "XTS" in registry
        assert "XTS" not in CURRENCIES

    def test_registering_a_new_currency_from_a_mapping(self):
        registry = CurrencyRegistry()
        registry.register_many({"XCW": {"name": "Wash Token", "symbol": "◆",
                                        "exponent": 0}})
        currency = registry.get("XCW")
        assert currency.name == "Wash Token"
        assert currency.exponent == 0

    def test_patching_an_existing_currency_preserves_other_fields(self):
        registry = CURRENCIES.copy()
        registry.register_many({"TZS": {"cash_rounding": 500}})
        currency = registry.get("TZS")
        assert currency.cash_rounding == 500
        assert currency.symbol == "TSh"
        assert currency.exponent == 0

    def test_unknown_definition_keys_are_ignored(self):
        registry = CurrencyRegistry()
        registry.register_many({"XCW": {"name": "Token", "nonsense": True}})
        assert registry.get("XCW").name == "Token"

    def test_a_definition_with_no_fields_gets_sensible_defaults(self):
        registry = CurrencyRegistry()
        registry.register_many({"XCW": {}})
        currency = registry.get("XCW")
        assert currency.code == "XCW"
        assert currency.exponent == 2

    def test_to_list_is_json_safe_and_sorted(self):
        entries = CURRENCIES.to_list()
        json.dumps(entries)
        assert [e["code"] for e in entries] == sorted(e["code"] for e in entries)


class TestStallTimeoutDefault:
    """The default has to sit between two other timings to behave sensibly."""

    def test_it_outlasts_several_reconnect_attempts(self):
        """A camera that blips and comes straight back is not a stall."""
        c = CameraSettings()
        assert c.stall_timeout_s > c.reconnect_delay_s * 4

    def test_it_fires_before_the_backoff_reaches_its_ceiling(self):
        """Otherwise a dead feed could hold a job open for minutes."""
        c = CameraSettings()
        assert c.stall_timeout_s < c.reconnect_max_delay_s

    def test_zero_is_accepted_as_a_deliberate_opt_out(self, tmp_path):
        path = tmp_path / "settings.json"
        path.write_text(json.dumps({"camera": {"stall_timeout_s": 0}}))
        assert load_settings(path, environ={}).camera.stall_timeout_s == 0
