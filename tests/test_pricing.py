"""Pricing: service-based, multi-currency, and never charging an unserved customer.

The original charged ``$10 + $2.50/min`` to everything that appeared on camera, so a car
that parked for twenty minutes and was never touched owed $47.50 (docs/DIAGNOSIS.md
section 2).
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from carwash.config import PricingSettings
from carwash.currency import CURRENCIES
from carwash.models import Job, PaymentStatus
from carwash.money import format_money
from carwash.pricing import PricingError, Service, ServiceCatalogue, apply_pricing, price_job
from carwash.rates import RateUnavailable, StaticRateProvider


@pytest.fixture
def usd() -> ServiceCatalogue:
    return ServiceCatalogue.from_settings(PricingSettings(),
                                          registry=CURRENCIES.copy())


@pytest.fixture
def tzs(tzs_pricing) -> ServiceCatalogue:
    return ServiceCatalogue.from_settings(tzs_pricing, registry=CURRENCIES.copy())


def washed(**kwargs) -> Job:
    return Job(wash_detected=True, **kwargs)


class TestTheCentralRule:
    def test_an_unwashed_vehicle_owes_nothing(self, usd):
        """The original billed $47.50 for exactly this."""
        job = Job(site_seconds=1200, wash_detected=False)
        apply_pricing(job, usd)
        assert job.amount_due == 0
        assert job.payment_status is PaymentStatus.NOT_APPLICABLE

    def test_an_unserved_customer_is_not_a_debtor(self, usd):
        """NOT_APPLICABLE, not UNPAID: nothing is owed, so nothing is outstanding."""
        job = Job(wash_detected=False)
        apply_pricing(job, usd)
        assert job.payment_status is not PaymentStatus.UNPAID

    def test_time_on_site_does_not_affect_the_price(self, usd):
        quick = washed(service_code="full", site_seconds=60)
        slow = washed(service_code="full", site_seconds=7200)
        apply_pricing(quick, usd)
        apply_pricing(slow, usd)
        assert quick.amount_due == slow.amount_due == 2500

    def test_a_washed_vehicle_owes_its_service_price(self, usd):
        job = washed(service_code="premium")
        apply_pricing(job, usd)
        assert job.amount_due == 4500
        assert job.payment_status is PaymentStatus.UNPAID

    def test_a_wash_without_a_service_gets_the_default(self, usd):
        job = washed()
        apply_pricing(job, usd)
        assert job.service_code == "basic"
        assert job.amount_due == 1000


class TestHumanOverride:
    def test_a_human_rejection_zeroes_the_charge(self, usd):
        job = Job(wash_detected=True, service_code="full", wash_confirmed=False)
        apply_pricing(job, usd)
        assert job.amount_due == 0

    def test_a_human_confirmation_charges_despite_the_detector(self, usd):
        job = Job(wash_detected=False, wash_confirmed=True, service_code="full")
        apply_pricing(job, usd)
        assert job.amount_due == 2500

    def test_repricing_does_not_undo_a_payment(self, usd):
        job = washed(service_code="full", payment_status=PaymentStatus.PAID)
        apply_pricing(job, usd)
        assert job.payment_status is PaymentStatus.PAID

    def test_repricing_does_not_undo_a_waiver(self, usd):
        job = washed(service_code="full", payment_status=PaymentStatus.WAIVED)
        apply_pricing(job, usd)
        assert job.payment_status is PaymentStatus.WAIVED

    def test_a_waiver_survives_being_marked_unwashed(self, usd):
        job = Job(wash_detected=False, payment_status=PaymentStatus.WAIVED)
        _amount, status = price_job(job, usd)
        assert status is PaymentStatus.WAIVED


class TestVehicleMultipliers:
    @pytest.mark.parametrize("vehicle,expected", [
        ("car", 2500),          # 25.00 x 1.00
        ("van", 3000),          # 25.00 x 1.20
        ("truck", 3250),        # 25.00 x 1.30
        ("bus", 3750),          # 25.00 x 1.50
        ("motorcycle", 1500),   # 25.00 x 0.60
        ("motorbike", 1500),    # the other COCO spelling
    ])
    def test_surcharges(self, usd, vehicle, expected):
        assert usd.price_for("full", vehicle) == expected

    def test_an_unknown_class_is_charged_the_base_rate(self, usd):
        """Better than inventing a surcharge the operator cannot explain."""
        assert usd.price_for("full", "spaceship") == 2500
        assert usd.price_for("full", "") == 2500

    def test_the_class_is_matched_case_insensitively(self, usd):
        assert usd.price_for("full", "TRUCK") == usd.price_for("full", "truck")

    def test_multipliers_round_half_up_to_the_minor_unit(self, usd):
        """1.3 x 4500 is 5850 exactly; no float tail."""
        assert usd.price_for("premium", "truck") == 5850


class TestCatalogue:
    def test_services_are_parsed_from_decimal_strings(self, usd):
        assert usd.require("basic").price == 1000
        assert usd.require("full").price == 2500

    def test_an_unknown_service_lists_the_valid_ones(self, usd):
        with pytest.raises(PricingError, match="unknown service"):
            usd.require("gold")
        with pytest.raises(PricingError) as exc:
            usd.require("gold")
        assert "basic" in str(exc.value)

    def test_an_empty_catalogue_is_refused(self):
        with pytest.raises(PricingError, match="cannot be empty"):
            ServiceCatalogue([])

    def test_a_default_outside_the_catalogue_is_refused(self):
        with pytest.raises(PricingError, match="not in the catalogue"):
            ServiceCatalogue([Service("basic", "Basic", 1000)],
                             default_service="premium")

    def test_a_service_without_a_price_is_refused(self):
        settings = PricingSettings(services={"basic": {"name": "Basic"}})
        with pytest.raises(PricingError, match="has no price"):
            ServiceCatalogue.from_settings(settings, registry=CURRENCIES.copy())

    def test_an_unknown_currency_is_refused_with_guidance(self):
        settings = PricingSettings(price_currency="XXZ")
        with pytest.raises(PricingError, match="unknown currency"):
            ServiceCatalogue.from_settings(settings, registry=CURRENCIES.copy())

    def test_membership_and_iteration(self, usd):
        assert "basic" in usd
        assert "gold" not in usd
        assert len(usd) == 3
        assert {s.code for s in usd} == {"basic", "full", "premium"}


class TestTanzanianShillings:
    def test_prices_are_stored_in_whole_shillings(self, tzs):
        assert tzs.require("full").price == 20_000
        assert tzs.currency == "TZS"
        assert tzs.converts is False

    def test_display(self, tzs):
        assert format_money(tzs.price_for("full"), "TZS") == "TSh 20,000"
        assert format_money(tzs.price_for("premium"), "TZS") == "TSh 35,000"

    def test_a_surcharge_lands_on_the_cash_rounding_step(self, tzs):
        """20,000 x 1.3 = 26,000, already a round hundred."""
        assert tzs.price_for("full", "truck") == 26_000

    def test_an_awkward_multiplier_is_rounded_to_cash(self, tzs_pricing):
        tzs_pricing.vehicle_multipliers = {"car": "1.00", "truck": "1.37"}
        catalogue = ServiceCatalogue.from_settings(tzs_pricing,
                                                   registry=CURRENCIES.copy())
        # 20,000 x 1.37 = 27,400 -> already on the 100 step
        assert catalogue.price_for("full", "truck") == 27_400

    def test_billing_a_whole_day_in_tzs_is_exact(self, tzs):
        total = sum(tzs.price_for("full") for _ in range(50))
        assert total == 1_000_000
        assert format_money(total, "TZS") == "TSh 1,000,000"

    def test_a_job_priced_in_tzs_records_the_currency(self, tzs):
        job = washed(service_code="full")
        apply_pricing(job, tzs)
        assert job.currency == "TZS"
        assert job.to_dict()["amount_due_display"] == "TSh 20,000"


class TestCurrencyConversion:
    @pytest.fixture
    def converting(self) -> ServiceCatalogue:
        settings = PricingSettings(price_currency="USD", charge_currency="TZS",
                                   exchange_rates={"USD": "1", "TZS": "2600"})
        return ServiceCatalogue.from_settings(settings, registry=CURRENCIES.copy())

    def test_prices_are_converted_for_billing(self, converting):
        assert converting.converts is True
        assert converting.exchange_rate == Decimal("2600")
        assert converting.price_for("full") == 65_000       # $25.00 -> TSh 65,000

    def test_the_multiplier_is_applied_before_conversion(self, converting):
        """Multiplying then converting rounds once; the other order rounds twice."""
        assert converting.price_for("full", "bus") == 97_500   # 37.50 x 2600

    def test_a_quote_shows_both_currencies(self, converting):
        quote = converting.quote("full")
        assert quote["price_display"] == "$25.00"
        assert quote["charge_display"] == "TSh 65,000"
        assert quote["converted"] is True
        assert quote["exchange_rate"] == "2600"

    def test_the_billing_currency_can_be_switched_at_runtime(self, converting):
        converting.set_charge_currency("USD")
        assert converting.converts is False
        assert converting.price_for("full") == 2500
        converting.set_charge_currency("TZS")
        assert converting.price_for("full") == 65_000

    def test_switching_to_a_currency_with_no_rate_fails_at_the_point_of_choosing(
            self, converting):
        """Better than discovering it at the till."""
        with pytest.raises(LookupError):
            converting.set_charge_currency("BRL")
        assert converting.charge_currency.code == "TZS"   # unchanged

    def test_a_missing_rate_is_reported_as_a_pricing_error(self):
        settings = PricingSettings(price_currency="USD", charge_currency="GHS",
                                   exchange_rates={"USD": "1"})
        catalogue = ServiceCatalogue.from_settings(settings,
                                                   registry=CURRENCIES.copy())
        with pytest.raises(PricingError, match="no exchange rate"):
            catalogue.price_for("full")

    def test_describe_surfaces_a_rate_problem_without_raising(self):
        settings = PricingSettings(price_currency="USD", charge_currency="GHS",
                                   exchange_rates={"USD": "1"})
        catalogue = ServiceCatalogue.from_settings(settings,
                                                   registry=CURRENCIES.copy())
        described = catalogue.describe()
        assert described["exchange_rate"] is None
        assert "no exchange rate" in described["exchange_rate_error"]

    def test_a_rate_change_takes_effect_immediately(self, converting):
        provider = converting.rate_provider
        assert converting.price_for("full") == 65_000
        provider.set("TZS", "2700")
        assert converting.price_for("full") == 67_500


class TestCustomCurrency:
    def test_a_currency_this_build_never_heard_of(self):
        settings = PricingSettings(
            price_currency="XCW", charge_currency="XCW", default_service="basic",
            custom_currencies={"XCW": {"name": "Wash Token", "symbol": "◆",
                                       "exponent": 0, "cash_rounding": 5}},
            services={"basic": {"name": "Basic", "price": "12"}})
        registry = CURRENCIES.copy()
        catalogue = ServiceCatalogue.from_settings(settings, registry=registry)
        # 12 x 1.3 = 15.6 -> 16 -> rounded to the nearest 5 -> 15
        assert catalogue.price_for("basic", "truck") == 15
        assert format_money(15, registry.get("XCW")) == "◆15"

    def test_an_existing_currency_can_be_patched(self):
        settings = PricingSettings(
            price_currency="TZS", charge_currency="TZS", default_service="basic",
            custom_currencies={"TZS": {"cash_rounding": 1000}},
            services={"basic": {"name": "Basic", "price": "8500"}})
        registry = CURRENCIES.copy()
        ServiceCatalogue.from_settings(settings, registry=registry)
        assert registry.get("TZS").cash_rounding == 1000
        assert registry.get("TZS").symbol == "TSh"       # other fields are preserved
        assert CURRENCIES.get("TZS").cash_rounding == 100  # the global is untouched


class TestRateProviders:
    def test_a_custom_provider_can_be_injected(self):
        class BoardRate:
            """Whatever the cashier wrote on the board this morning."""
            def rate(self, source: str, target: str) -> Decimal:
                return Decimal("2750")

        settings = PricingSettings(price_currency="USD", charge_currency="TZS")
        catalogue = ServiceCatalogue.from_settings(
            settings, registry=CURRENCIES.copy(), rate_provider=BoardRate())
        # $25.00 x 2750 = TSh 68,750, then rounded half-up to the nearest 100.
        assert catalogue.price_for("full") == 68_800

    def test_cross_rates_are_derived_from_a_single_base(self):
        provider = StaticRateProvider({"TZS": "2600", "KES": "130"}, base="USD")
        assert provider.rate("USD", "TZS") == Decimal("2600")
        assert provider.rate("TZS", "KES") == Decimal("130") / Decimal("2600")

    def test_an_inverse_rate_round_trips_exactly(self):
        provider = StaticRateProvider({"TZS": "2600"}, base="USD")
        product = provider.rate("USD", "TZS") * provider.rate("TZS", "USD")
        assert product == Decimal(1)

    def test_an_unknown_pair_names_what_is_known(self):
        provider = StaticRateProvider({"TZS": "2600"}, base="USD")
        with pytest.raises(RateUnavailable) as exc:
            provider.rate("USD", "XOF")
        assert "TZS" in str(exc.value)

    @pytest.mark.parametrize("bad", ["0", "-1", "-0.5"])
    def test_non_positive_rates_are_refused(self, bad):
        with pytest.raises(ValueError):
            StaticRateProvider({"TZS": bad})
