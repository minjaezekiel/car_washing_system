"""Money arithmetic, which must be exact, and currency-aware.

The original stored charges as SQLite REAL and summed them as Python floats. These tests
pin down both the exactness and the per-currency minor-unit handling that TZS needs.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from carwash.currency import CURRENCIES, Currency, UnknownCurrency
from carwash.money import (MoneyError, convert, format_money, from_minor, parse_money,
                           round_to_cash, to_minor)


class TestMinorUnits:
    @pytest.mark.parametrize("value,currency,expected", [
        ("25.00", "USD", 2500),
        ("25", "USD", 2500),
        ("0.01", "USD", 1),
        ("0", "USD", 0),
        ("1250.50", "USD", 125050),
        # TZS has no minor unit: 25,000 shillings is 25,000 minor units, not 2,500,000.
        ("25000", "TZS", 25000),
        ("8000", "TZS", 8000),
        # Three-decimal currency.
        ("25.000", "BHD", 25000),
        ("0.001", "BHD", 1),
        ("1500", "JPY", 1500),
    ])
    def test_to_minor(self, value, currency, expected):
        assert to_minor(value, currency) == expected

    def test_tzs_is_not_multiplied_by_a_hundred(self):
        """The bug this currency layer exists to prevent."""
        assert to_minor("25000", "TZS") == 25_000
        assert to_minor("25000", "TZS") != 2_500_000

    @pytest.mark.parametrize("value,expected", [
        (19.99, 1999),      # the classic float-repr trap
        (0.1, 10),
        (0.07, 7),
        (1.005, 101),       # Decimal("1.005") rounds half-up
    ])
    def test_floats_are_routed_through_decimal(self, value, expected):
        assert to_minor(value, "USD") == expected

    def test_round_trip(self):
        for text in ("0.00", "0.01", "19.99", "1250.50", "99999.99"):
            assert str(from_minor(to_minor(text, "USD"), "USD")) == text

    def test_grouping_separators_are_tolerated(self):
        assert to_minor("1,250.50", "USD") == 125050
        assert to_minor("25_000", "TZS") == 25000

    @pytest.mark.parametrize("bad", ["", "   ", "abc", "1.2.3", None, True, float("nan"),
                                     float("inf")])
    def test_rejects_nonsense(self, bad):
        with pytest.raises(MoneyError):
            to_minor(bad, "USD")

    def test_unknown_currency_is_named_in_the_error(self):
        with pytest.raises(UnknownCurrency) as exc:
            to_minor("1", "XXZ")
        assert "XXZ" in str(exc.value)


class TestExactness:
    def test_a_thousand_additions_do_not_drift(self):
        assert sum(to_minor("19.99", "USD") for _ in range(1000)) == 1_999_000
        assert from_minor(1_999_000, "USD") == Decimal("19990.00")

    def test_tzs_totals_stay_exact(self):
        total = sum(to_minor("8500", "TZS") for _ in range(1000))
        assert total == 8_500_000
        assert format_money(total, "TZS") == "TSh 8,500,000"

    def test_float_accumulation_drifts_where_integers_do_not(self):
        """Shows what the original REAL-column design was up against.

        Accumulation, not ``sum()``: CPython 3.12+ gives ``sum()`` compensated
        (Neumaier) summation, so it hides the problem for a built-in Python total. The
        original added charges one row at a time into a SQLite ``REAL`` column and
        totalled them with SQL ``SUM()``, neither of which compensates. That is the
        behaviour reproduced here.
        """
        total = 0.0
        for _ in range(1000):
            total += 19.99
        assert total != 19990.0
        assert abs(total - 19990.0) > 1e-10     # a real, if small, discrepancy

        # The same thousand charges in minor units reconcile exactly, every time.
        exact = 0
        for _ in range(1000):
            exact += to_minor("19.99", "USD")
        assert exact == 1_999_000
        assert from_minor(exact, "USD") == Decimal("19990.00")


class TestFormatting:
    @pytest.mark.parametrize("minor,currency,expected", [
        (2500, "USD", "$25.00"),
        (0, "USD", "$0.00"),
        (-500, "USD", "-$5.00"),
        (125050, "USD", "$1,250.50"),
        (25000, "TZS", "TSh 25,000"),
        (1_200_000, "TZS", "TSh 1,200,000"),
        (1500, "JPY", "¥1,500"),
        (25000, "BHD", "BD 25.000"),
        (323750, "KES", "KSh 3,237.50"),
    ])
    def test_format(self, minor, currency, expected):
        assert format_money(minor, currency) == expected

    def test_without_symbol_is_machine_readable(self):
        assert format_money(125050, "USD", with_symbol=False, group=False) == "1250.50"
        assert format_money(25000, "TZS", with_symbol=False, group=False) == "25000"

    def test_symbol_after_the_amount(self):
        currency = Currency("SEK", "Swedish Krona", "kr", symbol_before=False,
                            symbol_space=True, decimal_separator=",",
                            group_separator=" ")
        assert format_money(125050, currency) == "1 250,50 kr"


class TestParsing:
    @pytest.mark.parametrize("text,currency,expected", [
        ("TSh 25,000", "TZS", 25000),
        ("25000", "TZS", 25000),
        ("  $1,250.50 ", "USD", 125050),
        ("USD 10", "USD", 1000),
        ("10.00", "USD", 1000),
    ])
    def test_parse(self, text, currency, expected):
        assert parse_money(text, currency) == expected

    @pytest.mark.parametrize("text", ["", "  ", "$", "abc", "-"])
    def test_rejects_unparseable(self, text):
        with pytest.raises(MoneyError):
            parse_money(text, "USD")


class TestCashRounding:
    def test_tzs_rounds_to_the_nearest_hundred(self):
        assert round_to_cash(24973, "TZS") == 25000
        assert round_to_cash(24949, "TZS") == 24900
        assert round_to_cash(24950, "TZS") == 25000   # half-up

    def test_usd_is_not_rounded(self):
        assert round_to_cash(2537, "USD") == 2537

    def test_custom_step(self):
        registry = CURRENCIES.copy()
        registry.register_many({"TZS": {"cash_rounding": 500}})
        assert round_to_cash(24973, registry.get("TZS")) == 25000
        assert round_to_cash(24700, registry.get("TZS")) == 24500


class TestConversion:
    def test_exponent_change_is_handled(self):
        """$25.00 at 2600 TZS/USD is TSh 65,000 - not 6,500,000."""
        assert convert(2500, "2600", source="USD", target="TZS") == 65_000

    def test_conversion_applies_cash_rounding(self):
        assert convert(1000, "2637", source="USD", target="TZS") == 26_400
        assert convert(1000, "2637", source="USD", target="TZS",
                       cash_round=False) == 26_370

    def test_same_currency_is_identity(self):
        assert convert(2500, 1, source="USD", target="USD") == 2500

    def test_zero_and_negative_rates_are_rejected(self):
        for rate in ("0", "-1"):
            with pytest.raises(MoneyError):
                convert(2500, rate, source="USD", target="TZS")

    def test_round_trip_through_a_zero_decimal_currency_is_close(self):
        """Converting to TZS and back cannot be exact, but must stay within rounding."""
        there = convert(2500, "2600", source="USD", target="TZS")
        back = convert(there, Decimal(1) / Decimal(2600), source="TZS", target="USD")
        assert abs(back - 2500) <= 1
