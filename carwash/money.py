"""Exact, currency-aware money handling.

Money is represented everywhere in this package as an ``int`` number of **minor units**,
never as a float. The original system stored charges as SQLite ``REAL`` and summed them
in Python floats, so totals drifted and could not be reconciled against a till.

How many minor units make a major unit is a property of the currency, not a constant:
USD has 100, **TZS has 1**, BHD has 1000. Every function here therefore takes a currency
(a :class:`~carwash.currency.Currency` or its code). See carwash/currency.py.

A stored amount is meaningless without its currency code, so :class:`Job` carries both
and the database stores both.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import TYPE_CHECKING

from .currency import Currency, get_currency

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = ["Money", "to_minor", "from_minor", "format_money", "parse_money",
           "round_to_cash", "convert", "MoneyError",
           # Backwards-compatible two-decimal helpers.
           "to_cents", "from_cents"]

#: A count of minor units in some currency. A plain int so it is cheap and JSON-safe.
Money = int


class MoneyError(ValueError):
    """Raised when a value cannot be interpreted as an amount of money."""


def _as_decimal(value: str | int | float | Decimal) -> Decimal:
    """Parse to Decimal, routing floats through ``str`` so 19.99 stays 19.99."""
    if isinstance(value, bool):  # bool is an int subclass; almost never intended
        raise MoneyError(f"cannot interpret {value!r} as money")
    try:
        if isinstance(value, float):
            dec = Decimal(str(value))
        elif isinstance(value, Decimal):
            dec = value
        else:
            text = str(value).strip().replace(",", "").replace("_", "")
            if not text:
                raise MoneyError("cannot interpret an empty string as money")
            dec = Decimal(text)
    except (InvalidOperation, ArithmeticError) as exc:
        raise MoneyError(f"cannot interpret {value!r} as money") from exc
    if not dec.is_finite():
        raise MoneyError(f"cannot interpret {value!r} as money")
    return dec


def to_minor(value: str | int | float | Decimal,
             currency: str | Currency = "USD") -> Money:
    """Convert a human amount to integer minor units of ``currency``.

    Rounds half-up, which is what a price list means by "to the nearest unit".

    >>> to_minor("25.00", "USD")
    2500
    >>> to_minor("25000", "TZS")
    25000
    >>> to_minor("25.000", "BHD")
    25000
    """
    cur = get_currency(currency)
    dec = _as_decimal(value)
    scaled = (dec * cur.minor_per_major).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return int(scaled)


def from_minor(minor: Money, currency: str | Currency = "USD") -> Decimal:
    """Convert integer minor units back to an exact ``Decimal`` major amount.

    >>> from_minor(2500, "USD")
    Decimal('25.00')
    >>> from_minor(25000, "TZS")
    Decimal('25000')
    """
    cur = get_currency(currency)
    exact = Decimal(int(minor)) / cur.minor_per_major
    return exact.quantize(cur.quantum, rounding=ROUND_HALF_UP)


def round_to_cash(minor: Money, currency: str | Currency = "USD") -> Money:
    """Round to the currency's cash-rounding step, half-up.

    Tanzanian prices are quoted in round hundreds of shillings; a converted price of
    TSh 24,973 should be charged as TSh 25,000 rather than counted out to the shilling.

    >>> round_to_cash(24973, "TZS")
    25000
    >>> round_to_cash(2537, "USD")
    2537
    """
    step = get_currency(currency).cash_rounding
    if step <= 1:
        return int(minor)
    quotient = (Decimal(int(minor)) / step).quantize(Decimal(1),
                                                    rounding=ROUND_HALF_UP)
    return int(quotient) * step


def format_money(minor: Money, currency: str | Currency = "USD",
                 *, with_symbol: bool = True, group: bool = True) -> str:
    """Render minor units for display. Display only — never parse this back.

    >>> format_money(2500, "USD")
    '$25.00'
    >>> format_money(25000, "TZS")
    'TSh 25,000'
    >>> format_money(-500, "USD")
    '-$5.00'
    """
    cur = get_currency(currency)
    minor = int(minor)
    sign = "-" if minor < 0 else ""
    major = from_minor(abs(minor), cur)

    digits = f"{major:f}"
    if "." in digits:
        whole, _, fraction = digits.partition(".")
    else:
        whole, fraction = digits, ""

    if group and cur.group_separator:
        whole = f"{int(whole):,}".replace(",", cur.group_separator)

    text = whole + (cur.decimal_separator + fraction if fraction else "")

    if not with_symbol:
        return sign + text
    gap = " " if cur.symbol_space else ""
    if cur.symbol_before:
        return f"{sign}{cur.symbol}{gap}{text}"
    return f"{sign}{text}{gap}{cur.symbol}"


def parse_money(text: str, currency: str | Currency = "USD") -> Money:
    """Parse operator input such as ``"TSh 25,000"`` or ``"25000"`` into minor units.

    Tolerant of the symbol, grouping and surrounding whitespace, because this is what a
    person types into a form. Rejects anything it cannot read, rather than guessing.
    """
    cur = get_currency(currency)
    cleaned = str(text).strip()
    for token in (cur.symbol, cur.code):
        cleaned = cleaned.replace(token, "")
    cleaned = cleaned.strip().replace(" ", "")
    if cur.group_separator and cur.group_separator != ".":
        cleaned = cleaned.replace(cur.group_separator, "")
    if cur.decimal_separator != ".":
        cleaned = cleaned.replace(cur.decimal_separator, ".")
    if not cleaned or cleaned in ("-", "+"):
        raise MoneyError(f"cannot interpret {text!r} as an amount in {cur.code}")
    return to_minor(cleaned, cur)


def convert(minor: Money, rate: Decimal | str | float, *,
            source: str | Currency, target: str | Currency,
            cash_round: bool = True) -> Money:
    """Convert an amount between currencies at ``rate`` target units per source unit.

    The exponent change is handled explicitly: converting $25.00 (2500 minor) to TZS at
    2,600 shillings per dollar must give 65,000 minor units (TSh 65,000), not 6,500,000.

    >>> convert(2500, "2600", source="USD", target="TZS")
    65000
    """
    source_currency = get_currency(source)
    target_currency = get_currency(target)
    rate_dec = _as_decimal(rate)
    if rate_dec <= 0:
        raise MoneyError(f"exchange rate must be positive, got {rate}")

    major = Decimal(int(minor)) / source_currency.minor_per_major
    converted_major = major * rate_dec
    result = int((converted_major * target_currency.minor_per_major)
                 .quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return round_to_cash(result, target_currency) if cash_round else result


# -- compatibility ---------------------------------------------------------------
def to_cents(value: str | int | float | Decimal,
             currency: str | Currency = "USD") -> Money:
    """Deprecated alias for :func:`to_minor`. "Cents" is not universal; TZS has none."""
    return to_minor(value, currency)


def from_cents(minor: Money, currency: str | Currency = "USD") -> Decimal:
    """Deprecated alias for :func:`from_minor`."""
    return from_minor(minor, currency)
