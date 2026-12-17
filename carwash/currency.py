"""Currency definitions.

Money is stored throughout this package as an integer number of **minor units**, and how
many minor units make a major unit depends on the currency. This is not a detail:

* USD, KES, ZAR use 2 decimal places  — $25.00 is 2500 minor units
* **TZS, UGX, JPY, RWF use 0**        — TSh 25,000 is 25000 minor units, not 2,500,000
* BHD, KWD, TND use 3                 — BD 25.000 is 25000 minor units

A system that assumes "cents" and multiplies everything by 100 overcharges a Tanzanian
customer by 100x. So the exponent lives with the currency, and every conversion between
a human amount and stored minor units goes through a :class:`Currency`.

Currencies are a registry rather than an enum so an operator can define one this build
has never heard of (a local token, a new redenomination) from configuration alone,
without a code change.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["Currency", "CurrencyRegistry", "CURRENCIES", "get_currency",
           "register_currency", "UnknownCurrency"]


class UnknownCurrency(KeyError):
    """Raised when a currency code is not registered."""

    def __init__(self, code: str, known: Iterable[str]) -> None:
        self.code = code
        super().__init__(
            f"unknown currency {code!r}; known codes: {sorted(known)}. "
            "Add it under pricing.custom_currencies in the settings file."
        )


@dataclass(frozen=True, slots=True)
class Currency:
    """How one currency is stored, rounded and displayed."""

    code: str
    name: str
    symbol: str
    #: Decimal places. 2 for USD, 0 for TZS, 3 for BHD. Drives all minor-unit maths.
    exponent: int = 2
    #: ``True`` puts the symbol before the amount ("$25.00"), ``False`` after ("25,00 kr").
    symbol_before: bool = True
    #: Inserted between symbol and digits. Conventionally a space for shilling-style codes.
    symbol_space: bool = False
    #: Thousands separator. Essential for TZS, where prices run to five or six digits.
    group_separator: str = ","
    decimal_separator: str = "."
    #: Round prices to the nearest N minor units. Tanzanian car washes quote in round
    #: hundreds of shillings; 0 or 1 disables rounding.
    cash_rounding: int = 1

    def __post_init__(self) -> None:
        if self.exponent < 0 or self.exponent > 4:
            raise ValueError(
                f"currency {self.code}: exponent must be 0-4, got {self.exponent}")
        if self.cash_rounding < 0:
            raise ValueError(
                f"currency {self.code}: cash_rounding cannot be negative")

    @property
    def minor_per_major(self) -> int:
        """Minor units in one major unit: 100 for USD, 1 for TZS, 1000 for BHD."""
        return 10 ** self.exponent

    @property
    def quantum(self) -> Decimal:
        """The smallest representable amount, as a ``Decimal``."""
        return Decimal(1).scaleb(-self.exponent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code, "name": self.name, "symbol": self.symbol,
            "exponent": self.exponent, "symbol_before": self.symbol_before,
            "symbol_space": self.symbol_space,
            "group_separator": self.group_separator,
            "decimal_separator": self.decimal_separator,
            "cash_rounding": self.cash_rounding,
        }

    @classmethod
    def from_dict(cls, code: str, data: Mapping[str, Any]) -> Currency:
        """Build from a configuration mapping, filling anything omitted with defaults.

        Unknown keys are ignored so a newer settings file does not break an older build.
        """
        known = {f for f in cls.__slots__ if f != "code"}
        fields = {k: v for k, v in data.items() if k in known}
        fields.setdefault("name", code)
        fields.setdefault("symbol", code + " ")
        return cls(code=code.upper(), **fields)

    def with_overrides(self, **changes: Any) -> Currency:
        """A copy with some fields changed — e.g. a different cash rounding."""
        return replace(self, **changes)


def _c(code: str, name: str, symbol: str, exponent: int = 2, **kwargs: Any) -> Currency:
    return Currency(code=code, name=name, symbol=symbol, exponent=exponent, **kwargs)


#: Built-in currencies. Exponents follow ISO 4217. East African currencies are
#: first-class here rather than an afterthought, with the cash rounding actually used
#: in practice: Tanzanian and Ugandan prices are quoted in round hundreds.
_BUILTIN: tuple[Currency, ...] = (
    _c("USD", "US Dollar", "$"),
    _c("EUR", "Euro", "€"),
    _c("GBP", "Pound Sterling", "£"),
    _c("TZS", "Tanzanian Shilling", "TSh", exponent=0,
       symbol_space=True, cash_rounding=100),
    _c("KES", "Kenyan Shilling", "KSh", symbol_space=True),
    _c("UGX", "Ugandan Shilling", "USh", exponent=0,
       symbol_space=True, cash_rounding=100),
    _c("RWF", "Rwandan Franc", "FRw", exponent=0, symbol_space=True, cash_rounding=100),
    _c("ZAR", "South African Rand", "R"),
    _c("NGN", "Nigerian Naira", "₦"),
    _c("GHS", "Ghanaian Cedi", "GH₵"),
    _c("ETB", "Ethiopian Birr", "Br", symbol_space=True),
    _c("INR", "Indian Rupee", "₹"),
    _c("AED", "UAE Dirham", "AED", symbol_space=True),
    _c("JPY", "Japanese Yen", "¥", exponent=0),
    _c("CNY", "Chinese Yuan", "¥"),
    _c("BRL", "Brazilian Real", "R$"),
    _c("CAD", "Canadian Dollar", "CA$"),
    _c("AUD", "Australian Dollar", "A$"),
    _c("BHD", "Bahraini Dinar", "BD", exponent=3, symbol_space=True),
)


class CurrencyRegistry:
    """A mutable set of known currencies.

    Kept as an object rather than a module-level dict so tests and embedders can use an
    isolated registry, and so configuration-defined currencies do not leak between runs.
    """

    def __init__(self, currencies: Iterable[Currency] = ()) -> None:
        self._by_code: dict[str, Currency] = {c.code: c for c in currencies}

    def __contains__(self, code: object) -> bool:
        return isinstance(code, str) and code.upper() in self._by_code

    def __iter__(self):
        return iter(self._by_code.values())

    def __len__(self) -> int:
        return len(self._by_code)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_code))

    def get(self, code: str) -> Currency:
        """Look up a currency, raising :class:`UnknownCurrency` if it is not registered."""
        try:
            return self._by_code[code.upper()]
        except (KeyError, AttributeError) as exc:
            raise UnknownCurrency(str(code), self._by_code) from exc

    def try_get(self, code: str, default: Currency | None = None) -> Currency | None:
        try:
            return self.get(code)
        except UnknownCurrency:
            return default

    def register(self, currency: Currency, *, overwrite: bool = True) -> Currency:
        """Add or replace a currency. Returns the registered instance."""
        if not overwrite and currency.code in self._by_code:
            return self._by_code[currency.code]
        self._by_code[currency.code] = currency
        return currency

    def register_many(self, definitions: Mapping[str, Mapping[str, Any]]) -> None:
        """Register currencies from configuration.

        A definition for an existing code **patches** it rather than replacing it
        wholesale, so an operator can change only ``cash_rounding`` for TZS without
        having to restate its symbol and exponent.
        """
        for code, data in definitions.items():
            existing = self.try_get(code)
            if existing is not None:
                known = {f for f in Currency.__slots__ if f != "code"}
                patch = {k: v for k, v in data.items() if k in known}
                self.register(existing.with_overrides(**patch))
            else:
                self.register(Currency.from_dict(code, data))

    def to_list(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in sorted(self._by_code.values(), key=lambda c: c.code)]

    def copy(self) -> CurrencyRegistry:
        return CurrencyRegistry(self._by_code.values())


#: The process-wide default registry.
CURRENCIES = CurrencyRegistry(_BUILTIN)


def get_currency(code: str | Currency) -> Currency:
    """Resolve a currency code against the default registry."""
    return code if isinstance(code, Currency) else CURRENCIES.get(code)


def register_currency(currency: Currency) -> Currency:
    return CURRENCIES.register(currency)
