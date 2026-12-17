"""Service catalogue and pricing.

This replaces the original charging rule, which was
``$10 + $2.50 per minute after the first five``, applied to every vehicle that appeared
on camera. That rule billed customers who were never served and underbilled fast premium
jobs (docs/DIAGNOSIS.md section 2).

The rule here is the one the brief asks for: **a vehicle owes money only if it received a
service, and what it owes is the price of that service.** Time on site is recorded for
reporting but is not a basis for charging.

Currency is a property of the catalogue, not of this module. Prices are written in
``price_currency`` and charged in ``charge_currency``; when those differ the conversion
comes from an injected :class:`~carwash.rates.RateProvider`, so swapping a hand-typed
board rate for a live feed touches no pricing code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Iterable, Mapping

from .config import PricingSettings
from .currency import CURRENCIES, Currency, CurrencyRegistry, UnknownCurrency
from .models import Job, PaymentStatus
from .money import Money, convert, format_money, round_to_cash, to_minor
from .rates import RateProvider, RateUnavailable, StaticRateProvider

log = logging.getLogger(__name__)

__all__ = ["Service", "ServiceCatalogue", "price_job", "apply_pricing", "PricingError"]


class PricingError(ValueError):
    """Raised when a service code is unknown or a price cannot be parsed."""


@dataclass(frozen=True, slots=True)
class Service:
    """One line on the price list.

    ``price`` is in minor units of the catalogue's **price currency**. The amount a
    customer is billed may differ, because vehicle-class multipliers and currency
    conversion are applied on top — see :meth:`ServiceCatalogue.price_for`.
    """

    code: str
    name: str
    price: Money
    description: str = ""
    #: Nominal duration, shown to the operator and used to flag unusual jobs.
    minutes: int = 0

    def to_dict(self, currency: str | Currency = "USD",
                charged: Money | None = None,
                charge_currency: str | Currency | None = None) -> dict[str, Any]:
        data = {
            "code": self.code,
            "name": self.name,
            "price": self.price,
            "price_display": format_money(self.price, currency),
            "description": self.description,
            "minutes": self.minutes,
        }
        if charged is not None and charge_currency is not None:
            data["charge_amount"] = charged
            data["charge_display"] = format_money(charged, charge_currency)
        return data


class ServiceCatalogue:
    """The price list, its currencies, and the rules that turn one into an amount due.

    Multipliers and conversions are applied with ``Decimal`` and rounded half-up, so a
    1.3x surcharge on $25.00 is exactly $32.50, and a TZS total lands on the currency's
    cash-rounding step rather than on an un-payable number of shillings.
    """

    def __init__(
        self,
        services: Iterable[Service],
        *,
        price_currency: str = "USD",
        charge_currency: str | None = None,
        default_service: str = "basic",
        vehicle_multipliers: Mapping[str, str] | None = None,
        rate_provider: RateProvider | None = None,
        registry: CurrencyRegistry | None = None,
    ) -> None:
        self._registry = registry or CURRENCIES
        self._services: dict[str, Service] = {s.code: s for s in services}
        if not self._services:
            raise PricingError("the service catalogue cannot be empty")

        try:
            self.price_currency: Currency = self._registry.get(price_currency)
            self.charge_currency: Currency = self._registry.get(
                charge_currency or price_currency)
        except UnknownCurrency as exc:
            raise PricingError(str(exc)) from exc

        if default_service not in self._services:
            raise PricingError(
                f"default service {default_service!r} is not in the catalogue "
                f"({sorted(self._services)})")
        self.default_service = default_service
        self._multipliers: dict[str, Decimal] = {
            key.lower(): Decimal(str(value))
            for key, value in (vehicle_multipliers or {}).items()
        }
        self.rate_provider: RateProvider = rate_provider or StaticRateProvider()

    # -- currency ----------------------------------------------------------------
    @property
    def converts(self) -> bool:
        """True when prices are written in one currency and charged in another."""
        return self.price_currency.code != self.charge_currency.code

    @property
    def currency(self) -> str:
        """The code amounts are stored and reported in."""
        return self.charge_currency.code

    @property
    def exchange_rate(self) -> Decimal:
        """Charge-currency units per 1 price-currency unit. ``1`` when not converting."""
        if not self.converts:
            return Decimal(1)
        return self.rate_provider.rate(self.price_currency.code,
                                       self.charge_currency.code)

    def set_charge_currency(self, code: str) -> None:
        """Switch the billing currency at runtime.

        Validates that a rate is available *before* committing, so an operator who picks
        a currency with no configured rate gets an error at the point of choosing rather
        than a failed sale later.
        """
        target = self._registry.get(code)
        if target.code != self.price_currency.code:
            self.rate_provider.rate(self.price_currency.code, target.code)
        self.charge_currency = target

    # -- lookups -----------------------------------------------------------------
    def __contains__(self, code: object) -> bool:
        return code in self._services

    def __len__(self) -> int:
        return len(self._services)

    def __iter__(self):
        return iter(self._services.values())

    @property
    def services(self) -> tuple[Service, ...]:
        return tuple(self._services.values())

    def get(self, code: str | None) -> Service | None:
        return self._services.get(code) if code else None

    def require(self, code: str) -> Service:
        service = self._services.get(code)
        if service is None:
            raise PricingError(
                f"unknown service {code!r}; available: {sorted(self._services)}")
        return service

    @property
    def default(self) -> Service:
        return self._services[self.default_service]

    def multiplier_for(self, vehicle_class: str) -> Decimal:
        """Surcharge for a vehicle class. Unknown classes are charged at 1.0x.

        Charging an unrecognised vehicle the base rate is the safe default; the
        alternative is an arbitrary surcharge the operator cannot explain.
        """
        return self._multipliers.get((vehicle_class or "").lower(), Decimal("1.00"))

    # -- the pricing rule ------------------------------------------------------------
    def price_for(self, code: str, vehicle_class: str = "car") -> Money:
        """What one service costs one vehicle class, in **charge-currency** minor units.

        Order matters: the multiplier is applied in the price currency, then the result
        is converted once. Converting first and multiplying second would round twice and
        can land a shilling off.
        """
        service = self.require(code)
        multiplier = self.multiplier_for(vehicle_class)

        amount = service.price
        if multiplier != Decimal("1.00"):
            amount = int((Decimal(amount) * multiplier)
                         .quantize(Decimal(1), rounding=ROUND_HALF_UP))

        if not self.converts:
            return round_to_cash(amount, self.price_currency)

        try:
            rate = self.exchange_rate
        except RateUnavailable as exc:
            raise PricingError(str(exc)) from exc
        return convert(amount, rate, source=self.price_currency,
                       target=self.charge_currency, cash_round=True)

    def quote(self, code: str, vehicle_class: str = "car") -> dict[str, Any]:
        """A priced line for the GUI, showing both currencies when they differ."""
        service = self.require(code)
        charged = self.price_for(code, vehicle_class)
        data = service.to_dict(self.price_currency, charged, self.charge_currency)
        data["vehicle_class"] = vehicle_class
        data["multiplier"] = str(self.multiplier_for(vehicle_class))
        data["converted"] = self.converts
        if self.converts:
            data["exchange_rate"] = str(self.exchange_rate)
        return data

    def to_list(self, vehicle_class: str = "car") -> list[dict[str, Any]]:
        return [self.quote(s.code, vehicle_class) for s in self._services.values()]

    def describe(self) -> dict[str, Any]:
        """Catalogue-level currency facts, for the GUI's settings panel."""
        info: dict[str, Any] = {
            "price_currency": self.price_currency.to_dict(),
            "charge_currency": self.charge_currency.to_dict(),
            "converts": self.converts,
            "default_service": self.default_service,
            "available_currencies": self._registry.to_list(),
        }
        if self.converts:
            try:
                info["exchange_rate"] = str(self.exchange_rate)
            except RateUnavailable as exc:
                info["exchange_rate"] = None
                info["exchange_rate_error"] = str(exc)
        return info

    # -- construction ----------------------------------------------------------------
    @classmethod
    def from_settings(cls, settings: PricingSettings,
                      *, registry: CurrencyRegistry | None = None,
                      rate_provider: RateProvider | None = None) -> ServiceCatalogue:
        """Build from configuration, parsing decimal-string prices exactly.

        Custom currency definitions are registered into the **shared** registry, not a
        private copy. This is deliberate: a job row stores an amount plus a bare
        currency code, and anything that later formats that row — the CSV export, the
        API, a receipt — resolves the code through the process-wide registry. A custom
        currency that existed only inside this catalogue would make its own stored
        amounts unformattable everywhere else.

        Pass an explicit ``registry`` (for example ``CURRENCIES.copy()``) to keep a
        definition isolated, which is what the tests do.
        """
        working_registry = registry or CURRENCIES
        if settings.custom_currencies:
            working_registry.register_many(settings.custom_currencies)

        try:
            price_currency = working_registry.get(settings.price_currency)
        except UnknownCurrency as exc:
            raise PricingError(str(exc)) from exc

        services = []
        for code, spec in settings.services.items():
            if "price" not in spec:
                raise PricingError(f"service {code!r} has no price")
            services.append(Service(
                code=code,
                name=str(spec.get("name", code.title())),
                price=to_minor(spec["price"], price_currency),
                description=str(spec.get("description", "")),
                minutes=int(spec.get("minutes", 0) or 0),
            ))

        provider = rate_provider or StaticRateProvider(
            settings.exchange_rates, base=settings.rate_base)

        return cls(
            services,
            price_currency=settings.price_currency,
            charge_currency=settings.charge_currency,
            default_service=settings.default_service,
            vehicle_multipliers=settings.vehicle_multipliers,
            rate_provider=provider,
            registry=working_registry,
        )


def price_job(job: Job, catalogue: ServiceCatalogue) -> tuple[Money, PaymentStatus]:
    """Decide what a job owes and whether that constitutes a debt.

    The whole rule, in one place:

    * **Not washed** → owes nothing, and there is nothing to collect
      (``NOT_APPLICABLE``, not ``UNPAID`` — an unserved customer is not a debtor).
    * **Washed** → owes the price of its service for its vehicle class, in the charge
      currency, and is ``UNPAID`` until someone records a payment.
    * An existing ``PAID`` or ``WAIVED`` decision is never silently reversed by a
      re-price; a human made that call.

    ``job.was_washed`` already resolves operator confirmation over detector guess, so
    this function does not need to know which of the two decided.
    """
    if not job.was_washed:
        return 0, (job.payment_status
                   if job.payment_status is PaymentStatus.WAIVED
                   else PaymentStatus.NOT_APPLICABLE)

    code = job.service_code or catalogue.default_service
    amount = catalogue.price_for(code, job.vehicle_class)

    if job.payment_status in (PaymentStatus.PAID, PaymentStatus.WAIVED):
        return amount, job.payment_status
    return amount, PaymentStatus.UNPAID


def apply_pricing(job: Job, catalogue: ServiceCatalogue) -> Job:
    """Price a job in place and return it, for convenient chaining."""
    if job.was_washed and not job.service_code:
        job.service_code = catalogue.default_service
    job.amount_due, job.payment_status = price_job(job, catalogue)
    job.currency = catalogue.currency
    return job
