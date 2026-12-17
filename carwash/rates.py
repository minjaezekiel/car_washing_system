"""Exchange rates.

Deliberately a seam rather than an implementation. A car wash that prices in TZS does
not need exchange rates at all — it writes TZS prices and charges TZS. Rates matter in
two narrower cases: a price list maintained in one currency but charged in another, and
a site that quotes a foreign-currency price to tourists.

So the rate source is a :class:`RateProvider` protocol with a simple static
implementation that reads from configuration. Anything else — a daily central-bank
feed, a POS terminal's rate, a manual board rate the cashier types each morning — is a
different provider, and pricing never learns which it got.

Rates are ``Decimal``, never float: ``1/2600`` as a float is not exactly invertible, and
an inverse rate that does not round-trip produces prices that differ by a shilling
depending on which direction they were computed.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Mapping, Protocol, runtime_checkable

from .models import utcnow

log = logging.getLogger(__name__)

__all__ = ["RateProvider", "StaticRateProvider", "CachedRateProvider",
           "RateUnavailable", "ONE"]

ONE = Decimal(1)


class RateUnavailable(LookupError):
    """Raised when no rate is known for a currency pair."""

    def __init__(self, source: str, target: str, known: Mapping[str, Decimal] | None = None):
        self.source = source
        self.target = target
        detail = f"; rates are known for: {sorted(known)}" if known else ""
        super().__init__(
            f"no exchange rate from {source} to {target}{detail}. "
            "Add one under pricing.exchange_rates in the settings file."
        )


@runtime_checkable
class RateProvider(Protocol):
    """Supplies the number of target units per one source unit."""

    def rate(self, source: str, target: str) -> Decimal:
        """Return target units per 1 source unit, or raise :class:`RateUnavailable`."""
        ...


class StaticRateProvider:
    """Rates held in memory, normally loaded from the settings file.

    Rates are expressed against a single ``base`` currency, which keeps configuration
    to one number per currency instead of a full matrix. Cross rates are derived:
    TZS per KES is (TZS per USD) / (KES per USD).

    The base currency's own rate is implicitly 1 and need not be configured.
    """

    def __init__(self, rates: Mapping[str, Decimal | str | float] | None = None,
                 *, base: str = "USD") -> None:
        self.base = base.upper()
        self._rates: dict[str, Decimal] = {self.base: ONE}
        for code, value in (rates or {}).items():
            self.set(code, value)

    def set(self, code: str, value: Decimal | str | float) -> None:
        """Set the rate for ``code`` as units per 1 base unit."""
        rate = Decimal(str(value))
        if rate <= 0:
            raise ValueError(
                f"exchange rate for {code} must be positive, got {value}")
        self._rates[code.upper()] = rate

    def get(self, code: str) -> Decimal | None:
        return self._rates.get(code.upper())

    @property
    def rates(self) -> dict[str, Decimal]:
        return dict(self._rates)

    def rate(self, source: str, target: str) -> Decimal:
        source, target = source.upper(), target.upper()
        if source == target:
            return ONE
        per_base_source = self._rates.get(source)
        per_base_target = self._rates.get(target)
        if per_base_source is None:
            raise RateUnavailable(source, target, self._rates)
        if per_base_target is None:
            raise RateUnavailable(source, target, self._rates)
        # Both are "units per 1 base", so the cross rate is their quotient. Division of
        # Decimals keeps 28 significant digits by default, which is far more than any
        # price needs and avoids the float round-trip problem described above.
        return per_base_target / per_base_source

    def to_dict(self) -> dict[str, str]:
        return {code: str(rate) for code, rate in sorted(self._rates.items())}


class CachedRateProvider:
    """Wraps another provider and caches its answers for a while.

    Useful for a live feed: it keeps a shift's worth of pricing consistent, bounds how
    often an external service is called, and — importantly for a till — keeps serving
    the last known rate if the feed goes down, rather than failing a sale.
    """

    def __init__(self, upstream: RateProvider, *, ttl: timedelta = timedelta(hours=1),
                 serve_stale_on_error: bool = True) -> None:
        self.upstream = upstream
        self.ttl = ttl
        self.serve_stale_on_error = serve_stale_on_error
        self._cache: dict[tuple[str, str], tuple[Decimal, datetime]] = {}
        self._lock = threading.Lock()

    def rate(self, source: str, target: str) -> Decimal:
        key = (source.upper(), target.upper())
        if key[0] == key[1]:
            return ONE
        now = utcnow()
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None and now - cached[1] < self.ttl:
            return cached[0]
        try:
            fresh = self.upstream.rate(*key)
        except Exception:
            if cached is not None and self.serve_stale_on_error:
                log.warning("Rate source failed for %s->%s; serving the cached rate "
                            "from %s", key[0], key[1], cached[1].isoformat())
                return cached[0]
            raise
        with self._lock:
            self._cache[key] = (fresh, now)
        return fresh

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()
