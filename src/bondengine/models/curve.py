"""Zero-rate discount curve (D-005, D-028).

A curve is a set of (date, zero rate) pillars measured from a valuation date. Time is the
curve's own day-count fraction from the valuation date. Rates compound continuously by
default or periodically (1, 2, 4, 12 per year). Two interpolators are provided:

* ``LINEAR_ZERO``     - linear in the quoted zero rate, then discount at that rate;
* ``LOG_LINEAR_DF``   - linear in ln(discount factor), i.e. piecewise-constant forward rates.

Outside the pillar range a ``CurveError`` is raised unless ``extrapolation=FLAT``, which holds
the nearest quoted zero rate constant. Discount factors are *not* forced to be monotone: an
inverted curve can imply negative forward rates under either interpolator, which is a property
of the quotes, not an engine fault (D-028).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import StrEnum

from bondengine.conventions.daycount import DayCountConvention, year_fraction
from bondengine.exceptions import CurveError, ValidationError
from bondengine.numerics import decimal_context

_ALLOWED_FREQUENCIES = (1, 2, 4, 12)


class CurveInterpolation(StrEnum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"


class Extrapolation(StrEnum):
    ERROR = "ERROR"
    FLAT = "FLAT"


@dataclass(frozen=True, slots=True)
class CurvePillar:
    """One quoted zero rate at a date."""

    pillar_date: date
    zero_rate: Decimal

    def __post_init__(self) -> None:
        if isinstance(self.zero_rate, bool) or not isinstance(self.zero_rate, Decimal):
            raise ValidationError("zero_rate must be a Decimal (floats are rejected)")
        if not self.zero_rate.is_finite():
            raise ValidationError("zero_rate must be finite")


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Immutable zero curve; `discount_factor(d)` is the only pricing entry point."""

    valuation_date: date
    pillars: tuple[CurvePillar, ...]
    compounding_frequency: int | None = None  # None = continuous
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO
    extrapolation: Extrapolation = Extrapolation.ERROR
    _times: tuple[Decimal, ...] = field(init=False, repr=False, compare=False, default=())

    def __post_init__(self) -> None:
        if not self.pillars:
            raise CurveError("a curve needs at least one pillar")
        if self.compounding_frequency is not None and (
            isinstance(self.compounding_frequency, bool)
            or self.compounding_frequency not in _ALLOWED_FREQUENCIES
        ):
            raise CurveError(
                f"compounding_frequency must be None or one of {_ALLOWED_FREQUENCIES}, "
                f"got {self.compounding_frequency!r}"
            )
        if self.day_count == DayCountConvention.ACT_ACT_ICMA:
            raise CurveError("ACT/ACT ICMA needs a coupon frequency and cannot define curve time")
        dates = [p.pillar_date for p in self.pillars]
        if any(b <= a for a, b in zip(dates, dates[1:], strict=False)):
            raise CurveError("pillar dates must be strictly increasing (no duplicates)")
        if dates[0] <= self.valuation_date:
            raise CurveError("every pillar must be after the valuation date")
        with decimal_context():
            f = Decimal(self.compounding_frequency) if self.compounding_frequency else None
            for p in self.pillars:
                if f is not None and Decimal(1) + p.zero_rate / f <= 0:
                    raise CurveError(f"zero rate {p.zero_rate} is invalid: 1 + z/f must be > 0")
            times = tuple(year_fraction(self.valuation_date, d, self.day_count) for d in dates)
        object.__setattr__(self, "_times", times)

    def time(self, on: date) -> Decimal:
        """Curve time in years from the valuation date."""
        return year_fraction(self.valuation_date, on, self.day_count)

    def _df(self, zero: Decimal, t: Decimal) -> Decimal:
        f = self.compounding_frequency
        if f is None:
            return (-zero * t).exp()
        return (Decimal(1) + zero / Decimal(f)) ** (-(Decimal(f) * t))

    def discount_factor(self, on: date) -> Decimal:
        """Discount factor from `on` back to the valuation date."""
        with decimal_context():
            if on == self.valuation_date:
                return Decimal(1)
            if on < self.valuation_date:
                raise CurveError(f"{on} is before the valuation date {self.valuation_date}")
            t = self.time(on)
            times = self._times
            if t < times[0] or t > times[-1]:
                if self.extrapolation == Extrapolation.ERROR:
                    raise CurveError(
                        f"tenor {t:.6f}y at {on} is outside the curve range "
                        f"[{times[0]:.6f}y, {times[-1]:.6f}y]; use extrapolation=FLAT to extend"
                    )
                edge = self.pillars[0] if t < times[0] else self.pillars[-1]
                return self._df(edge.zero_rate, t)
            for i, ti in enumerate(times):
                if t == ti:
                    return self._df(self.pillars[i].zero_rate, t)
                if t < times[i + 1]:
                    lo, hi = self.pillars[i], self.pillars[i + 1]
                    w = (t - ti) / (times[i + 1] - ti)
                    if self.interpolation == CurveInterpolation.LINEAR_ZERO:
                        return self._df(lo.zero_rate + w * (hi.zero_rate - lo.zero_rate), t)
                    ln_lo = self._df(lo.zero_rate, ti).ln()
                    ln_hi = self._df(hi.zero_rate, times[i + 1]).ln()
                    return (ln_lo + w * (ln_hi - ln_lo)).exp()
            raise CurveError("internal error: tenor not located on the curve")  # pragma: no cover
