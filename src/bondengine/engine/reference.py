"""Exact Decimal reference pricing engine (SPEC Sections 3, 4, D-001..D-013).

All calculations run inside `decimal_context()` (50 digits, ROUND_HALF_EVEN)
with no intermediate rounding. Result objects carry full-precision Decimals
and expose `.rounded()` for output-boundary formatting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from bondengine.conventions.calendar import HolidayCalendar, add_months
from bondengine.conventions.daycount import (
    DayCountConvention,
    days_between,
    icma_year_fraction,
    year_fraction,
)
from bondengine.conventions.schedule import generate_schedule, zero_coupon_year_fraction
from bondengine.exceptions import ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType
from bondengine.numerics import DEFAULT_PRICE_DP, decimal_context, round_decimal


@dataclass(frozen=True, slots=True)
class RoundedPriceResult:
    """Output-boundary rounded view of a bond price result (D-009, D-013)."""

    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    price_dp: int


@dataclass(frozen=True, slots=True)
class PriceResult:
    """Full-precision unrounded Decimal bond price result."""

    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    fractional_period: Decimal
    settlement_date: date
    face_value: Decimal

    def rounded(self, price_dp: int = DEFAULT_PRICE_DP) -> RoundedPriceResult:
        """Return output-boundary rounded price fields using ROUND_HALF_EVEN."""
        return RoundedPriceResult(
            dirty_price=round_decimal(self.dirty_price, price_dp),
            clean_price=round_decimal(self.clean_price, price_dp),
            accrued_interest=round_decimal(self.accrued_interest, price_dp),
            price_dp=price_dp,
        )


@dataclass(frozen=True, slots=True)
class PreparedBondPricing:
    """Precomputed schedule-derived cash flows and settlement fractions for yield/price."""

    frequency: int
    accrued_interest: Decimal
    fractional_period: Decimal
    cash_flows: tuple[Decimal, ...]
    is_zero_coupon: bool
    zero_coupon_face: Decimal
    zero_coupon_years: Decimal


def validate_settlement_date(term_sheet: BondTermSheet, settlement_date: date) -> date:
    """Validate settlement_date satisfies issue_date <= settlement_date < maturity_date (D-013)."""
    if isinstance(settlement_date, datetime) or not isinstance(settlement_date, date):
        raise ValidationError(
            f"settlement_date must be a datetime.date, got {settlement_date!r}"
        )
    if settlement_date < term_sheet.issue_date or settlement_date >= term_sheet.maturity_date:
        raise ValidationError(
            f"settlement_date ({settlement_date.isoformat()}) must satisfy "
            f"issue_date ({term_sheet.issue_date.isoformat()}) <= settlement_date "
            f"< maturity_date ({term_sheet.maturity_date.isoformat()})"
        )
    return settlement_date


def validate_yield_rate(yield_rate: object, frequency: int) -> Decimal:
    """Validate yield_rate is a finite Decimal satisfying 1 + yield_rate / frequency > 0."""
    if isinstance(yield_rate, bool) or not isinstance(yield_rate, Decimal):
        raise ValidationError(
            f"yield_rate must be a Decimal (floats are forbidden), got {yield_rate!r}"
        )
    if not yield_rate.is_finite():
        raise ValidationError(f"yield_rate must be finite, got {yield_rate!r}")
    if Decimal(1) + yield_rate / Decimal(frequency) <= Decimal(0):
        raise ValidationError(
            f"yield_rate ({yield_rate}) violates compounding domain 1 + y/f > 0 for f={frequency}"
        )
    return yield_rate


def _extend_quasi_dates(
    quasi_dates: tuple[date, ...],
    start: date,
    end: date,
    frequency: int,
    eom: bool,
) -> tuple[date, ...]:
    """Extend quasi-coupon boundaries if adjusted accrual dates lie outside [q_0, q_M]."""
    months_step = 12 // frequency
    ext = quasi_dates
    while start < ext[0]:
        ext = (add_months(ext[0], -months_step, eom=eom),) + ext
    while end > ext[-1]:
        ext = ext + (add_months(ext[-1], months_step, eom=eom),)
    return ext


def _zero_coupon_years(
    term_sheet: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Year fraction T from settlement to maturity under the bond day count (D-005, D-016).

    With `adjusted_accrual=True` the end of the accrual is the business-day-adjusted
    maturity (consistent with D-001 and the coupon-bond path); otherwise the contractual
    maturity date is used.
    """
    end = term_sheet.maturity_date
    if term_sheet.adjusted_accrual:
        cal = calendar if calendar is not None else HolidayCalendar()
        end = cal.adjust_date(term_sheet.maturity_date, term_sheet.business_day_convention)
        if end <= settlement_date:
            raise ValidationError(
                f"Adjusted maturity ({end.isoformat()}) must be after settlement_date "
                f"({settlement_date.isoformat()})"
            )
    return zero_coupon_year_fraction(term_sheet, settlement_date, end)


def prepare_bond_pricing(
    term_sheet: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> PreparedBondPricing:
    """Prepare cash-flow amounts, accrued interest, and fractional period `w` at settlement."""
    validate_settlement_date(term_sheet, settlement_date)
    with decimal_context():
        freq = term_sheet.effective_compounding_frequency
        if term_sheet.coupon_type == CouponType.ZERO:
            t_years = _zero_coupon_years(term_sheet, settlement_date, calendar)
            return PreparedBondPricing(
                frequency=freq,
                accrued_interest=Decimal(0),
                fractional_period=Decimal(freq) * t_years,
                cash_flows=(term_sheet.face_value,),
                is_zero_coupon=True,
                zero_coupon_face=term_sheet.face_value,
                zero_coupon_years=t_years,
            )

        schedule = generate_schedule(term_sheet, calendar)
        remaining = tuple(p for p in schedule.periods if p.accrual_end > settlement_date)
        if not remaining:
            raise ValidationError("No remaining cash-flow periods after settlement_date")

        current = remaining[0]
        if settlement_date < current.accrual_start:
            # Can only happen if adjusted_accrual shifted the first start past issue_date;
            # accrued interest before period start is zero.
            ai = Decimal(0)
        elif settlement_date == current.accrual_start:
            ai = Decimal(0)
        elif term_sheet.day_count == DayCountConvention.ACT_ACT_ICMA:
            ext_quasi = _extend_quasi_dates(
                schedule.quasi_coupon_dates,
                current.accrual_start,
                settlement_date,
                freq,
                term_sheet.eom,
            )
            tau_acc = icma_year_fraction(
                current.accrual_start, settlement_date, freq, ext_quasi
            )
            ai = term_sheet.face_value * term_sheet.coupon_rate * tau_acc
        else:
            tau_acc = year_fraction(
                current.accrual_start, settlement_date, term_sheet.day_count
            )
            ai = term_sheet.face_value * term_sheet.coupon_rate * tau_acc

        if term_sheet.day_count == DayCountConvention.ACT_ACT_ICMA:
            ext_quasi = _extend_quasi_dates(
                schedule.quasi_coupon_dates,
                settlement_date,
                current.accrual_end,
                freq,
                term_sheet.eom,
            )
            w = icma_year_fraction(settlement_date, current.accrual_end, freq, ext_quasi) * Decimal(
                freq
            )
        else:
            denom = days_between(current.accrual_start, current.accrual_end, term_sheet.day_count)
            if denom <= 0:
                raise ValidationError(
                    "Accrual period has zero day-count denominator under "
                    f"{term_sheet.day_count.value}"
                )
            if settlement_date <= current.accrual_start:
                w = Decimal(1)
            else:
                num = days_between(settlement_date, current.accrual_end, term_sheet.day_count)
                w = Decimal(num) / Decimal(denom)

        return PreparedBondPricing(
            frequency=freq,
            accrued_interest=ai,
            fractional_period=w,
            cash_flows=tuple(p.total_cash_flow for p in remaining),
            is_zero_coupon=False,
            zero_coupon_face=term_sheet.face_value,
            zero_coupon_years=Decimal(0),
        )


def price_prepared_and_derivative(
    prepared: PreparedBondPricing,
    yield_rate: Decimal,
) -> tuple[Decimal, Decimal]:
    """Evaluate (dirty_price, dP_dirty/dy) on precomputed cash flows inside 50-digit Decimal."""
    with decimal_context():
        freq_dec = Decimal(prepared.frequency)
        g = Decimal(1) + yield_rate / freq_dec
        if prepared.is_zero_coupon:
            exp_t = prepared.fractional_period
            dirty = prepared.zero_coupon_face / (g**exp_t)
            deriv = -exp_t * dirty / (g * freq_dec)
            return dirty, deriv

        dirty = Decimal(0)
        deriv = Decimal(0)
        w = prepared.fractional_period
        for k, cf in enumerate(prepared.cash_flows):
            exp_k = w + Decimal(k)
            pv_k = cf / (g**exp_k)
            dirty += pv_k
            deriv -= exp_k * pv_k / (g * freq_dec)
        return dirty, deriv


def accrued_interest(
    term_sheet: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
) -> Decimal:
    """Compute exact Decimal accrued interest on settlement_date (D-001, D-004, I6)."""
    return prepare_bond_pricing(term_sheet, settlement_date, calendar).accrued_interest


def price_from_yield(
    term_sheet: BondTermSheet,
    settlement_date: date,
    yield_rate: Decimal,
    calendar: HolidayCalendar | None = None,
) -> PriceResult:
    """Price a bond from nominal yield compounded at coupon frequency (SPEC Section 3).

    Formulas:
    - Fixed-rate: P_dirty = sum_{k=1..n} CF_k / (1 + y/f)^(w + k - 1), P_clean = P_dirty - AI
    - Zero-coupon: P_dirty = F / (1 + y/f)^(f * T), AI = 0
    """
    with decimal_context():
        prepared = prepare_bond_pricing(term_sheet, settlement_date, calendar)
        y = validate_yield_rate(yield_rate, prepared.frequency)
        dirty, _ = price_prepared_and_derivative(prepared, y)
        clean = dirty - prepared.accrued_interest
        return PriceResult(
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=prepared.accrued_interest,
            fractional_period=prepared.fractional_period,
            settlement_date=settlement_date,
            face_value=term_sheet.face_value,
        )
