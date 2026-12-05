"""Deterministic, cached cash-flow schedule generation (SPEC Section 2, 6, D-001..D-011)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import lru_cache
from typing import Literal

from bondengine.conventions.calendar import HolidayCalendar, add_months
from bondengine.conventions.daycount import (
    DayCountConvention,
    icma_year_fraction,
    year_fraction,
)
from bondengine.exceptions import ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType, StubType
from bondengine.numerics import decimal_context

StubKind = Literal["none", "short", "long"]


@dataclass(frozen=True, slots=True)
class CashFlowPeriod:
    """Single cash-flow period in a generated bond schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    accrual_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cash_flow: Decimal
    is_stub: bool


@dataclass(frozen=True, slots=True)
class BondSchedule:
    """Immutable cash-flow schedule and derived stub metadata."""

    term_sheet: BondTermSheet
    periods: tuple[CashFlowPeriod, ...]
    stub_type: StubType
    first_stub_kind: StubKind
    last_stub_kind: StubKind
    quasi_coupon_dates: tuple[date, ...]


def _step_date(anchor: date, steps: int, months_per_period: int, eom: bool) -> date:
    """Step an anchor date by `steps * months_per_period` preserving anchor EOM/day."""
    return add_months(anchor, steps * months_per_period, eom=eom)


def _classify_front_stub(
    issue_date: date, first_coupon: date, months_per_period: int, eom: bool
) -> tuple[StubKind, tuple[date, ...]]:
    """Classify front period [issue_date, first_coupon] and return front quasi boundaries."""
    q1 = _step_date(first_coupon, -1, months_per_period, eom)
    if q1 == issue_date:
        return "none", (q1,)
    if q1 < issue_date:
        return "short", (q1,)
    # issue_date < q1 < first_coupon -> check strictly < 2 periods
    q2 = _step_date(first_coupon, -2, months_per_period, eom)
    if issue_date <= q2:
        raise ValidationError(
            f"First stub [{issue_date.isoformat()}, {first_coupon.isoformat()}] "
            "must be strictly shorter than 2 coupon periods (D-003)"
        )
    return "long", (q2, q1)


def _classify_back_stub(
    penultimate_coupon: date, maturity_date: date, months_per_period: int, eom: bool
) -> tuple[StubKind, tuple[date, ...]]:
    """Classify back period [penultimate_coupon, maturity_date] and return tail quasi bounds."""
    q1 = _step_date(penultimate_coupon, 1, months_per_period, eom)
    if q1 == maturity_date:
        return "none", (q1,)
    if q1 > maturity_date:
        return "short", (q1,)
    # penultimate_coupon < q1 < maturity_date -> check strictly < 2 periods
    q2 = _step_date(penultimate_coupon, 2, months_per_period, eom)
    if maturity_date >= q2:
        raise ValidationError(
            f"Last stub [{penultimate_coupon.isoformat()}, {maturity_date.isoformat()}] "
            "must be strictly shorter than 2 coupon periods (D-003)"
        )
    return "long", (q1, q2)


def _build_fixed_grid(
    ts: BondTermSheet,
) -> tuple[tuple[date, ...], tuple[date, ...], StubKind, StubKind]:
    """Generate unadjusted coupon dates, quasi-coupon grid, and derived stub kinds."""
    assert ts.frequency is not None
    months_step = 12 // ts.frequency
    issue = ts.issue_date
    maturity = ts.maturity_date
    fc = ts.first_coupon_date
    pc = ts.penultimate_coupon_date

    if fc is None and pc is None:
        # Step backward from maturity (D-003)
        reg_dates_rev: list[date] = [maturity]
        k = 1
        while True:
            d = _step_date(maturity, -k, months_step, ts.eom)
            reg_dates_rev.append(d)
            if d <= issue:
                break
            k += 1
        quasi = tuple(reversed(reg_dates_rev))
        first_kind: StubKind = "none" if quasi[0] == issue else "short"
        unadj = (issue,) + quasi[1:]
        return unadj, quasi, first_kind, "none"

    if fc is not None and pc is None:
        first_kind, front_quasi = _classify_front_stub(issue, fc, months_step, ts.eom)
        reg_dates: list[date] = [fc]
        k = 1
        while reg_dates[-1] < maturity:
            reg_dates.append(_step_date(fc, k, months_step, ts.eom))
            k += 1

        if reg_dates[-1] == maturity:
            last_kind: StubKind = "none"
            unadj = (issue,) + tuple(reg_dates)
            quasi = front_quasi + tuple(reg_dates)
        else:
            last_kind = "short"
            # reg_dates[-2] < maturity < reg_dates[-1]
            unadj = (issue,) + tuple(reg_dates[:-1]) + (maturity,)
            quasi = front_quasi + tuple(reg_dates)
        return unadj, quasi, first_kind, last_kind

    if fc is None and pc is not None:
        last_kind, tail_quasi = _classify_back_stub(pc, maturity, months_step, ts.eom)
        reg_rev: list[date] = [pc]
        k = 1
        while True:
            d = _step_date(pc, -k, months_step, ts.eom)
            reg_rev.append(d)
            if d <= issue:
                break
            k += 1
        front_grid = tuple(reversed(reg_rev))
        first_kind = "none" if front_grid[0] == issue else "short"
        unadj = (issue,) + front_grid[1:] + (maturity,)
        quasi = front_grid + tail_quasi
        return unadj, quasi, first_kind, last_kind

    # Both fc and pc specified (D-003: validate exact frequency alignment)
    assert fc is not None and pc is not None
    reg_middle: list[date] = [fc]
    k = 1
    while reg_middle[-1] < pc:
        reg_middle.append(_step_date(fc, k, months_step, ts.eom))
        k += 1
    if reg_middle[-1] != pc:
        raise ValidationError(
            f"first_coupon_date ({fc.isoformat()}) and penultimate_coupon_date "
            f"({pc.isoformat()}) are not separated by an integer number of {ts.frequency}x/yr "
            f"periods (eom={ts.eom})"
        )

    first_kind, front_quasi = _classify_front_stub(issue, fc, months_step, ts.eom)
    last_kind, tail_quasi = _classify_back_stub(pc, maturity, months_step, ts.eom)
    unadj = (issue,) + tuple(reg_middle) + (maturity,)
    quasi = front_quasi + tuple(reg_middle) + tail_quasi
    return unadj, quasi, first_kind, last_kind


def _compute_period_accrual(
    ts: BondTermSheet,
    accrual_start: date,
    accrual_end: date,
    quasi_dates: tuple[date, ...],
) -> Decimal:
    """Compute exact Decimal accrual fraction tau_k for a period."""
    if ts.day_count == DayCountConvention.ACT_ACT_ICMA:
        assert ts.frequency is not None
        # Extend quasi_dates by 1 step at ends if adjusted_accrual shifted outside bounds.
        ext_quasi = quasi_dates
        months_step = 12 // ts.frequency
        while accrual_start < ext_quasi[0]:
            ext_quasi = (_step_date(ext_quasi[0], -1, months_step, ts.eom),) + ext_quasi
        while accrual_end > ext_quasi[-1]:
            ext_quasi = ext_quasi + (_step_date(ext_quasi[-1], 1, months_step, ts.eom),)
        return icma_year_fraction(accrual_start, accrual_end, ts.frequency, ext_quasi)

    return year_fraction(accrual_start, accrual_end, ts.day_count)


def _reference_bounds_for_period(
    unadj_start: date,
    unadj_end: date,
    quasi_dates: tuple[date, ...],
) -> tuple[date, date]:
    """Find enclosing or leading quasi-coupon bounds for period [unadj_start, unadj_end]."""
    ref_start = quasi_dates[0]
    for q in quasi_dates:
        if q <= unadj_start:
            ref_start = q
        else:
            break
    ref_end = quasi_dates[-1]
    for q in quasi_dates:
        if q >= unadj_end:
            ref_end = q
            break
    return ref_start, ref_end


def zero_coupon_year_fraction(ts: BondTermSheet, start: date, end: date) -> Decimal:
    """Year fraction for a zero-coupon accrual/discount interval under the bond day count.

    ACT/ACT ICMA needs quasi-coupon reference periods: they are anchored at maturity and
    stepped back (and forward, if `end` lies after maturity) by 12/f months, where f is the
    explicit zero-coupon compounding frequency (D-005, D-015).
    """
    if ts.day_count != DayCountConvention.ACT_ACT_ICMA:
        return year_fraction(start, end, ts.day_count)
    freq = ts.effective_compounding_frequency
    step = 12 // freq
    back = [ts.maturity_date]
    k = 1
    while back[-1] > start:
        back.append(add_months(ts.maturity_date, -k * step, eom=ts.eom))
        k += 1
    quasi = tuple(reversed(back))
    k = 1
    while quasi[-1] < end:
        quasi = (*quasi, add_months(ts.maturity_date, k * step, eom=ts.eom))
        k += 1
    return icma_year_fraction(start, end, freq, quasi)


def _generate_schedule_uncached(
    ts: BondTermSheet,
    calendar: HolidayCalendar,
) -> BondSchedule:
    """Build a BondSchedule from an immutable BondTermSheet and HolidayCalendar."""
    with decimal_context():
        if ts.coupon_type == CouponType.ZERO:
            pay_date = calendar.adjust_date(ts.maturity_date, ts.business_day_convention)
            acc_start = (
                calendar.adjust_date(ts.issue_date, ts.business_day_convention)
                if ts.adjusted_accrual
                else ts.issue_date
            )
            acc_end = pay_date if ts.adjusted_accrual else ts.maturity_date
            if acc_end <= acc_start:
                raise ValidationError(
                    "Adjusted accrual dates are non-increasing for zero-coupon bond"
                )
            tau = zero_coupon_year_fraction(ts, acc_start, acc_end)
            period = CashFlowPeriod(
                period_index=1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ref_start=ts.issue_date,
                ref_end=ts.maturity_date,
                accrual_fraction=tau,
                coupon_amount=Decimal(0),
                principal_amount=ts.face_value,
                total_cash_flow=ts.face_value,
                is_stub=False,
            )
            return BondSchedule(
                term_sheet=ts,
                periods=(period,),
                stub_type=StubType.NONE,
                first_stub_kind="none",
                last_stub_kind="none",
                quasi_coupon_dates=(ts.issue_date, ts.maturity_date),
            )

        unadj_dates, quasi_dates, first_kind, last_kind = _build_fixed_grid(ts)
        stub_type = StubType.from_kinds(first_kind, last_kind)
        num_periods = len(unadj_dates) - 1

        if ts.adjusted_accrual:
            accrual_dates = tuple(
                unadj_dates[0]
                if i == 0
                else calendar.adjust_date(d, ts.business_day_convention)
                for i, d in enumerate(unadj_dates)
            )
        else:
            accrual_dates = unadj_dates

        payment_dates = tuple(
            calendar.adjust_date(d, ts.business_day_convention) for d in unadj_dates[1:]
        )

        # Verify strictly increasing payment and accrual dates (I7)
        for i in range(num_periods):
            if accrual_dates[i + 1] <= accrual_dates[i]:
                raise ValidationError(
                    f"Non-increasing accrual period {i + 1}: "
                    f"{accrual_dates[i]} -> {accrual_dates[i + 1]}"
                )
            if i > 0 and payment_dates[i] <= payment_dates[i - 1]:
                raise ValidationError(
                    f"Non-increasing payment dates at period {i + 1}: "
                    f"{payment_dates[i - 1]} -> {payment_dates[i]}"
                )

        periods: list[CashFlowPeriod] = []
        for idx in range(num_periods):
            acc_start = accrual_dates[idx]
            acc_end = accrual_dates[idx + 1]
            unadj_start = unadj_dates[idx]
            unadj_end = unadj_dates[idx + 1]
            ref_start, ref_end = _reference_bounds_for_period(
                unadj_start, unadj_end, quasi_dates
            )
            tau = _compute_period_accrual(ts, acc_start, acc_end, quasi_dates)
            coupon_amt = ts.face_value * ts.coupon_rate * tau
            principal_amt = ts.face_value if idx == num_periods - 1 else Decimal(0)
            is_stub = (idx == 0 and first_kind != "none") or (
                idx == num_periods - 1 and last_kind != "none"
            )
            periods.append(
                CashFlowPeriod(
                    period_index=idx + 1,
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=payment_dates[idx],
                    ref_start=ref_start,
                    ref_end=ref_end,
                    accrual_fraction=tau,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_cash_flow=coupon_amt + principal_amt,
                    is_stub=is_stub,
                )
            )

        return BondSchedule(
            term_sheet=ts,
            periods=tuple(periods),
            stub_type=stub_type,
            first_stub_kind=first_kind,
            last_stub_kind=last_kind,
            quasi_coupon_dates=quasi_dates,
        )


@lru_cache(maxsize=4096)
def _cached_schedule(
    ts: BondTermSheet,
    holidays_key: tuple[date, ...],
) -> BondSchedule:
    # Reconstruct lightweight calendar from canonical normalized key (D-011)
    cal = HolidayCalendar(holidays=holidays_key)
    return _generate_schedule_uncached(ts, cal)


def generate_schedule(
    term_sheet: BondTermSheet,
    calendar: HolidayCalendar | None = None,
) -> BondSchedule:
    """Generate (or retrieve from deterministic cache) a BondSchedule (SPEC Section 6, D-011)."""
    cal = calendar if calendar is not None else HolidayCalendar()
    return _cached_schedule(term_sheet, cal.key)


def clear_schedule_cache() -> None:
    """Clear the schedule LRU cache (useful for cache-hit vs recompute tests)."""
    _cached_schedule.cache_clear()
