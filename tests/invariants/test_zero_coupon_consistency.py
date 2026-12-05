"""Regression tests for the three inconsistencies found in the pre-M3 audit (D-015..D-017)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine.conventions.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.conventions.daycount import DayCountConvention, year_fraction
from bondengine.conventions.schedule import generate_schedule
from bondengine.engine.reference import price_from_yield
from bondengine.models.termsheet import BondTermSheet, CouponType

D = Decimal


def _zero(
    day_count: DayCountConvention,
    freq: int = 2,
    issue: date = date(2024, 1, 15),
    maturity: date = date(2029, 1, 15),
    bdc: BusinessDayConvention = BusinessDayConvention.UNADJUSTED,
    adjusted_accrual: bool = False,
) -> BondTermSheet:
    return BondTermSheet(
        issue_date=issue,
        maturity_date=maturity,
        face_value=D("100"),
        coupon_rate=D("0"),
        day_count=day_count,
        coupon_type=CouponType.ZERO,
        frequency=None,
        compounding_frequency=freq,
        business_day_convention=bdc,
        adjusted_accrual=adjusted_accrual,
    )


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_d015_zero_coupon_icma_schedule_builds_and_matches_pricer(freq: int) -> None:
    """Regression: generate_schedule used to raise ConventionError for zero + ACT/ACT ICMA."""
    ts = _zero(DayCountConvention.ACT_ACT_ICMA, freq=freq)
    sched = generate_schedule(ts)
    assert len(sched.periods) == 1
    # 5 whole years of regular quasi-periods: tau must be exactly 5 under ICMA
    # exact for f in {1, 2, 4}; 1/12 repeats in base 10, so allow 1 ULP at 50 digits
    assert abs(sched.periods[0].accrual_fraction - D(5)) <= D("1e-45")
    # schedule fraction == pricer exponent / f when settling at issue
    p = price_from_yield(ts, ts.issue_date, D("0.05"))
    assert p.fractional_period / D(freq) == sched.periods[0].accrual_fraction


def test_d015_zero_coupon_icma_stub_fraction_is_consistent() -> None:
    ts = _zero(DayCountConvention.ACT_ACT_ICMA, issue=date(2024, 3, 1), maturity=date(2029, 1, 15))
    tau = generate_schedule(ts).periods[0].accrual_fraction
    p = price_from_yield(ts, ts.issue_date, D("0.05"))
    assert p.fractional_period / D(2) == tau
    assert D("4.8") < tau < D("4.9")


def test_d016_zero_coupon_respects_adjusted_accrual_flag() -> None:
    """2029-06-03 is a Sunday: Following moves maturity to Monday 2029-06-04."""
    mat = date(2029, 6, 3)
    settle = date(2024, 6, 3)
    unadj = _zero(DayCountConvention.ACT_365F, maturity=mat,
                  bdc=BusinessDayConvention.FOLLOWING, adjusted_accrual=False)
    adj = _zero(DayCountConvention.ACT_365F, maturity=mat,
                bdc=BusinessDayConvention.FOLLOWING, adjusted_accrual=True)
    y = D("0.06")
    p_un = price_from_yield(unadj, settle, y)
    p_ad = price_from_yield(adj, settle, y)
    t_un = year_fraction(settle, mat, DayCountConvention.ACT_365F)
    t_ad = year_fraction(settle, date(2029, 6, 4), DayCountConvention.ACT_365F)
    assert p_un.fractional_period == D(2) * t_un
    assert p_ad.fractional_period == D(2) * t_ad
    assert p_ad.dirty_price < p_un.dirty_price  # later effective maturity => lower PV


def test_d016_adjusted_zero_with_custom_calendar_uses_that_calendar() -> None:
    mat = date(2029, 6, 4)  # Monday, declared holiday => Following gives Tuesday
    cal = HolidayCalendar(holidays=(mat,), name="TEST")
    adj = _zero(DayCountConvention.ACT_365F, maturity=mat,
                bdc=BusinessDayConvention.FOLLOWING, adjusted_accrual=True)
    settle = date(2024, 6, 4)
    p = price_from_yield(adj, settle, D("0.06"), cal)
    assert p.fractional_period == D(2) * year_fraction(
        settle, date(2029, 6, 5), DayCountConvention.ACT_365F
    )


def test_d017_cache_key_ignores_calendar_name_but_not_holidays() -> None:
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        face_value=D("100"),
        coupon_rate=D("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        business_day_convention=BusinessDayConvention.FOLLOWING,
    )
    a = generate_schedule(ts, HolidayCalendar(holidays=(), name="A"))
    b = generate_schedule(ts, HolidayCalendar(holidays=(), name="B"))
    assert a is b  # name is not part of the key (D-011)
    c = generate_schedule(ts, HolidayCalendar(holidays=(date(2024, 7, 15),), name="A"))
    assert c is not a
    assert c.periods[0].payment_date != a.periods[0].payment_date
