"""Seeded Hypothesis property-based tests for M1 day counts and schedules."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from bondengine.conventions.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.conventions.daycount import DayCountConvention, days_between, year_fraction
from bondengine.conventions.schedule import generate_schedule
from bondengine.models.termsheet import BondTermSheet


@given(
    d1=st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 1, 1)),
    span1=st.integers(min_value=0, max_value=3650),
    span2=st.integers(min_value=0, max_value=3650),
    conv=st.sampled_from(
        [
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
        ]
    ),
)
def test_property_additive_day_counts(
    d1: date, span1: int, span2: int, conv: DayCountConvention
) -> None:
    """Property: ACT/360, ACT/365F, and ACT/ACT ISDA are additive within 1e-45 (50-dp Decimal)."""
    d2 = d1 + timedelta(days=span1)
    d3 = d2 + timedelta(days=span2)
    if conv in (DayCountConvention.ACT_360, DayCountConvention.ACT_365F):
        assert days_between(d1, d2, conv) + days_between(d2, d3, conv) == days_between(d1, d3, conv)
    left = year_fraction(d1, d2, conv) + year_fraction(d2, d3, conv)
    right = year_fraction(d1, d3, conv)
    assert abs(left - right) <= Decimal("1e-45")


@given(
    issue=st.dates(min_value=date(2015, 1, 1), max_value=date(2025, 12, 31)),
    tenor_days=st.integers(min_value=30, max_value=3650),
    freq=st.sampled_from([1, 2, 4, 12]),
    day_count=st.sampled_from(list(DayCountConvention)),
    bdc=st.sampled_from(list(BusinessDayConvention)),
    eom=st.booleans(),
)
def test_property_schedule_integrity(
    issue: date,
    tenor_days: int,
    freq: int,
    day_count: DayCountConvention,
    bdc: BusinessDayConvention,
    eom: bool,
) -> None:
    """Property: I7 invariants hold across arbitrary generated term sheets."""
    maturity = issue + timedelta(days=tenor_days)
    cal = HolidayCalendar.from_dates([date(2020, 1, 1), date(2024, 12, 25)])
    ts = BondTermSheet(
        issue_date=issue,
        maturity_date=maturity,
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0525"),
        day_count=day_count,
        frequency=freq,
        business_day_convention=bdc,
        eom=eom,
    )
    sched = generate_schedule(ts, cal)
    assert len(sched.periods) >= 1
    assert sum((p.principal_amount for p in sched.periods), Decimal(0)) == ts.face_value
    for i, p in enumerate(sched.periods):
        assert p.accrual_start < p.accrual_end
        if i > 0:
            assert sched.periods[i - 1].accrual_end == p.accrual_start
            assert sched.periods[i - 1].payment_date < p.payment_date
        if bdc != BusinessDayConvention.UNADJUSTED:
            assert cal.is_business_day(p.payment_date)
