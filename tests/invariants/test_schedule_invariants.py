"""Invariant I7, I1, I12, and Section 8 edge-case tests for schedule generation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date
from decimal import Decimal

import pytest

from bondengine.conventions.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.conventions.daycount import DayCountConvention
from bondengine.conventions.schedule import clear_schedule_cache, generate_schedule
from bondengine.exceptions import ValidationError
from bondengine.models.termsheet import BondTermSheet, CouponType, StubType


def _assert_schedule_invariants(
    ts: BondTermSheet,
    cal: HolidayCalendar,
) -> None:
    """Verify all I7 invariants on a generated BondSchedule."""
    sched = generate_schedule(ts, cal)
    periods = sched.periods
    assert len(periods) >= 1

    # Dates strictly increasing; accrual periods contiguous
    for idx, p in enumerate(periods):
        assert p.period_index == idx + 1
        assert p.accrual_start < p.accrual_end
        if idx > 0:
            prev = periods[idx - 1]
            assert prev.accrual_end == p.accrual_start
            assert prev.payment_date < p.payment_date
        if ts.business_day_convention != BusinessDayConvention.UNADJUSTED:
            assert cal.is_business_day(p.payment_date)
            if ts.adjusted_accrual:
                assert cal.is_business_day(p.accrual_end)

    # Principal sums to F; intermediate principal is zero; final flow includes principal
    total_principal = sum((p.principal_amount for p in periods), Decimal(0))
    assert total_principal == ts.face_value
    for p in periods[:-1]:
        assert p.principal_amount == Decimal(0)
        assert p.total_cash_flow == p.coupon_amount
    assert periods[-1].principal_amount == ts.face_value
    assert periods[-1].total_cash_flow == periods[-1].coupon_amount + ts.face_value


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
@pytest.mark.parametrize("day_count", list(DayCountConvention))
@pytest.mark.parametrize("bdc", list(BusinessDayConvention))
def test_i7_regular_schedules_across_conventions(
    freq: int, day_count: DayCountConvention, bdc: BusinessDayConvention
) -> None:
    """I7 holds across all frequencies, day counts, and business-day conventions."""
    cal = HolidayCalendar.from_dates([date(2025, 1, 1), date(2025, 7, 4), date(2026, 1, 1)])
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2027, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=day_count,
        coupon_type=CouponType.FIXED,
        frequency=freq,
        business_day_convention=bdc,
    )
    _assert_schedule_invariants(ts, cal)
    sched = generate_schedule(ts, cal)
    assert sched.stub_type == StubType.NONE
    assert len(sched.periods) == 3 * freq


def test_i7_zero_coupon_and_thirty_year_and_short_bond() -> None:
    """I7 holds for zero-coupon, 30-year bonds, and <1-period bonds."""
    cal = HolidayCalendar.from_dates([])

    # Zero-coupon requires explicit compounding_frequency
    zc = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        day_count=DayCountConvention.ACT_365F,
        coupon_type=CouponType.ZERO,
        frequency=None,
        compounding_frequency=2,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    _assert_schedule_invariants(zc, cal)
    zc_sched = generate_schedule(zc, cal)
    assert len(zc_sched.periods) == 1
    assert zc_sched.periods[0].coupon_amount == Decimal(0)

    # 30-year semi-annual bond
    long_bond = BondTermSheet(
        issue_date=date(2020, 2, 29),
        maturity_date=date(2050, 2, 28),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.045"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        eom=True,
    )
    _assert_schedule_invariants(long_bond, cal)
    assert len(generate_schedule(long_bond, cal).periods) == 60

    # < 1-period bond
    short_bond = BondTermSheet(
        issue_date=date(2024, 4, 10),
        maturity_date=date(2024, 7, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    _assert_schedule_invariants(short_bond, cal)
    short_sched = generate_schedule(short_bond, cal)
    assert len(short_sched.periods) == 1
    assert short_sched.stub_type == StubType.SHORT_FIRST


def test_i7_stubs_short_long_first_last_and_eom() -> None:
    """Short/long first and last stubs derive accurate stub_type and cash flows."""
    cal = HolidayCalendar.from_dates([])

    # Short first stub (backward from maturity)
    sf = BondTermSheet(
        issue_date=date(2024, 3, 1),
        maturity_date=date(2026, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    _assert_schedule_invariants(sf, cal)
    sf_sched = generate_schedule(sf, cal)
    assert sf_sched.stub_type == StubType.SHORT_FIRST
    assert sf_sched.periods[0].accrual_end == date(2024, 7, 15)
    assert sf_sched.periods[0].is_stub

    # Long first stub via first_coupon_date
    lf = BondTermSheet(
        issue_date=date(2023, 11, 1),
        maturity_date=date(2026, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        first_coupon_date=date(2024, 7, 15),
    )
    _assert_schedule_invariants(lf, cal)
    lf_sched = generate_schedule(lf, cal)
    assert lf_sched.stub_type == StubType.LONG_FIRST
    assert lf_sched.periods[0].accrual_end == date(2024, 7, 15)
    assert lf_sched.periods[0].accrual_fraction > Decimal("0.5")

    # Short last stub via penultimate_coupon_date
    sl = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 4, 1),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        penultimate_coupon_date=date(2026, 1, 15),
    )
    _assert_schedule_invariants(sl, cal)
    sl_sched = generate_schedule(sl, cal)
    assert sl_sched.stub_type == StubType.SHORT_LAST
    assert sl_sched.periods[-1].accrual_start == date(2026, 1, 15)

    # Long last stub via penultimate_coupon_date
    ll = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026, 10, 1),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        penultimate_coupon_date=date(2026, 1, 15),
    )
    _assert_schedule_invariants(ll, cal)
    ll_sched = generate_schedule(ll, cal)
    assert ll_sched.stub_type == StubType.LONG_LAST
    assert ll_sched.periods[-1].accrual_fraction > Decimal("0.5")

    # Both first and penultimate stubs (short first + short last)
    both = BondTermSheet(
        issue_date=date(2024, 3, 1),
        maturity_date=date(2026, 4, 1),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.THIRTY_360_US,
        frequency=2,
        first_coupon_date=date(2024, 7, 15),
        penultimate_coupon_date=date(2026, 1, 15),
    )
    _assert_schedule_invariants(both, cal)
    assert generate_schedule(both, cal).stub_type == StubType.SHORT_FIRST_SHORT_LAST


def test_i7_adjusted_accrual_flag_behavior() -> None:
    """D-001: adjusted_accrual=False keeps accrual dates unadjusted; True adjusts them."""
    # 2025-02-15 is Saturday -> Modified Following adjusts payment to 2025-02-17
    cal = HolidayCalendar.from_dates([])
    ts_unadj = BondTermSheet(
        issue_date=date(2024, 8, 15),
        maturity_date=date(2025, 8, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        adjusted_accrual=False,
    )
    sched_unadj = generate_schedule(ts_unadj, cal)
    assert sched_unadj.periods[0].accrual_end == date(2025, 2, 15)
    assert sched_unadj.periods[0].payment_date == date(2025, 2, 17)

    ts_adj = BondTermSheet(
        issue_date=date(2024, 8, 15),
        maturity_date=date(2025, 8, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        adjusted_accrual=True,
    )
    sched_adj = generate_schedule(ts_adj, cal)
    assert sched_adj.periods[0].accrual_end == date(2025, 2, 17)
    assert sched_adj.periods[1].accrual_start == date(2025, 2, 17)
    assert sched_adj.periods[0].payment_date == date(2025, 2, 17)


def test_schedule_cache_hit_equals_recompute() -> None:
    """SPEC Section 6: cached schedule equals fresh recompute."""
    cal = HolidayCalendar.from_dates([date(2025, 1, 1)])
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        business_day_convention=BusinessDayConvention.FOLLOWING,
    )
    clear_schedule_cache()
    first = generate_schedule(ts, cal)
    second = generate_schedule(ts, cal)
    clear_schedule_cache()
    recomputed = generate_schedule(ts, cal)
    assert first == second == recomputed


def test_i12_termsheet_and_schedule_validation_errors() -> None:
    """I12: invalid term sheets and inconsistent stubs raise ValidationError."""
    cal = HolidayCalendar.from_dates([])

    # Maturity <= issue
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2025, 1, 1),
            maturity_date=date(2025, 1, 1),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            day_count=DayCountConvention.ACT_365F,
            frequency=2,
        )

    # Float forbidden in reference path
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2025, 1, 1),
            face_value=100.0,  # type: ignore[arg-type]
            coupon_rate=Decimal("0.05"),
            day_count=DayCountConvention.ACT_365F,
            frequency=2,
        )

    # Zero coupon without compounding_frequency
    with pytest.raises(ValidationError):
        BondTermSheet(
            issue_date=date(2024, 1, 1),
            maturity_date=date(2026, 1, 1),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            day_count=DayCountConvention.ACT_365F,
            coupon_type=CouponType.ZERO,
            frequency=None,
            compounding_frequency=None,
        )

    # Inconsistent first_coupon_date and penultimate_coupon_date
    bad_both = BondTermSheet(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 10, 1),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        first_coupon_date=date(2024, 7, 15),
        penultimate_coupon_date=date(2026, 2, 15),  # not 6m grid from 2024-07-15
    )
    with pytest.raises(ValidationError):
        generate_schedule(bad_both, cal)

    # Long stub >= 2 periods rejected
    too_long_first = BondTermSheet(
        issue_date=date(2023, 1, 1),
        maturity_date=date(2026, 7, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        first_coupon_date=date(2024, 7, 15),  # 18 months > 2 semi-annual periods
    )
    with pytest.raises(ValidationError):
        generate_schedule(too_long_first, cal)


def test_section8_eom_and_maturity_on_weekend_holiday() -> None:
    """Section 8: EOM across Feb 28/29/30/31 and maturity on weekend/holiday."""
    cal = HolidayCalendar.from_dates([date(2025, 11, 28)])  # Friday holiday before weekend

    # EOM=True from 2023-08-31 to 2025-02-28 hits 2024-02-29, 2024-08-31, 2025-02-28
    eom_ts = BondTermSheet(
        issue_date=date(2023, 8, 31),
        maturity_date=date(2025, 2, 28),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        eom=True,
    )
    eom_sched = generate_schedule(eom_ts, cal)
    assert [p.accrual_end for p in eom_sched.periods] == [
        date(2024, 2, 29),
        date(2024, 8, 31),
        date(2025, 2, 28),
    ]
    for p in eom_sched.periods:
        assert p.accrual_fraction == Decimal(1) / Decimal(2)

    # Maturity on Saturday 2025-11-29 with Friday 2025-11-28 holiday:
    # PRECEDING -> Thursday 2025-11-27; FOLLOWING -> Monday 2025-12-01;
    # MODIFIED_FOLLOWING wraps month -> Thursday 2025-11-27.
    expected_maturity_pay = {
        BusinessDayConvention.UNADJUSTED: date(2025, 11, 29),
        BusinessDayConvention.FOLLOWING: date(2025, 12, 1),
        BusinessDayConvention.MODIFIED_FOLLOWING: date(2025, 11, 27),
        BusinessDayConvention.PRECEDING: date(2025, 11, 27),
    }
    for bdc, expected_pay in expected_maturity_pay.items():
        ts = BondTermSheet(
            issue_date=date(2024, 11, 29),
            maturity_date=date(2025, 11, 29),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            day_count=DayCountConvention.ACT_365F,
            frequency=1,
            business_day_convention=bdc,
        )
        sched = generate_schedule(ts, cal)
        assert sched.periods[-1].payment_date == expected_pay


def test_schedule_immutability_and_calendar_cache_key() -> None:
    """Fix 5(b): schedules are immutable and HolidayCalendar is part of the cache key."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2025, 7, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        business_day_convention=BusinessDayConvention.FOLLOWING,
    )
    cal_empty = HolidayCalendar.from_dates([])
    cal_holiday = HolidayCalendar.from_dates([date(2024, 7, 15)])

    clear_schedule_cache()
    sched_empty = generate_schedule(ts, cal_empty)
    sched_holiday = generate_schedule(ts, cal_holiday)

    assert sched_empty.periods[0].payment_date == date(2024, 7, 15)
    assert sched_holiday.periods[0].payment_date == date(2024, 7, 16)

    with pytest.raises(FrozenInstanceError):
        sched_empty.stub_type = StubType.SHORT_FIRST  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        sched_empty.periods[0].coupon_amount = Decimal("999")  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        ts.coupon_rate = Decimal("0.99")  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cal_holiday.holidays = ()  # type: ignore[misc]


def test_published_icma_long_stub_schedule() -> None:
    """Fix 5(a): published ISDA/ICMA long first stub [2003-02-01, 2004-01-01] via schedule."""
    ts = BondTermSheet(
        issue_date=date(2003, 2, 1),
        first_coupon_date=date(2004, 1, 1),
        maturity_date=date(2005, 1, 1),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    sched = generate_schedule(ts, HolidayCalendar())
    assert sched.stub_type == StubType.LONG_FIRST
    expected_tau = Decimal(150) / (Decimal(2) * Decimal(181)) + Decimal(1) / Decimal(2)
    assert sched.periods[0].accrual_fraction == expected_tau
