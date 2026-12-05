"""Seeded Hypothesis property-based tests for M2 reference pricing and yield solver."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from bondengine.conventions.daycount import DayCountConvention
from bondengine.engine.reference import price_from_yield
from bondengine.engine.solver import yield_from_price
from bondengine.models.termsheet import BondTermSheet


@given(
    issue=st.dates(min_value=date(2018, 1, 1), max_value=date(2024, 12, 31)),
    tenor_days=st.integers(min_value=90, max_value=3650),
    settle_frac=st.floats(min_value=0.0, max_value=0.95),
    freq=st.sampled_from([1, 2, 4, 12]),
    day_count=st.sampled_from(list(DayCountConvention)),
    coupon_bps=st.integers(min_value=0, max_value=1500),
    yield_bps=st.integers(min_value=-500, max_value=2500),
)
def test_property_i2_roundtrip_and_i6_accrued(
    issue: date,
    tenor_days: int,
    settle_frac: float,
    freq: int,
    day_count: DayCountConvention,
    coupon_bps: int,
    yield_bps: int,
) -> None:
    """Property: I2 round-trip <= 1e-10 and I6 accrued bounds hold over random bonds."""
    maturity = issue + timedelta(days=tenor_days)
    settle_offset = min(tenor_days - 1, int(tenor_days * settle_frac))
    settle = issue + timedelta(days=settle_offset)
    coupon_rate = Decimal(coupon_bps) / Decimal(10000)
    y = Decimal(yield_bps) / Decimal(10000)

    ts = BondTermSheet(
        issue_date=issue,
        maturity_date=maturity,
        face_value=Decimal("100"),
        coupon_rate=coupon_rate,
        day_count=day_count,
        frequency=freq,
    )
    pr = price_from_yield(ts, settle, y)
    assert pr.accrued_interest >= Decimal(0)
    assert pr.dirty_price == pr.clean_price + pr.accrued_interest

    solved = yield_from_price(ts, settle, pr.dirty_price, price_type="dirty")
    re_priced = price_from_yield(ts, settle, solved.yield_to_maturity)
    assert abs(re_priced.dirty_price - pr.dirty_price) <= Decimal("1e-10")
    assert abs(solved.yield_to_maturity - y) <= Decimal("1e-10")


@given(
    y1_bps=st.integers(min_value=-900, max_value=2000),
    delta_bps=st.integers(min_value=1, max_value=1000),
    freq=st.sampled_from([1, 2, 4, 12]),
)
def test_property_i3_monotonic_in_yield(y1_bps: int, delta_bps: int, freq: int) -> None:
    """Property: I3 dirty price is strictly decreasing with increasing yield."""
    ts = BondTermSheet(
        issue_date=date(2022, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=freq,
    )
    settle = date(2024, 6, 1)
    y1 = Decimal(y1_bps) / Decimal(10000)
    y2 = Decimal(y1_bps + delta_bps) / Decimal(10000)
    assert price_from_yield(ts, settle, y1).dirty_price > price_from_yield(
        ts, settle, y2
    ).dirty_price
