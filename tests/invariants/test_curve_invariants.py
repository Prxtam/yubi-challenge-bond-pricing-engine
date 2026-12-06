"""M3b: zero-curve discounting, z-spread and spread risk (D-005, D-028..D-030).

Independent oracles: yield pricing on a flat curve, hand-computed interpolation values, the
closed-form z-spread of a regular schedule, and central bumps of the reference pricer.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

import pytest

from bondengine.conventions.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.conventions.daycount import DayCountConvention
from bondengine.engine.curve_pricing import (
    curve_cash_flows,
    price_from_curve,
    spread_risk,
    z_spread_from_price,
)
from bondengine.engine.reference import price_from_yield
from bondengine.exceptions import CurveError, NumericalError, ValidationError
from bondengine.models.curve import CurveInterpolation, CurvePillar, Extrapolation, ZeroCurve
from bondengine.models.termsheet import BondTermSheet, CouponType
from bondengine.numerics import decimal_context

D = Decimal
V0 = date(2026, 1, 1)
ACT365 = DayCountConvention.ACT_365F
THIRTY = DayCountConvention.THIRTY_360_US


def _curve(
    pillars: list[tuple[date, str]],
    interpolation: CurveInterpolation = CurveInterpolation.LINEAR_ZERO,
    extrapolation: Extrapolation = Extrapolation.ERROR,
    freq: int | None = None,
    valuation: date = V0,
    day_count: DayCountConvention = ACT365,
) -> ZeroCurve:
    return ZeroCurve(
        valuation_date=valuation,
        pillars=tuple(CurvePillar(d, D(r)) for d, r in pillars),
        compounding_frequency=freq,
        day_count=day_count,
        interpolation=interpolation,
        extrapolation=extrapolation,
    )


def _bond(bdc: BusinessDayConvention = BusinessDayConvention.UNADJUSTED) -> BondTermSheet:
    return BondTermSheet(
        issue_date=date(2024, 1, 15), maturity_date=date(2029, 1, 15), face_value=D("100"),
        coupon_rate=D("0.06"), day_count=THIRTY, frequency=2, business_day_convention=bdc,
    )  # fmt: skip


SETTLE = date(2026, 7, 15)  # a coupon date, so w = 1 and accrued = 0
FLAT_DATES = [date(2027, 1, 15), date(2029, 1, 15)]


# ------------------------------------------------------------------ curve model
def test_discount_factor_at_pillars_matches_closed_forms() -> None:
    d1, d3 = V0 + timedelta(days=365), V0 + timedelta(days=1095)
    cont = _curve([(d1, "0.03"), (d3, "0.05")])
    assert abs(cont.discount_factor(d1) - (D("-0.03")).exp()) < D("1e-45")
    assert abs(cont.discount_factor(d3) - (D("-0.05") * D(1095) / D(365)).exp()) < D("1e-45")
    semi = _curve([(d1, "0.03"), (d3, "0.05")], freq=2)
    assert abs(semi.discount_factor(d1) - (D("1.015") ** D(-2))) < D("1e-45")
    assert cont.discount_factor(V0) == D(1)


def test_linear_zero_vs_log_linear_df_at_a_hand_computed_midpoint() -> None:
    d1, d2, d3 = (V0 + timedelta(days=n) for n in (365, 730, 1095))
    pillars = [(d1, "0.03"), (d3, "0.05")]
    lin = _curve(pillars, CurveInterpolation.LINEAR_ZERO)
    log = _curve(pillars, CurveInterpolation.LOG_LINEAR_DF)
    t3 = D(1095) / D(365)  # = 3 exactly
    assert t3 == 3
    # t = 2: linear zero -> z = 4%, DF = exp(-0.08)
    assert abs(lin.discount_factor(d2) - D("-0.08").exp()) < D("1e-45")
    # ln DF(1) = -0.03, ln DF(3) = -0.15, midpoint -0.09 -> DF = exp(-0.09)
    assert abs(log.discount_factor(d2) - D("-0.09").exp()) < D("1e-45")
    assert abs(lin.discount_factor(d2) - log.discount_factor(d2)) > D("0.005")  # genuinely differ
    for c in (lin, log):  # both reproduce the pillars
        assert abs(c.discount_factor(d1) - D("-0.03").exp()) < D("1e-40")
        assert abs(c.discount_factor(d3) - D("-0.15").exp()) < D("1e-40")


def test_extrapolation_errors_by_default_and_is_flat_when_opted_in() -> None:
    d1, d3 = V0 + timedelta(days=365), V0 + timedelta(days=1095)
    pillars = [(d1, "0.03"), (d3, "0.05")]
    strict = _curve(pillars)
    with pytest.raises(CurveError):
        strict.discount_factor(V0 + timedelta(days=30))  # before first pillar
    with pytest.raises(CurveError):
        strict.discount_factor(V0 + timedelta(days=2000))  # after last pillar
    for interp in CurveInterpolation:
        flat = _curve(pillars, interp, Extrapolation.FLAT)
        far = V0 + timedelta(days=1825)  # t = 5
        assert abs(flat.discount_factor(far) - (D("-0.05") * 5).exp()) < D("1e-40")
        near = V0 + timedelta(days=73)  # t = 0.2
        assert abs(flat.discount_factor(near) - (D("-0.03") * D("0.2")).exp()) < D("1e-40")


@pytest.mark.parametrize("interp", list(CurveInterpolation))
@pytest.mark.parametrize("freq", [None, 1, 2, 4, 12])
def test_discount_factors_strictly_decrease_for_non_inverted_curves(
    interp: CurveInterpolation, freq: int | None
) -> None:
    pillars = [
        (V0 + timedelta(days=365 * k), r) for k, r in ((1, "0.01"), (3, "0.03"), (7, "0.05"))
    ]
    c = _curve(pillars, interp, Extrapolation.FLAT, freq)
    dfs = [c.discount_factor(V0 + timedelta(days=30 * n)) for n in range(1, 120)]
    assert all(a > b for a, b in zip(dfs, dfs[1:], strict=False))
    assert all(D(0) < x < D(1) for x in dfs)


def test_curve_validation() -> None:
    d1, d2 = V0 + timedelta(days=365), V0 + timedelta(days=730)
    with pytest.raises(CurveError):
        _curve([])
    with pytest.raises(CurveError):
        _curve([(d1, "0.03"), (d1, "0.04")])  # duplicate
    with pytest.raises(CurveError):
        _curve([(d2, "0.03"), (d1, "0.04")])  # unsorted
    with pytest.raises(CurveError):
        _curve([(V0, "0.03")])  # pillar not after valuation
    with pytest.raises(CurveError):
        _curve([(d1, "0.03")], freq=3)
    with pytest.raises(CurveError):
        _curve([(d1, "0.03")], day_count=DayCountConvention.ACT_ACT_ICMA)
    with pytest.raises(CurveError):
        _curve([(d1, "-3")], freq=2)  # 1 + z/f <= 0
    with pytest.raises(ValidationError):
        ZeroCurve(V0, (CurvePillar(d1, 0.03),))  # type: ignore[arg-type]
    with pytest.raises(CurveError):
        _curve([(d1, "0.03")]).discount_factor(V0 - timedelta(days=1))


# ------------------------------------------------------------------ pricing
@pytest.mark.parametrize("interp", list(CurveInterpolation))
def test_flat_periodic_curve_reproduces_yield_pricing_exactly(interp: CurveInterpolation) -> None:
    """On a coupon date with a 30/360 curve and bond, DF = (1 + y/f)^-(k+1) exactly."""
    y = D("0.07")
    curve = _curve(
        [(d, "0.07") for d in FLAT_DATES], interp, freq=2, valuation=SETTLE, day_count=THIRTY
    )
    got = price_from_curve(_bond(), SETTLE, curve)
    ref = price_from_yield(_bond(), SETTLE, y)
    assert abs(got.dirty_price - ref.dirty_price) < D("1e-35")
    assert abs(got.clean_price - ref.clean_price) < D("1e-35")
    assert got.accrued_interest == ref.accrued_interest == 0


def test_flat_continuous_curve_reproduces_yield_pricing_exactly() -> None:
    z = 2 * (D(1) + D("0.07") / 2).ln()  # continuous rate equivalent to 7% semi-annual
    curve = _curve([(d, str(z)) for d in FLAT_DATES], valuation=SETTLE, day_count=THIRTY)
    got = price_from_curve(_bond(), SETTLE, curve)
    assert abs(got.dirty_price - price_from_yield(_bond(), SETTLE, D("0.07")).dirty_price) < D(
        "1e-35"
    )


def test_accrued_interest_matches_reference_between_coupons() -> None:
    settle = date(2026, 9, 3)
    curve = _curve([(date(2026, 12, 1), "0.05"), (date(2029, 6, 1), "0.05")], valuation=settle,
                   day_count=THIRTY, extrapolation=Extrapolation.FLAT)  # fmt: skip
    got = price_from_curve(_bond(), settle, curve)
    ref = price_from_yield(_bond(), settle, D("0.05"))
    assert got.accrued_interest == ref.accrued_interest > 0
    with decimal_context():
        assert abs(got.dirty_price - got.clean_price - got.accrued_interest) < D("1e-40")


def test_z_spread_has_a_closed_form_on_a_regular_schedule() -> None:
    c = 2 * (D("1.025")).ln()  # flat continuous = 5% semi-annual
    curve = _curve([(d, str(c)) for d in FLAT_DATES], valuation=SETTLE, day_count=THIRTY)
    target = price_from_yield(_bond(), SETTLE, D("0.07")).clean_price
    res = z_spread_from_price(_bond(), SETTLE, curve, target)
    assert abs(res.z_spread - 2 * (D("1.035") / D("1.025")).ln()) < D("1e-30")
    assert abs(res.price.clean_price - target) < D("1e-30")
    assert res.iterations > 0


def test_z_spread_round_trip_and_monotonicity() -> None:
    curve = _curve([(date(2026, 12, 1), "0.04"), (date(2029, 6, 1), "0.06")],
                   valuation=date(2026, 9, 3), extrapolation=Extrapolation.FLAT)  # fmt: skip
    settle = date(2026, 9, 3)
    prices = [
        price_from_curve(_bond(), settle, curve, D(z)).dirty_price
        for z in ("-0.01", "0", "0.02", "0.1")
    ]
    assert all(a > b for a, b in zip(prices, prices[1:], strict=False))
    for z in ("-0.012", "0.0345", "0.2"):
        target = price_from_curve(_bond(), settle, curve, D(z)).clean_price
        assert abs(z_spread_from_price(_bond(), settle, curve, target).z_spread - D(z)) < D("1e-28")


def test_unreachable_z_spread_target_raises_numerical_error() -> None:
    curve = _curve([(d, "0.05") for d in FLAT_DATES], valuation=SETTLE, day_count=THIRTY)
    for target in (D("1e-30"), D("1e30")):
        with pytest.raises(NumericalError):
            z_spread_from_price(_bond(), SETTLE, curve, target)
    with pytest.raises(ValidationError):
        z_spread_from_price(_bond(), SETTLE, curve, D("-1"))


# ------------------------------------------------------------------ risk
def test_spread_duration_equals_bump_and_macaulay_on_a_consistent_flat_curve() -> None:
    z = 2 * (D(1) + D("0.07") / 2).ln()
    curve = _curve([(d, str(z)) for d in FLAT_DATES], valuation=SETTLE, day_count=THIRTY)
    risk = spread_risk(_bond(), SETTLE, curve)
    h = D("1e-6")
    up = price_from_curve(_bond(), SETTLE, curve, h).dirty_price
    dn = price_from_curve(_bond(), SETTLE, curve, -h).dirty_price
    p0 = price_from_curve(_bond(), SETTLE, curve).dirty_price
    bump_duration = -(up - dn) / (2 * h) / p0
    assert abs(risk.spread_duration - bump_duration) < D("1e-9")
    assert abs(risk.spread_dv01 - (-(up - dn) / (2 * h)) * D("0.0001")) < D("1e-10")
    from bondengine.engine.risk import risk_from_yield

    assert abs(
        risk.spread_duration - risk_from_yield(_bond(), SETTLE, D("0.07")).macaulay_duration
    ) < D("1e-30")
    assert risk.spread_dv01 > 0


def test_spread_risk_on_a_non_flat_curve_matches_bump() -> None:
    settle = date(2026, 9, 3)
    curve = _curve(
        [(date(2026, 12, 1), "0.04"), (date(2029, 6, 1), "0.065")],
        CurveInterpolation.LOG_LINEAR_DF,
        valuation=settle,
        extrapolation=Extrapolation.FLAT,
    )
    risk = spread_risk(_bond(), settle, curve, D("0.01"))
    h = D("1e-6")
    up = price_from_curve(_bond(), settle, curve, D("0.01") + h).dirty_price
    dn = price_from_curve(_bond(), settle, curve, D("0.01") - h).dirty_price
    assert abs(risk.spread_dv01 - (-(up - dn) / (2 * h)) * D("0.0001")) < D("1e-10")


# ------------------------------------------------------------------ dates and edge cases
def test_holiday_moves_the_discount_date_but_not_the_coupon_amount() -> None:
    bond = _bond(BusinessDayConvention.FOLLOWING)
    settle = date(2026, 1, 15)
    holiday = date(2026, 7, 15)  # a Wednesday coupon date declared a holiday
    cal = HolidayCalendar(holidays=(holiday,), name="T")
    curve = _curve([(date(2026, 7, 1), "0.04"), (date(2027, 7, 15), "0.06")], valuation=settle,
                   extrapolation=Extrapolation.FLAT)  # fmt: skip
    plain = {f.payment_date: f.amount for f in curve_cash_flows(bond, settle)}
    shifted = {f.payment_date: f.amount for f in curve_cash_flows(bond, settle, cal)}
    assert holiday in plain and holiday not in shifted and date(2026, 7, 16) in shifted
    assert plain[holiday] == shifted[date(2026, 7, 16)] == D("3")  # amount unchanged
    expected_gap = D("3") * (
        curve.discount_factor(holiday) - curve.discount_factor(date(2026, 7, 16))
    )
    got = (
        price_from_curve(bond, settle, curve).dirty_price
        - price_from_curve(bond, settle, curve, calendar=cal).dirty_price
    )
    assert abs(got - expected_gap) < D("1e-40") and got > 0


def test_valuation_date_must_equal_settlement() -> None:
    curve = _curve(
        [(d, "0.05") for d in FLAT_DATES], valuation=SETTLE - timedelta(days=1), day_count=THIRTY
    )
    with pytest.raises(CurveError):
        price_from_curve(_bond(), SETTLE, curve)


def test_no_remaining_cash_flows_raises_curve_error() -> None:
    bond = BondTermSheet(
        issue_date=date(2024, 12, 6),
        maturity_date=date(2026, 12, 6),
        face_value=D("100"),
        coupon_rate=D("0.05"),
        day_count=THIRTY,
        frequency=1,
        business_day_convention=BusinessDayConvention.PRECEDING,
    )  # maturity is a Sunday; Preceding pays on Friday 2026-12-04
    settle = date(2026, 12, 5)
    curve = _curve(
        [(date(2027, 12, 5), "0.05")], valuation=settle, extrapolation=Extrapolation.FLAT
    )
    with pytest.raises(CurveError):
        price_from_curve(bond, settle, curve)


def test_zero_coupon_bond_prices_off_the_curve() -> None:
    zero = BondTermSheet(
        issue_date=date(2025, 1, 10), maturity_date=date(2028, 1, 10), face_value=D("100"),
        coupon_rate=D("0"), day_count=ACT365, coupon_type=CouponType.ZERO, frequency=None,
        compounding_frequency=1,
    )  # fmt: skip
    settle = date(2025, 6, 2)
    curve = _curve(
        [(date(2028, 1, 10), "0.06")], valuation=settle, extrapolation=Extrapolation.FLAT
    )
    got = price_from_curve(zero, settle, curve)
    t = D((date(2028, 1, 10) - settle).days) / D(365)
    assert abs(got.dirty_price - D(100) * (D("-0.06") * t).exp()) < D("1e-40")
    assert got.accrued_interest == 0


def test_curve_pricing_ignores_caller_decimal_context() -> None:
    curve = _curve([(d, "0.0525") for d in FLAT_DATES], CurveInterpolation.LOG_LINEAR_DF, freq=2,
                   valuation=SETTLE, day_count=THIRTY)  # fmt: skip
    ref = price_from_curve(_bond(), SETTLE, curve, D("0.003"))
    with localcontext(Context(prec=5, rounding=ROUND_HALF_EVEN)):
        small = price_from_curve(_bond(), SETTLE, curve, D("0.003"))
    assert ref == small
    r = ref.rounded()
    assert r.dirty_price == ref.dirty_price.quantize(D("0.000001"))
    assert len(ref.dirty_price.as_tuple().digits) > 12  # full precision until the output boundary
