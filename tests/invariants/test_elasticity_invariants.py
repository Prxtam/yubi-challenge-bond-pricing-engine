"""I13 elasticity invariants (M5, D-006, SPEC section 5).

Model: ln Q = a + eps * ln P + noise. Checks: recovery of a known eps, calibrated bootstrap
coverage, scale invariance, reliability guards, recommendation logic, and the composition
with bond duration/convexity.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondengine.conventions.daycount import DayCountConvention
from bondengine.elasticity.demand import (
    ElasticityResult,
    arc_elasticity,
    estimate_elasticity,
    yield_shift_quantity_response,
)
from bondengine.elasticity.synthetic_demand import synthetic_demand
from bondengine.engine.reference import price_from_yield
from bondengine.engine.risk import risk_from_yield
from bondengine.exceptions import ValidationError
from bondengine.models.termsheet import BondTermSheet

D = Decimal


def _fit(eps: float, n: int = 60, seed: int = 1, sigma: float = 0.15) -> ElasticityResult:
    p, q = synthetic_demand(n, eps, seed=seed, noise_sigma=sigma)
    return estimate_elasticity(p, q, seed=seed)


# ---------------------------------------------------------------- recovery and calibration
@pytest.mark.parametrize("true_eps", [-3.0, -1.5, -0.7, -0.3])
def test_recovers_known_elasticity_and_ci_contains_truth(true_eps: float) -> None:
    r = _fit(true_eps, n=200, sigma=0.1)
    assert r.status == "ok"
    assert r.elasticity is not None and abs(r.elasticity - true_eps) < 0.15
    assert r.ci_low is not None and r.ci_high is not None
    assert r.ci_low < true_eps < r.ci_high
    assert r.r_squared is not None and 0.0 <= r.r_squared <= 1.0


def test_bootstrap_ci_coverage_is_approximately_nominal() -> None:
    """Across many seeds the 95% CI should contain the true elasticity ~95% of the time."""
    true_eps, hits, trials = -1.5, 0, 300
    for seed in range(trials):
        p, q = synthetic_demand(40, true_eps, seed=1000 + seed, noise_sigma=0.2)
        r = estimate_elasticity(p, q, seed=seed, n_bootstrap=400)
        assert r.ci_low is not None and r.ci_high is not None
        hits += int(r.ci_low <= true_eps <= r.ci_high)
    coverage = hits / trials
    assert 0.90 <= coverage <= 0.99, coverage


def test_estimator_is_unbiased_on_average() -> None:
    ests = [_fit(-1.2, n=50, seed=s).elasticity for s in range(200)]
    assert abs(float(np.mean([e for e in ests if e is not None])) - (-1.2)) < 0.03


# ---------------------------------------------------------------- invariances
def test_invariant_to_quantity_and_price_scaling() -> None:
    p, q = synthetic_demand(50, -1.8, seed=5)
    base = estimate_elasticity(p, q, seed=9)
    scaled_q = estimate_elasticity(p, q * 1000.0, seed=9)
    scaled_p = estimate_elasticity(p * 37.0, q, seed=9)
    for other in (scaled_q, scaled_p):
        assert base.elasticity is not None and other.elasticity is not None
        assert abs(base.elasticity - other.elasticity) < 1e-9
        assert base.ci_low is not None and other.ci_low is not None
        assert abs(base.ci_low - other.ci_low) < 1e-9
        assert abs((base.ci_high or 0) - (other.ci_high or 0)) < 1e-9
    assert scaled_q.intercept is not None and base.intercept is not None
    assert abs(scaled_q.intercept - (base.intercept + np.log(1000.0))) < 1e-9


def test_deterministic_given_seed_and_order_invariant() -> None:
    p, q = synthetic_demand(50, -1.4, seed=3)
    a = estimate_elasticity(p, q, seed=11)
    b = estimate_elasticity(p, q, seed=11)
    assert a == b
    perm = np.random.default_rng(0).permutation(len(p))
    c = estimate_elasticity(p[perm], q[perm], seed=11)
    assert c.elasticity is not None and a.elasticity is not None
    assert abs(c.elasticity - a.elasticity) < 1e-12  # point estimate is order independent
    assert estimate_elasticity(p, q, seed=12).ci_low != a.ci_low  # seed actually matters


def test_accepts_decimal_and_int_inputs() -> None:
    p, q = synthetic_demand(30, -1.1, seed=2)
    exact = estimate_elasticity([D(repr(float(x))) for x in p], [int(v) + 1 for v in q], seed=1)
    assert exact.elasticity is not None


# ---------------------------------------------------------------- reliability guards (D-006)
def test_too_few_observations_is_unreliable_without_a_number() -> None:
    p, q = synthetic_demand(9, -1.5, seed=1)
    r = estimate_elasticity(p, q)
    assert r.status == "unreliable" and "too_few_observations" in r.reasons
    assert r.elasticity is None and r.recommended_price is None


def test_no_price_variation_is_flagged_not_computed() -> None:
    r = estimate_elasticity([100.0] * 20, list(np.linspace(900, 1100, 20)))
    assert r.status == "unreliable"
    assert {"too_few_distinct_prices", "insufficient_price_variation"} <= set(r.reasons)
    assert r.elasticity is None


def test_two_price_levels_only_is_unreliable() -> None:
    p = [100.0, 101.0] * 10
    q = [1000.0, 900.0] * 10
    r = estimate_elasticity(p, q)
    assert r.status == "unreliable" and "too_few_distinct_prices" in r.reasons


def test_tiny_relative_price_spread_is_unreliable() -> None:
    p = 100.0 + np.array([0.0, 0.0001, 0.0002, 0.0003] * 5)  # spread 0.03%
    q = np.linspace(900.0, 1100.0, 20)
    r = estimate_elasticity(p, q)
    assert "insufficient_price_variation" in r.reasons and r.status == "unreliable"


def test_upward_sloping_demand_is_flagged_and_gets_no_recommendation() -> None:
    r = _fit(+0.8, n=80, sigma=0.05)
    assert r.status == "unreliable" and "non_negative_elasticity" in r.reasons
    assert r.elasticity is not None and r.elasticity > 0
    assert r.recommended_price is None and r.recommendation == "none"


def test_ci_spanning_zero_is_flagged() -> None:
    rng = np.random.default_rng(4)
    p = 100.0 * np.exp(rng.uniform(-0.05, 0.05, 30))
    q = 1000.0 * np.exp(rng.normal(0.0, 0.5, 30))  # pure noise, no price dependence
    r = estimate_elasticity(p, q, seed=1)
    assert r.status == "unreliable"
    assert {"ci_includes_zero", "non_negative_elasticity"} & set(r.reasons)


def test_near_unit_elastic_flag_and_indifference() -> None:
    r = _fit(-1.0, n=120, sigma=0.05)
    assert r.near_unit_elastic is True
    assert r.recommendation == "indifferent" and r.recommended_price is None
    far = _fit(-2.5, n=120, sigma=0.05)
    assert far.near_unit_elastic is False


# ---------------------------------------------------------------- recommendation logic
def test_revenue_logic_elastic_demand_lowers_inelastic_raises() -> None:
    p, q = synthetic_demand(100, -2.5, seed=8, noise_sigma=0.05)
    r = estimate_elasticity(p, q, floor=90.0, cap=110.0)
    assert r.recommendation == "lower_price" and r.recommended_price == 90.0
    p, q = synthetic_demand(100, -0.4, seed=8, noise_sigma=0.05)
    r = estimate_elasticity(p, q, floor=90.0, cap=110.0)
    assert r.recommendation == "raise_price" and r.recommended_price == 110.0


def test_profit_maximising_markup_matches_lerner_rule_and_beats_neighbours() -> None:
    p, q = synthetic_demand(300, -2.0, seed=12, noise_sigma=0.03)
    r = estimate_elasticity(p, q, floor=1.0, cap=1000.0, unit_cost=40.0)
    assert r.elasticity is not None and r.recommended_price is not None
    assert r.recommended_price == pytest.approx(40.0 * r.elasticity / (1 + r.elasticity), rel=1e-12)
    a, e = r.intercept or 0.0, r.elasticity

    def profit(price: float) -> float:
        return (price - 40.0) * np.exp(a) * price**e

    best = r.recommended_price
    assert profit(best) > profit(best * 1.05) and profit(best) > profit(best * 0.95)


def test_profit_price_is_clipped_to_bounds_and_inelastic_goes_to_cap() -> None:
    p, q = synthetic_demand(300, -2.0, seed=12, noise_sigma=0.03)
    r = estimate_elasticity(p, q, floor=1.0, cap=60.0, unit_cost=40.0)
    assert r.recommended_price == 60.0
    p, q = synthetic_demand(300, -0.5, seed=12, noise_sigma=0.03)
    r = estimate_elasticity(p, q, floor=1.0, cap=500.0, unit_cost=40.0)
    assert r.recommended_price == 500.0 and r.recommendation == "raise_price"


def test_arc_elasticity_midpoint_formula() -> None:
    assert arc_elasticity(100.0, 1000.0, 110.0, 900.0) == pytest.approx(
        ((900 - 1000) / 950) / ((110 - 100) / 105)
    )
    with pytest.raises(ValidationError):
        arc_elasticity(100.0, 1000.0, 100.0, 900.0)  # no price change


# ---------------------------------------------------------------- input validation
@pytest.mark.parametrize(
    ("prices", "quantities"),
    [
        ([1.0] * 12, [1.0] * 11),  # length mismatch
        ([0.0] + [1.0] * 11, [1.0] * 12),  # non-positive price
        ([1.0] * 12, [-1.0] + [1.0] * 11),  # non-positive quantity
        ([float("nan")] + [1.0] * 11, [1.0] * 12),
        ([1.0] * 11 + [float("inf")], [1.0] * 12),
    ],
)
def test_invalid_inputs_raise_typed_errors(prices: list[float], quantities: list[float]) -> None:
    with pytest.raises(ValidationError):
        estimate_elasticity(prices, quantities)


def test_invalid_options_raise() -> None:
    p, q = synthetic_demand(30, -1.5, seed=1)
    for kwargs in (
        {"floor": 10.0, "cap": 5.0},
        {"floor": -1.0},
        {"unit_cost": 0.0},
        {"n_bootstrap": 10},
        {"confidence": 1.5},
    ):
        with pytest.raises(ValidationError):
            estimate_elasticity(p, q, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------- link to bond math
def test_yield_shift_quantity_response_matches_exact_repricing() -> None:
    """Demand response to a yield shift composes with duration and convexity."""
    ts = BondTermSheet(
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        face_value=D("100"),
        coupon_rate=D("0.07"),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
    )
    settle, y0, dy = date(2026, 6, 10), D("0.08"), D("0.001")
    risk = risk_from_yield(ts, settle, y0)
    p0 = price_from_yield(ts, settle, y0).dirty_price
    p1 = price_from_yield(ts, settle, y0 + dy).dirty_price
    eps = -1.7
    ratio_p, ratio_q = yield_shift_quantity_response(
        eps, float(risk.modified_duration), float(risk.convexity), float(dy)
    )
    assert ratio_p == pytest.approx(float(p1 / p0), rel=1e-6)  # 2nd-order price move
    assert ratio_q == pytest.approx(float(p1 / p0) ** eps, rel=1e-5)
    assert ratio_p < 1.0 and ratio_q > 1.0  # yields up -> price down -> more quantity demanded
