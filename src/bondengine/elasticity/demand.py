"""Price elasticity of demand: constant-elasticity estimation with bootstrap confidence.

Model (SPEC section 5, D-006, D-023..D-025):  ln Q = a + eps * ln P + noise.

* ``eps = d ln Q / d ln P`` is estimated by OLS on log-log data, with a seeded pairs
  bootstrap (percentile CI) for uncertainty.
* Guards: the result is ``"unreliable"`` unless N >= 10, >= 3 distinct prices, relative price
  spread > 0.1%, eps < 0 and the confidence interval excludes zero. When the data cannot
  identify eps at all, no number is returned; when a number exists but fails the sign/CI
  tests, it is reported but never turned into a recommendation.
* Recommendation: with constant elasticity, revenue ``R(P) = exp(a) * P^(1 + eps)`` is
  monotone in P, so the revenue-maximising price sits at a bound (floor if eps < -1, cap if
  eps > -1). With a unit cost c, profit ``(P - c) * Q(P)`` has the interior optimum
  ``P* = c * eps / (1 + eps)`` (Lerner markup) for eps < -1, clipped to [floor, cap].
* Link to bond maths: ``yield_shift_quantity_response`` composes a yield move with duration
  and convexity into a price move and then a quantity move.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bondengine.exceptions import ValidationError

F64 = NDArray[np.float64]

DEFAULT_SEED = 20261205
MIN_OBSERVATIONS = 10
MIN_DISTINCT_PRICES = 3
MIN_RELATIVE_SPREAD = 0.001
NEAR_UNIT_BAND = 0.1
DEFAULT_N_BOOTSTRAP = 2000
MIN_N_BOOTSTRAP = 100
MIN_VALID_BOOTSTRAP_FRACTION = 0.95

Number = float | int | Decimal


@dataclass(frozen=True, slots=True)
class ElasticityResult:
    """Outcome of an elasticity estimate. ``None`` means "not identifiable from this data"."""

    status: Literal["ok", "unreliable"]
    reasons: tuple[str, ...]
    n_obs: int
    n_distinct_prices: int
    elasticity: float | None
    intercept: float | None
    ci_low: float | None
    ci_high: float | None
    r_squared: float | None
    arc_elasticity: float | None
    near_unit_elastic: bool | None
    recommended_price: float | None
    recommendation: Literal["lower_price", "raise_price", "markup_price", "indifferent", "none"]
    confidence_level: float
    n_bootstrap: int
    seed: int


def _as_positive_array(values: Sequence[Number] | F64, name: str) -> F64:
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float, Decimal, np.floating, np.integer)):
            raise ValidationError(f"{name} must contain numbers, got {type(v).__name__}")
        f = float(v)
        if not math.isfinite(f) or f <= 0.0:
            raise ValidationError(f"{name} must be finite and strictly positive, got {v!r}")
        out.append(f)
    return np.array(out, dtype=np.float64)


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Midpoint (arc) elasticity between two (price, quantity) points."""
    if min(p1, q1, p2, q2) <= 0.0 or not all(math.isfinite(v) for v in (p1, q1, p2, q2)):
        raise ValidationError("prices and quantities must be finite and positive")
    if p1 == p2:
        raise ValidationError("arc elasticity needs two different prices")
    return ((q2 - q1) / ((q1 + q2) / 2.0)) / ((p2 - p1) / ((p1 + p2) / 2.0))


def yield_shift_quantity_response(
    elasticity: float, modified_duration: float, convexity: float, yield_shift: float
) -> tuple[float, float]:
    """Price and quantity ratios (new/old) after a parallel yield shift.

    dP/P = -D_mod * dy + 0.5 * C * dy^2 (second order); under constant elasticity the
    quantity ratio is (P1/P0)^eps. Returns ``(price_ratio, quantity_ratio)``.
    """
    ratio_p = 1.0 - modified_duration * yield_shift + 0.5 * convexity * yield_shift**2
    if not math.isfinite(ratio_p) or ratio_p <= 0.0:
        raise ValidationError("yield shift is too large for the second-order price approximation")
    return ratio_p, ratio_p**elasticity


def _unidentified(
    reasons: list[str], n: int, distinct: int, confidence: float, n_boot: int, seed: int
) -> ElasticityResult:
    return ElasticityResult(
        status="unreliable",
        reasons=tuple(reasons),
        n_obs=n,
        n_distinct_prices=distinct,
        elasticity=None,
        intercept=None,
        ci_low=None,
        ci_high=None,
        r_squared=None,
        arc_elasticity=None,
        near_unit_elastic=None,
        recommended_price=None,
        recommendation="none",
        confidence_level=confidence,
        n_bootstrap=n_boot,
        seed=seed,
    )


def estimate_elasticity(
    prices: Sequence[Number] | F64,
    quantities: Sequence[Number] | F64,
    *,
    floor: float | None = None,
    cap: float | None = None,
    unit_cost: float | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> ElasticityResult:
    """Estimate constant price elasticity of demand from (price, quantity) observations."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int):
        raise ValidationError("n_bootstrap must be an int")
    if n_bootstrap < MIN_N_BOOTSTRAP:
        raise ValidationError(f"n_bootstrap must be >= {MIN_N_BOOTSTRAP}, got {n_bootstrap}")
    if not 0.0 < confidence < 1.0:
        raise ValidationError(f"confidence must be in (0, 1), got {confidence}")
    for name, v in (("floor", floor), ("cap", cap), ("unit_cost", unit_cost)):
        if v is not None and (not math.isfinite(v) or v <= 0.0):
            raise ValidationError(f"{name} must be finite and positive, got {v}")
    if floor is not None and cap is not None and floor > cap:
        raise ValidationError(f"floor ({floor}) must not exceed cap ({cap})")

    p = _as_positive_array(prices, "prices")
    q = _as_positive_array(quantities, "quantities")
    if p.shape != q.shape:
        raise ValidationError(f"prices ({p.size}) and quantities ({q.size}) differ in length")
    n = int(p.size)
    distinct = int(np.unique(np.round(p, 6)).size)

    reasons: list[str] = []
    if n < MIN_OBSERVATIONS:
        reasons.append("too_few_observations")
    if distinct < MIN_DISTINCT_PRICES:
        reasons.append("too_few_distinct_prices")
    if n and (p.max() - p.min()) / float(np.median(p)) <= MIN_RELATIVE_SPREAD:
        reasons.append("insufficient_price_variation")
    if reasons:
        return _unidentified(reasons, n, distinct, confidence, n_bootstrap, seed)

    x, y = np.log(p), np.log(q)
    sxx = float(((x - x.mean()) ** 2).sum())
    eps = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    a = float(y.mean() - eps * x.mean())
    sse = float(((y - (a + eps * x)) ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = None if sst == 0.0 else 1.0 - sse / sst

    # seeded pairs bootstrap of the slope (vectorised), percentile interval
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    bx, by = x[idx], y[idx]
    dx = bx - bx.mean(axis=1, keepdims=True)
    bsxx = (dx**2).sum(axis=1)
    valid = bsxx > 0.0
    ci_low: float | None = None
    ci_high: float | None = None
    if float(valid.mean()) >= MIN_VALID_BOOTSTRAP_FRACTION:
        slopes = (dx * (by - by.mean(axis=1, keepdims=True))).sum(axis=1)[valid] / bsxx[valid]
        tail = 100.0 * (1.0 - confidence) / 2.0
        lo, hi = np.percentile(slopes, [tail, 100.0 - tail])
        ci_low, ci_high = float(lo), float(hi)
    else:
        reasons.append("bootstrap_degenerate")

    if eps >= 0.0:
        reasons.append("non_negative_elasticity")
    if ci_high is not None and ci_high >= 0.0:
        reasons.append("ci_includes_zero")

    order = np.argsort(p, kind="stable")
    half = n // 2
    lower, upper = order[:half], order[n - half :]
    p1, q1 = float(p[lower].mean()), float(q[lower].mean())
    p2, q2 = float(p[upper].mean()), float(q[upper].mean())
    arc = arc_elasticity(p1, q1, p2, q2) if p1 != p2 else None

    near_unit: bool | None = None
    if ci_low is not None and ci_high is not None:
        near_unit = (ci_low <= -1.0 <= ci_high) or abs(eps + 1.0) <= NEAR_UNIT_BAND

    lo_p = float(p.min()) if floor is None else floor
    hi_p = float(p.max()) if cap is None else cap
    price: float | None = None
    rec: Literal["lower_price", "raise_price", "markup_price", "indifferent", "none"] = "none"
    if not reasons:
        if unit_cost is None:
            if near_unit:
                rec = "indifferent"
            elif eps < -1.0:
                price, rec = lo_p, "lower_price"
            else:
                price, rec = hi_p, "raise_price"
        elif eps >= -1.0:
            price, rec = hi_p, "raise_price"
        else:
            star = unit_cost * eps / (1.0 + eps)
            price = min(max(star, lo_p), hi_p)
            rec = (
                "markup_price"
                if lo_p < price < hi_p
                else ("raise_price" if price == hi_p else "lower_price")
            )

    return ElasticityResult(
        status="unreliable" if reasons else "ok",
        reasons=tuple(reasons),
        n_obs=n,
        n_distinct_prices=distinct,
        elasticity=eps,
        intercept=a,
        ci_low=ci_low,
        ci_high=ci_high,
        r_squared=r2,
        arc_elasticity=arc,
        near_unit_elastic=near_unit,
        recommended_price=price,
        recommendation=rec,
        confidence_level=confidence,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
