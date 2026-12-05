"""Seeded synthetic (price, quantity) data with a known constant elasticity."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from bondengine.exceptions import ValidationError


def synthetic_demand(
    n: int,
    true_elasticity: float,
    seed: int = 0,
    noise_sigma: float = 0.15,
    base_price: float = 100.0,
    base_quantity: float = 1000.0,
    log_price_halfwidth: float = 0.10,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw P = base * exp(U(-h, h)) and Q = base_q * (P/base)^eps * exp(N(0, sigma))."""
    if n < 1:
        raise ValidationError(f"n must be >= 1, got {n}")
    rng = np.random.default_rng(seed)
    prices = base_price * np.exp(rng.uniform(-log_price_halfwidth, log_price_halfwidth, n))
    noise = rng.normal(0.0, noise_sigma, n)
    quantities = base_quantity * (prices / base_price) ** true_elasticity * np.exp(noise)
    return prices, quantities
