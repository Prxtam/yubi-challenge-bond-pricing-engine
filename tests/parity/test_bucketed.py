"""Bucketed batches must equal dense batches, preserve row order, and bound padding waste."""

from __future__ import annotations

import numpy as np
import pytest

from bondengine.engine.fast import (
    BucketedBatch,
    prepare_batch,
    prepare_bucketed,
    price_batch,
    risk_batch,
    yield_batch,
)
from bondengine.exceptions import NumericalError, ValidationError
from bondengine.synthetic import random_bond_cases

CASES = random_bond_cases(600, seed=7)
TS = [c.term_sheet for c in CASES]
SD = [c.settlement_date for c in CASES]
Y = np.array([float(c.yield_rate) for c in CASES])


@pytest.fixture(scope="module")
def dense():  # type: ignore[no-untyped-def]
    return prepare_batch(TS, SD)


@pytest.fixture(scope="module")
def bucketed() -> BucketedBatch:
    return prepare_bucketed(TS, SD)


def test_bucketed_matches_dense_in_original_order(dense, bucketed) -> None:  # type: ignore[no-untyped-def]
    a, b = price_batch(dense, Y), price_batch(bucketed, Y)
    assert np.allclose(a.dirty, b.dirty, rtol=1e-13, atol=1e-10)
    assert np.allclose(a.clean, b.clean, rtol=1e-13, atol=1e-10)
    ra, rb = risk_batch(dense, Y), risk_batch(bucketed, Y)
    assert np.allclose(ra.macaulay_duration, rb.macaulay_duration, rtol=1e-12)
    assert np.allclose(ra.dv01, rb.dv01, rtol=1e-12)
    ya = yield_batch(dense, a.clean)
    yb = yield_batch(bucketed, b.clean)
    assert np.allclose(ya.yield_rate, yb.yield_rate, atol=1e-10)
    assert bool(yb.converged.all())


def test_bucketing_bounds_padding_waste(bucketed: BucketedBatch, dense) -> None:  # type: ignore[no-untyped-def]
    assert bucketed.padded_cells < 2 * bucketed.real_cells + 4 * bucketed.size
    assert bucketed.nbytes < dense.cash_flows.nbytes  # smaller than one dense matrix
    assert sorted(i for idx in bucketed.indices for i in idx.tolist()) == list(range(len(CASES)))


def test_tiled_bucketed_preserves_order(bucketed: BucketedBatch) -> None:
    big = bucketed.tiled(3)
    assert big.size == 3 * bucketed.size
    base = price_batch(bucketed, Y).dirty
    tiled = price_batch(big, np.tile(Y, 3)).dirty
    assert np.array_equal(tiled, np.tile(base, 3))


def test_bucketed_input_validation_and_strict_solver(bucketed: BucketedBatch) -> None:
    with pytest.raises(ValidationError):
        price_batch(bucketed, Y[:-1])
    with pytest.raises(NumericalError):
        yield_batch(bucketed, np.full(bucketed.size, 1e300), price_type="dirty", strict=True)
