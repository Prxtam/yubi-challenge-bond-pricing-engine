"""Vectorized float64 NumPy pricing engine (M4, I10).

Design (see docs/DECISIONS.md D-019..D-021):

* **Prepare once, price many times.** Schedule generation, accrued interest and the
  fractional period `w` are computed by the exact Decimal engine (`prepare_bond_pricing`)
  and frozen into dense, read-only float64 arrays. Re-pricing as market yields move then
  touches only NumPy.
* **Padded matrix layout.** Cash flows are an (N, K) matrix, zero padded, with `n_flows`
  marking each row's real length. Discount factors are `exp(-(w + k) * log1p(y / f))`, which
  is more accurate than `(1 + y/f) ** e` and avoids per-bond Python loops.
* **Bounded memory.** Every public kernel processes the batch in row chunks (default 65,536
  bonds), so peak temporary memory is O(chunk * K) regardless of N. Rows are independent, so
  chunking never changes a result (tested bit-for-bit).
* **Yield solver.** Safeguarded Newton in u = ln(1 + y/f) on ln P(u) - ln(target), with a
  per-bond bracket and bisection fallback (the vector analogue of D-014). Bonds whose target
  is unreachable are *flagged* (`converged=False`, NaN yield) rather than guessed.

Accuracy contract: absolute price difference to the Decimal reference <= 1e-8 per 100 face
(verified by tests/parity).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields
from datetime import date
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from bondengine.conventions.calendar import HolidayCalendar
from bondengine.engine.reference import PreparedBondPricing, prepare_bond_pricing
from bondengine.exceptions import NumericalError, ValidationError
from bondengine.models.termsheet import BondTermSheet

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

DEFAULT_CHUNK_SIZE = 65_536
_ONE_BP = 1e-4


def _frozen(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True, slots=True, eq=False)
class PreparedBatch:
    """Dense, read-only arrays describing N bonds at their settlement dates."""

    cash_flows: F64  # (N, K) zero padded
    n_flows: I64  # (N,)
    w: F64  # fractional first period, in coupon periods (zero coupons: f * T)
    frequency: F64  # (N,) compounding/coupon frequency
    accrued: F64  # (N,) accrued interest
    face: F64  # (N,)

    @property
    def size(self) -> int:
        return int(self.n_flows.shape[0])

    @classmethod
    def from_prepared(
        cls, prepared: Sequence[PreparedBondPricing], faces: Sequence[float]
    ) -> PreparedBatch:
        n = len(prepared)
        k = max((len(p.cash_flows) for p in prepared), default=1)
        cash = np.zeros((n, k), dtype=np.float64)
        counts = np.zeros(n, dtype=np.int64)
        for i, p in enumerate(prepared):
            m = len(p.cash_flows)
            cash[i, :m] = [float(x) for x in p.cash_flows]
            counts[i] = m
        return cls(
            cash_flows=_frozen(cash),
            n_flows=_frozen(counts),
            w=_frozen(np.array([float(p.fractional_period) for p in prepared], dtype=np.float64)),
            frequency=_frozen(np.array([float(p.frequency) for p in prepared], dtype=np.float64)),
            accrued=_frozen(
                np.array([float(p.accrued_interest) for p in prepared], dtype=np.float64)
            ),
            face=_frozen(np.array(faces, dtype=np.float64)),
        )

    def slice(self, lo: int, hi: int) -> PreparedBatch:
        """Row slice (views, no copies)."""
        return PreparedBatch(
            self.cash_flows[lo:hi],
            self.n_flows[lo:hi],
            self.w[lo:hi],
            self.frequency[lo:hi],
            self.accrued[lo:hi],
            self.face[lo:hi],
        )

    def tiled(self, reps: int) -> PreparedBatch:
        """Repeat the whole batch `reps` times (used to build very large benchmark batches)."""
        if reps < 1:
            raise ValidationError(f"reps must be >= 1, got {reps}")
        return PreparedBatch(
            _frozen(np.tile(self.cash_flows, (reps, 1))),
            _frozen(np.tile(self.n_flows, reps)),
            _frozen(np.tile(self.w, reps)),
            _frozen(np.tile(self.frequency, reps)),
            _frozen(np.tile(self.accrued, reps)),
            _frozen(np.tile(self.face, reps)),
        )


@dataclass(frozen=True, slots=True)
class BatchPriceResult:
    dirty: F64
    clean: F64
    accrued: F64


@dataclass(frozen=True, slots=True)
class BatchRiskResult:
    dirty: F64
    macaulay_duration: F64  # years
    modified_duration: F64  # years
    convexity: F64  # years^2
    dv01: F64  # price change per +1bp, in face-value units


@dataclass(frozen=True, slots=True)
class BatchYieldResult:
    yield_rate: F64  # NaN where not converged
    iterations: I64
    converged: NDArray[np.bool_]


def prepare_batch(
    term_sheets: Sequence[BondTermSheet],
    settlement_dates: Sequence[date],
    calendar: HolidayCalendar | None = None,
) -> PreparedBatch:
    """Prepare N bonds with the exact engine and freeze them into arrays."""
    if len(term_sheets) != len(settlement_dates):
        raise ValidationError(
            f"term_sheets ({len(term_sheets)}) and settlement_dates "
            f"({len(settlement_dates)}) must have equal length"
        )
    prepared = [
        prepare_bond_pricing(ts, s, calendar)
        for ts, s in zip(term_sheets, settlement_dates, strict=True)
    ]
    return PreparedBatch.from_prepared(prepared, [float(ts.face_value) for ts in term_sheets])


def _chunks(n: int, chunk_size: int) -> Iterator[tuple[int, int]]:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValidationError(f"chunk_size must be a positive int, got {chunk_size!r}")
    for lo in range(0, n, chunk_size):
        yield lo, min(lo + chunk_size, n)


def _check_yields(batch: PreparedBatch, y: F64) -> F64:
    arr = np.asarray(y, dtype=np.float64)
    if arr.shape != (batch.size,):
        raise ValidationError(f"yields must have shape ({batch.size},), got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValidationError("yields must be finite")
    if not bool(np.all(1.0 + arr / batch.frequency > 0.0)):
        raise ValidationError("every yield must satisfy 1 + y/f > 0")
    return arr


def _terms(b: PreparedBatch, y: F64) -> tuple[F64, F64]:
    """Return (pv, e): per-flow present values and exponents (in periods), both (N, K)."""
    k_idx = np.arange(b.cash_flows.shape[1])
    e = b.w[:, None] + k_idx[None, :].astype(np.float64)
    mask = k_idx[None, :] < b.n_flows[:, None]
    log_g = np.log1p(y / b.frequency)
    with np.errstate(over="ignore", invalid="ignore"):
        pv = np.where(mask, b.cash_flows * np.exp(-e * log_g[:, None]), 0.0)
    return pv, e


def _price_dense(batch: PreparedBatch, yields: F64, chunk_size: int) -> BatchPriceResult:
    """Dirty/clean price for each bond at its own yield (nominal, compounded at f)."""
    y = _check_yields(batch, yields)
    dirty = np.empty(batch.size, dtype=np.float64)
    for lo, hi in _chunks(batch.size, chunk_size):
        pv, _ = _terms(batch.slice(lo, hi), y[lo:hi])
        dirty[lo:hi] = pv.sum(axis=1)
    return BatchPriceResult(dirty=dirty, clean=dirty - batch.accrued, accrued=batch.accrued.copy())


def _risk_dense(batch: PreparedBatch, yields: F64, chunk_size: int) -> BatchRiskResult:
    """Macaulay/modified duration, convexity and DV01 (same formulas as engine/risk.py)."""
    y = _check_yields(batch, yields)
    n = batch.size
    out = {k: np.empty(n, dtype=np.float64) for k in ("p", "mac", "mod", "cx", "dv")}
    for lo, hi in _chunks(n, chunk_size):
        sub = batch.slice(lo, hi)
        pv, e = _terms(sub, y[lo:hi])
        f = sub.frequency
        g = 1.0 + y[lo:hi] / f
        p = pv.sum(axis=1)
        mac = ((e / f[:, None]) * pv).sum(axis=1) / p
        dp_dy = -(e * pv).sum(axis=1) / (g * f)
        d2 = (e * (e + 1.0) * pv).sum(axis=1) / (g * g * f * f)
        out["p"][lo:hi], out["mac"][lo:hi], out["mod"][lo:hi] = p, mac, mac / g
        out["cx"][lo:hi], out["dv"][lo:hi] = d2 / p, -dp_dy * _ONE_BP
    return BatchRiskResult(out["p"], out["mac"], out["mod"], out["cx"], out["dv"])


def _solve_chunk(
    sub: PreparedBatch, target: F64, tol: float, max_iter: int
) -> tuple[F64, I64, NDArray[np.bool_]]:
    n = sub.size
    k_idx = np.arange(sub.cash_flows.shape[1])
    e = sub.w[:, None] + k_idx[None, :].astype(np.float64)
    mask = k_idx[None, :] < sub.n_flows[:, None]
    e_max = np.maximum(sub.w + (sub.n_flows - 1), 1.0)
    lo = -np.minimum(3.0, 600.0 / e_max)
    hi = np.minimum(12.0, 600.0 / e_max)
    ln_t = np.log(target)

    def objective(u: F64, rows: np.ndarray) -> tuple[F64, F64]:
        er = e[rows]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            pv = np.where(mask[rows], sub.cash_flows[rows] * np.exp(-er * u[:, None]), 0.0)
            p = pv.sum(axis=1)
            dln = -(er * pv).sum(axis=1) / p
            return np.log(p) - ln_t[rows], dln

    all_rows = np.arange(n)
    h_lo, _ = objective(lo, all_rows)
    h_hi, _ = objective(hi, all_rows)
    bracketed = (h_lo > 0.0) & (h_hi < 0.0)  # price decreases in u
    u = np.clip(np.log1p(0.05 / sub.frequency), lo, hi)
    iters = np.zeros(n, dtype=np.int64)
    done = ~bracketed
    ok = np.zeros(n, dtype=bool)
    for _ in range(max_iter):
        rows = np.flatnonzero(~done)
        if rows.size == 0:
            break
        h, dln = objective(u[rows], rows)
        iters[rows] += 1
        hit = np.abs(h) < tol
        # tighten the bracket (h > 0 means price too high, so the root lies at larger u)
        pos = h > 0.0
        lo[rows] = np.where(pos, u[rows], lo[rows])
        hi[rows] = np.where(pos, hi[rows], u[rows])
        with np.errstate(invalid="ignore", divide="ignore"):
            newton = u[rows] - h / dln
        bad = ~np.isfinite(newton) | (newton <= lo[rows]) | (newton >= hi[rows])
        u_next = np.where(bad, 0.5 * (lo[rows] + hi[rows]), newton)
        collapsed = (hi[rows] - lo[rows]) < 1e-15
        finished = hit | collapsed
        ok[rows[finished]] = True
        done[rows[finished]] = True
        u[rows] = np.where(finished, u[rows], u_next)
    ok &= bracketed
    y = np.where(ok, sub.frequency * np.expm1(u), np.nan)
    return y, iters, ok


def _yield_dense(
    batch: PreparedBatch,
    target_prices: F64,
    price_type: str,
    tol: float,
    max_iter: int,
    chunk_size: int,
) -> BatchYieldResult:
    tgt = np.asarray(target_prices, dtype=np.float64)
    if tgt.shape != (batch.size,):
        raise ValidationError(f"target_prices must have shape ({batch.size},), got {tgt.shape}")
    if price_type not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")
    dirty_t = tgt + batch.accrued if price_type == "clean" else tgt.copy()
    if not bool(np.all(np.isfinite(dirty_t) & (dirty_t > 0.0))):
        raise ValidationError("target prices must be finite and the dirty price positive")
    y = np.empty(batch.size, dtype=np.float64)
    iters = np.empty(batch.size, dtype=np.int64)
    conv = np.empty(batch.size, dtype=bool)
    for lo, hi in _chunks(batch.size, chunk_size):
        y[lo:hi], iters[lo:hi], conv[lo:hi] = _solve_chunk(
            batch.slice(lo, hi), dirty_t[lo:hi], tol, max_iter
        )
    return BatchYieldResult(yield_rate=y, iterations=iters, converged=conv)


def _bucket_cap(n_flows: int) -> int:
    cap = 4
    while cap < n_flows:
        cap *= 2
    return cap


@dataclass(frozen=True, slots=True, eq=False)
class BucketedBatch:
    """Bonds grouped into power-of-two cash-flow-count buckets (D-020).

    A single dense (N, K) matrix is sized by the *longest* bond: one 30-year monthly bond
    (360 flows) would force every row to carry 360 columns. Bucketing bounds padding waste
    below 2x per bucket. Results are scattered back to the caller's original order.
    """

    buckets: tuple[PreparedBatch, ...]
    indices: tuple[I64, ...]  # original row positions of each bucket
    size: int

    @classmethod
    def from_prepared(
        cls, prepared: Sequence[PreparedBondPricing], faces: Sequence[float]
    ) -> BucketedBatch:
        groups: dict[int, list[int]] = {}
        for i, p in enumerate(prepared):
            groups.setdefault(_bucket_cap(len(p.cash_flows)), []).append(i)
        buckets: list[PreparedBatch] = []
        indices: list[I64] = []
        for cap in sorted(groups):
            idx = groups[cap]
            buckets.append(
                PreparedBatch.from_prepared([prepared[i] for i in idx], [faces[i] for i in idx])
            )
            indices.append(_frozen(np.array(idx, dtype=np.int64)))
        return cls(tuple(buckets), tuple(indices), len(prepared))

    def tiled(self, reps: int) -> BucketedBatch:
        """Repeat the portfolio `reps` times (original order: copy 0, then copy 1, ...)."""
        if reps < 1:
            raise ValidationError(f"reps must be >= 1, got {reps}")
        return BucketedBatch(
            tuple(b.tiled(reps) for b in self.buckets),
            tuple(
                _frozen(np.concatenate([idx + r * self.size for r in range(reps)]))
                for idx in self.indices
            ),
            self.size * reps,
        )

    @property
    def padded_cells(self) -> int:
        return sum(int(b.cash_flows.size) for b in self.buckets)

    @property
    def real_cells(self) -> int:
        return sum(int(b.n_flows.sum()) for b in self.buckets)

    @property
    def nbytes(self) -> int:
        return sum(
            a.nbytes
            for b in self.buckets
            for a in (b.cash_flows, b.n_flows, b.w, b.frequency, b.accrued, b.face)
        )


Batch = PreparedBatch | BucketedBatch


def prepare_bucketed(
    term_sheets: Sequence[BondTermSheet],
    settlement_dates: Sequence[date],
    calendar: HolidayCalendar | None = None,
) -> BucketedBatch:
    """Like `prepare_batch`, but grouped into length buckets for large heterogeneous books."""
    if len(term_sheets) != len(settlement_dates):
        raise ValidationError(
            f"term_sheets ({len(term_sheets)}) and settlement_dates "
            f"({len(settlement_dates)}) must have equal length"
        )
    prepared = [
        prepare_bond_pricing(ts, s, calendar)
        for ts, s in zip(term_sheets, settlement_dates, strict=True)
    ]
    return BucketedBatch.from_prepared(prepared, [float(ts.face_value) for ts in term_sheets])


def _assemble[T](result_type: type[T], parts: Sequence[Any], bb: BucketedBatch) -> T:
    """Scatter per-bucket result arrays back into the caller's original row order."""
    out: dict[str, np.ndarray] = {}
    for f in fields(result_type):  # type: ignore[arg-type]
        first = getattr(parts[0], f.name) if parts else np.empty(0)
        arr = np.empty(bb.size, dtype=first.dtype)
        for part, idx in zip(parts, bb.indices, strict=True):
            arr[idx] = getattr(part, f.name)
        out[f.name] = arr
    return result_type(**out)


def _bucket_inputs(bb: BucketedBatch, arr: F64, name: str) -> list[F64]:
    a = np.asarray(arr, dtype=np.float64)
    if a.shape != (bb.size,):
        raise ValidationError(f"{name} must have shape ({bb.size},), got {a.shape}")
    return [a[idx] for idx in bb.indices]


def price_batch(
    batch: Batch, yields: F64, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> BatchPriceResult:
    """Dirty/clean price for each bond at its own yield (nominal, compounded at f)."""
    if isinstance(batch, PreparedBatch):
        return _price_dense(batch, yields, chunk_size)
    ys = _bucket_inputs(batch, yields, "yields")
    parts = [_price_dense(b, y, chunk_size) for b, y in zip(batch.buckets, ys, strict=True)]
    return _assemble(BatchPriceResult, parts, batch)


def risk_batch(batch: Batch, yields: F64, chunk_size: int = DEFAULT_CHUNK_SIZE) -> BatchRiskResult:
    """Macaulay/modified duration, convexity and DV01 (same formulas as engine/risk.py)."""
    if isinstance(batch, PreparedBatch):
        return _risk_dense(batch, yields, chunk_size)
    ys = _bucket_inputs(batch, yields, "yields")
    parts = [_risk_dense(b, y, chunk_size) for b, y in zip(batch.buckets, ys, strict=True)]
    return _assemble(BatchRiskResult, parts, batch)


def yield_batch(
    batch: Batch,
    target_prices: F64,
    price_type: Literal["clean", "dirty"] = "clean",
    tol: float = 1e-13,
    max_iter: int = 200,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    strict: bool = False,
) -> BatchYieldResult:
    """Solve each bond's yield from its price. Unreachable targets are flagged, not guessed.

    With `strict=True` a `NumericalError` is raised if any bond fails to converge.
    """
    if isinstance(batch, PreparedBatch):
        res = _yield_dense(batch, target_prices, price_type, tol, max_iter, chunk_size)
    else:
        ts = _bucket_inputs(batch, target_prices, "target_prices")
        parts = [
            _yield_dense(b, t, price_type, tol, max_iter, chunk_size)
            for b, t in zip(batch.buckets, ts, strict=True)
        ]
        res = _assemble(BatchYieldResult, parts, batch)
    if strict and not bool(res.converged.all()):
        failed = int((~res.converged).sum())
        raise NumericalError(f"{failed} of {res.converged.shape[0]} bonds failed to converge")
    return res
