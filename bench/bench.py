"""Benchmarks for the Decimal reference engine and the vectorized NumPy engine.

Run:  PYTHONPATH=src python bench/bench.py [--quick] [--out bench/results.json]

Everything is seeded; the environment (CPU, RAM, Python, NumPy) is printed with the numbers.
Large batches are built by *tiling* a base portfolio of distinct, validated bonds (pricing
cost does not depend on duplicated rows); this is stated in the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from statistics import median

import numpy as np

from bondengine.conventions.schedule import clear_schedule_cache
from bondengine.engine.fast import (
    BucketedBatch,
    PreparedBatch,
    price_batch,
    risk_batch,
    yield_batch,
)
from bondengine.engine.reference import prepare_bond_pricing, price_prepared_and_derivative
from bondengine.synthetic import DEFAULT_SEED, random_bond_cases

try:  # not available on Windows
    import resource
except ImportError:  # pragma: no cover
    resource = None  # type: ignore[assignment]


def _environment() -> dict[str, object]:
    cpu = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        ram_gb = None
    return {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "ram_gb": None if ram_gb is None else round(ram_gb, 1),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "seed": DEFAULT_SEED,
    }


def _time(fn, repeat: int = 5) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    fn()  # warm-up
    runs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t0)
    return median(runs), min(runs)


def _pcts(samples_us: list[float]) -> dict[str, float]:
    a = np.array(samples_us)
    return {f"p{q}": round(float(np.percentile(a, q)), 2) for q in (50, 95, 99)}


def run(quick: bool) -> dict[str, object]:
    n_base = 1_000 if quick else 5_000
    sizes = [n_base, 100_000] if quick else [n_base, 100_000, 1_000_000]
    out: dict[str, object] = {"environment": _environment(), "quick_mode": quick}

    t0 = time.perf_counter()
    cases = random_bond_cases(n_base)
    out["generate_validate_cases_s"] = round(time.perf_counter() - t0, 2)

    clear_schedule_cache()
    t0 = time.perf_counter()
    prepared = [prepare_bond_pricing(c.term_sheet, c.settlement_date) for c in cases]
    prep_s = time.perf_counter() - t0
    out["prepare_exact_engine"] = {
        "bonds": n_base,
        "bonds_per_s": round(n_base / prep_s),
        "us_per_bond": round(prep_s / n_base * 1e6, 1),
        "note": "cold schedule cache",
    }
    faces = [float(c.term_sheet.face_value) for c in cases]
    y = np.array([float(c.yield_rate) for c in cases])
    base = BucketedBatch.from_prepared(prepared, faces)

    # reference latency (price + derivative from prepared data), single bond per call
    lat = []
    for p, c in zip(prepared[:2000], cases[:2000], strict=False):
        t = time.perf_counter_ns()
        price_prepared_and_derivative(p, c.yield_rate)
        lat.append((time.perf_counter_ns() - t) / 1e3)
    out["reference_single_bond_latency_us"] = _pcts(lat)
    ref_us = float(np.mean(lat))

    # fast engine single-bond latency (batch of one: dominated by Python/NumPy call overhead)
    dense_one = PreparedBatch.from_prepared(prepared[:200], faces[:200])
    lat1 = []
    for i in range(200):
        row, yi = dense_one.slice(i, i + 1), y[i : i + 1]
        t = time.perf_counter_ns()
        price_batch(row, yi)
        lat1.append((time.perf_counter_ns() - t) / 1e3)
    out["fast_single_bond_latency_us"] = _pcts(lat1)

    # throughput
    thr = []
    for n in sizes:
        big = base.tiled(max(1, n // n_base))
        yy = np.tile(y, max(1, n // n_base))
        med, best = _time(lambda b=big, v=yy: price_batch(b, v))
        thr.append(
            {
                "bonds": big.size,
                "median_s": round(med, 4),
                "best_s": round(best, 4),
                "bonds_per_s_median": round(big.size / med),
                "padded_cells": big.padded_cells,
                "real_cells": big.real_cells,
                "batch_mb": round(big.nbytes / 1e6, 1),
            }
        )
    out["fast_price_throughput"] = thr

    n100 = min(100_000, sizes[-1])
    big = base.tiled(max(1, n100 // n_base))
    yy = np.tile(y, max(1, n100 // n_base))
    med_r, _ = _time(lambda: risk_batch(big, yy), repeat=3)
    clean = price_batch(big, yy).clean
    med_y, _ = _time(lambda: yield_batch(big, clean), repeat=3)
    sol = yield_batch(big, clean)
    out["fast_risk_and_solver_100k"] = {
        "bonds": big.size,
        "risk_median_s": round(med_r, 4),
        "yield_solve_median_s": round(med_y, 4),
        "solver_converged_pct": round(float(sol.converged.mean()) * 100, 4),
        "solver_iterations_mean": round(float(sol.iterations.mean()), 2),
        "solver_iterations_max": int(sol.iterations.max()),
    }

    fast_us = out["fast_price_throughput"][1 if len(sizes) > 1 else 0]["median_s"]  # type: ignore[index]
    fast_n = out["fast_price_throughput"][1 if len(sizes) > 1 else 0]["bonds"]  # type: ignore[index]
    out["speedup_vs_decimal_reference"] = round(ref_us / (fast_us / fast_n * 1e6))

    # parity vs the exact engine on the base portfolio
    ref = np.array(
        [
            float(price_prepared_and_derivative(p, c.yield_rate)[0])
            for p, c in zip(prepared, cases, strict=True)
        ]
    )
    got = price_batch(base, y).dirty
    err = np.abs(got - ref) * 100.0 / np.array(faces)
    out["parity_vs_decimal"] = {
        "bonds": n_base,
        "max_abs_err_per_100_face": float(err.max()),
        "mean_abs_err_per_100_face": float(err.mean()),
        "tolerance": 1e-8,
    }
    out["price_checksum_sha256"] = hashlib.sha256(got.tobytes()).hexdigest()[:16]
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["peak_rss_mb"] = round(rss / 1024 if sys.platform != "darwin" else rss / 1e6, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = run(args.quick)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
