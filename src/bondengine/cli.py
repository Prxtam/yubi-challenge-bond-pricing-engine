"""Command-line interface: `python -m bondengine [demo|price|elasticity|bench]`.

The default command (`demo`) is the one-command end-to-end run. It prices the shipped sample
bonds on the exact engine, cross-checks a synthetic portfolio on the fast engine, fits the
sample demand data, runs a quick benchmark, and exits non-zero if any invariant check fails.
Exit codes: 0 = all checks passed, 1 = a check failed, 2 = invalid input.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import numpy as np

from bondengine import __version__
from bondengine.benchmark import main as bench_main
from bondengine.benchmark import run as bench_run
from bondengine.conventions.calendar import HolidayCalendar, load_holidays_json
from bondengine.elasticity.demand import estimate_elasticity
from bondengine.engine.fast import BucketedBatch, price_batch, yield_batch
from bondengine.engine.reference import (
    prepare_bond_pricing,
    price_from_yield,
    price_prepared_and_derivative,
)
from bondengine.engine.risk import risk_from_yield
from bondengine.engine.solver import yield_from_price
from bondengine.exceptions import BondEngineError
from bondengine.io.loaders import BondInput, load_bonds_json, load_demand_csv
from bondengine.numerics import decimal_context
from bondengine.synthetic import random_bond_cases

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PARITY_TOLERANCE = 1e-8


class _Checks:
    """Collects PASS/FAIL lines so the process can exit non-zero on any failure."""

    def __init__(self) -> None:
        self.failed = 0

    def check(self, ok: bool, label: str, indent: str = "  ") -> None:
        print(f"{indent}[{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            self.failed += 1


def _price_bond(item: BondInput, calendar: HolidayCalendar, checks: _Checks) -> None:
    ts, settle = item.term_sheet, item.settlement_date
    if item.yield_rate is not None:
        y = item.yield_rate
        priced = price_from_yield(ts, settle, y, calendar=calendar)
        solved = yield_from_price(ts, settle, priced.clean_price, calendar=calendar)
        with decimal_context():
            roundtrip_ok = abs(solved.yield_to_maturity - y) < Decimal("1e-10")
    else:
        assert item.clean_price is not None
        solved = yield_from_price(ts, settle, item.clean_price, calendar=calendar)
        y = solved.yield_to_maturity
        priced = price_from_yield(ts, settle, y, calendar=calendar)
        with decimal_context():
            roundtrip_ok = abs(priced.clean_price - item.clean_price) < Decimal("1e-10")
    risk = risk_from_yield(ts, settle, y, calendar=calendar)
    p, r = priced.rounded(), risk.rounded()
    print(f"{ts.bond_id or 'bond'}  settle {settle}  {ts.day_count.value}  yield {y:.6%}")
    print(
        f"  clean {p.clean_price}  dirty {p.dirty_price}  accrued {p.accrued_interest}"
        f"  | mod.dur {r.modified_duration}  convexity {r.convexity}  DV01 {r.dv01}"
    )
    tol = Decimal("1e-40")
    with decimal_context():  # caller-side arithmetic must not fall back to 28 digits (D-012)
        f = Decimal(ts.effective_compounding_frequency)
        identity_ok = (
            abs(priced.dirty_price - priced.clean_price - priced.accrued_interest) < tol
            and priced.accrued_interest >= 0
        )
        i9_ok = (
            abs(risk.modified_duration * (Decimal(1) + y / f) - risk.macaulay_duration) < tol
            and risk.dv01 > 0
        )
    checks.check(roundtrip_ok, "price <-> yield round trip (I2)")
    checks.check(identity_ok, "dirty = clean + accrued, accrued >= 0 (I6)")
    checks.check(i9_ok, "modified = Macaulay / (1 + y/f), DV01 > 0 (I9)")


def _load_calendar(path: str | None) -> HolidayCalendar:
    return load_holidays_json(Path(path)) if path else HolidayCalendar()


def cmd_price(args: argparse.Namespace) -> int:
    checks = _Checks()
    calendar = _load_calendar(args.holidays)
    print(f"calendar: {calendar.name} ({len(calendar.holidays)} holidays)")
    for item in load_bonds_json(Path(args.bonds)):
        _price_bond(item, calendar, checks)
    return 1 if checks.failed else 0


def _elasticity_report(args: argparse.Namespace, checks: _Checks | None = None) -> None:
    prices, quantities = load_demand_csv(Path(args.csv))
    res = estimate_elasticity(
        prices, quantities, floor=args.floor, cap=args.cap, unit_cost=args.unit_cost,
        seed=args.seed,
    )  # fmt: skip
    print(f"  observations {res.n_obs}, distinct prices {res.n_distinct_prices}")
    print(f"  status {res.status}  reasons {list(res.reasons) or '-'}")
    if res.elasticity is not None and res.ci_low is not None and res.ci_high is not None:
        print(
            f"  elasticity {res.elasticity:.4f}  {res.confidence_level:.0%} CI "
            f"[{res.ci_low:.4f}, {res.ci_high:.4f}]  R^2 {res.r_squared:.3f}"
        )
        print(f"  near unit-elastic: {res.near_unit_elastic}  arc elasticity {res.arc_elasticity}")
    print(f"  recommendation {res.recommendation}  price {res.recommended_price}")
    if checks is not None:
        checks.check(res.status == "ok", "elasticity estimate passes reliability guards (D-024)")


def cmd_elasticity(args: argparse.Namespace) -> int:
    _elasticity_report(args)
    return 0


def _portfolio_check(n: int, checks: _Checks) -> None:
    cases = random_bond_cases(n)
    prepared = [prepare_bond_pricing(c.term_sheet, c.settlement_date) for c in cases]
    faces = np.array([float(c.term_sheet.face_value) for c in cases])
    batch = BucketedBatch.from_prepared(prepared, faces.tolist())
    ys = np.array([float(c.yield_rate) for c in cases])
    t0 = time.perf_counter()
    got = price_batch(batch, ys)
    fast_ms = (time.perf_counter() - t0) * 1e3
    exact = [
        price_prepared_and_derivative(p, c.yield_rate)[0]
        for p, c in zip(prepared, cases, strict=True)
    ]
    err = float((np.abs(got.dirty - np.array([float(v) for v in exact])) * 100.0 / faces).max())
    solved = yield_batch(batch, got.clean)
    y_err = float(np.nanmax(np.abs(solved.yield_rate - ys)))
    print(f"  {n} synthetic bonds (every day count, frequency, stub type, zeros)")
    print(f"  fast pricing of the whole portfolio: {fast_ms:.2f} ms")
    print(f"  max |fast - exact| = {err:.2e} per 100 face; max yield round-trip error {y_err:.2e}")
    checks.check(err <= PARITY_TOLERANCE, f"fast within {PARITY_TOLERANCE:g} of exact engine (I10)")
    converged = bool(solved.converged.all()) and y_err < 1e-9
    checks.check(converged, "vectorized yield solver converged everywhere")


def _bench_check(checks: _Checks) -> None:
    res = bench_run(quick=True)
    thr = res["fast_price_throughput"][-1]
    lat = res["reference_single_bond_latency_us"]
    print(f"  fast pricing: {thr['bonds']:,} bonds in {thr['median_s']} s")
    print(f"  = {thr['bonds_per_s_median']:,} bonds/s, batch memory {thr['batch_mb']} MB")
    print(f"  exact engine latency (us): p50 {lat['p50']}  p95 {lat['p95']}  p99 {lat['p99']}")
    print(f"  speedup vs exact engine: about {res['speedup_vs_decimal_reference']}x")
    par = res["parity_vs_decimal"]["max_abs_err_per_100_face"]
    checks.check(par <= PARITY_TOLERANCE, f"benchmark parity {par:.1e} <= {PARITY_TOLERANCE:g}")


def cmd_demo(args: argparse.Namespace) -> int:
    checks = _Checks()
    start = time.perf_counter()
    print(f"Bond Pricing Engine {__version__}: end-to-end demo")
    print("\n[1/4] Exact (Decimal) engine on sample bonds")
    calendar = _load_calendar(args.holidays)
    for item in load_bonds_json(Path(args.bonds)):
        _price_bond(item, calendar, checks)
    print("\n[2/4] Fast (NumPy) engine vs exact engine on a synthetic portfolio")
    _portfolio_check(args.portfolio, checks)
    print("\n[3/4] Price elasticity of demand (sample data)")
    _elasticity_report(args, checks)
    print("\n[4/4] Quick benchmark")
    if args.skip_bench:
        print("  skipped (--skip-bench)")
    else:
        _bench_check(checks)
    elapsed = time.perf_counter() - start
    verdict = "ALL CHECKS PASSED" if not checks.failed else f"{checks.failed} CHECK(S) FAILED"
    print(f"\n{verdict} in {elapsed:.1f} s")
    return 1 if checks.failed else 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bondengine", description="Bond Pricing Engine")
    sub = ap.add_subparsers(dest="command")
    bonds = str(DATA_DIR / "sample_bonds.json")
    demand = str(DATA_DIR / "sample_demand.csv")

    def common(p: argparse.ArgumentParser, with_bonds: bool, with_demand: bool) -> None:
        if with_bonds:
            p.add_argument("--bonds", default=bonds, help="JSON list of bonds")
            p.add_argument("--holidays", default=None, help="holiday calendar JSON")
        if with_demand:
            p.add_argument("--csv", default=demand, help="CSV with price,quantity columns")
            p.add_argument("--floor", type=float, default=None)
            p.add_argument("--cap", type=float, default=None)
            p.add_argument("--unit-cost", type=float, default=None)
            p.add_argument("--seed", type=int, default=20261205)

    d = sub.add_parser("demo", help="end-to-end self-verifying run (default)")
    common(d, True, True)
    d.add_argument("--portfolio", type=int, default=1000, help="synthetic portfolio size")
    d.add_argument("--skip-bench", action="store_true")
    d.set_defaults(func=cmd_demo)
    pr = sub.add_parser("price", help="price, solve and risk-measure bonds from JSON")
    common(pr, True, False)
    pr.set_defaults(func=cmd_price)
    el = sub.add_parser("elasticity", help="estimate price elasticity from CSV")
    common(el, False, True)
    el.set_defaults(func=cmd_elasticity)
    sub.add_parser("bench", help="benchmarks (pass --quick / --out FILE)")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "bench":
        bench_main(args_list[1:])
        return 0
    if not args_list:
        args_list = ["demo"]
    args = _build_parser().parse_args(args_list)
    try:
        return int(args.func(args))
    except BondEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
