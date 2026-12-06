"""Apply the M3b edits to existing files. Run from the repo root:  python apply_m3b_patches.py

New files (models/curve.py, engine/curve_pricing.py, data/sample_curve.json,
tests/invariants/test_curve_invariants.py) are copied separately. This script only edits
files that already exist, and prints a WARNING for any replacement that did not match.
"""

from __future__ import annotations

import pathlib

warnings: list[str] = []


def read(path: str) -> str | None:
    p = pathlib.Path(path)
    if not p.is_file():
        warnings.append(f"missing file: {path}")
        return None
    return p.read_text(encoding="utf-8")


def rep(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        warnings.append(f"no match: {label}")
        return text
    return text.replace(old, new)


# ------------------------------------------------------------------ loaders
LOADER_FUNC = '''

def load_curve_json(path: Path) -> ZeroCurve:
    """Load a zero curve: valuation_date, pillars [{date, zero_rate}] and optional settings."""
    if not path.is_file():
        raise ValidationError(f"curve file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValidationError(f"{path} must contain a JSON object")
    allowed = {
        "valuation_date",
        "pillars",
        "day_count",
        "compounding_frequency",
        "interpolation",
        "extrapolation",
    }
    unknown = set(raw) - allowed
    if unknown:
        raise ValidationError(f"unknown curve fields: {sorted(unknown)}")
    if "valuation_date" not in raw or not isinstance(raw.get("pillars"), list):
        raise ValidationError("curve needs 'valuation_date' and a 'pillars' list")
    pillars = []
    for i, item in enumerate(raw["pillars"]):
        if not isinstance(item, dict) or set(item) != {"date", "zero_rate"}:
            raise ValidationError(f"pillar #{i} must have exactly 'date' and 'zero_rate'")
        pillar_date = _date(item["date"], f"pillar #{i} date")
        pillars.append(CurvePillar(pillar_date, _decimal(item["zero_rate"], f"pillar #{i} rate")))
    kwargs: dict[str, Any] = {}
    if "day_count" in raw:
        kwargs["day_count"] = _enum(DayCountConvention, raw["day_count"], "day_count")
    if "interpolation" in raw:
        kwargs["interpolation"] = _enum(CurveInterpolation, raw["interpolation"], "interpolation")
    if "extrapolation" in raw:
        kwargs["extrapolation"] = _enum(Extrapolation, raw["extrapolation"], "extrapolation")
    if raw.get("compounding_frequency") is not None:
        kwargs["compounding_frequency"] = raw["compounding_frequency"]
    return ZeroCurve(_date(raw["valuation_date"], "valuation_date"), tuple(pillars), **kwargs)
'''

s = read("src/bondengine/io/loaders.py")
if s is not None:
    s = rep(
        s,
        "from bondengine.models.termsheet import BondTermSheet, CouponType\n",
        "from bondengine.models.curve import CurveInterpolation, CurvePillar, Extrapolation, ZeroCurve\n"
        "from bondengine.models.termsheet import BondTermSheet, CouponType\n",
        "loaders import",
    )
    if "def load_curve_json" not in s:
        s = s.rstrip("\n") + "\n" + LOADER_FUNC
    pathlib.Path("src/bondengine/io/loaders.py").write_text(s, encoding="utf-8")

# ------------------------------------------------------------------ cli
CURVE_STEP = '''def _curve_check(args: argparse.Namespace, checks: _Checks) -> None:
    curve = load_curve_json(Path(args.curve))
    item = next(
        b for b in load_bonds_json(Path(args.bonds)) if b.settlement_date == curve.valuation_date
    )
    ts, settle = item.term_sheet, item.settlement_date
    assert item.yield_rate is not None
    market = price_from_yield(ts, settle, item.yield_rate).clean_price
    on_curve = price_from_curve(ts, settle, curve)
    solved = z_spread_from_price(ts, settle, curve, market)
    risk = spread_risk(ts, settle, curve, solved.z_spread)
    r = risk.spread_duration, risk.spread_dv01
    print(f"  {ts.bond_id}: {curve.interpolation.value} curve, {len(curve.pillars)} pillars")
    print(f"  price on curve (z = 0): clean {on_curve.rounded().clean_price}")
    print(f"  market clean {round_decimal(market, 6)} -> z-spread {solved.rounded().z_spread:.6%}")
    print(f"  spread duration {round_decimal(r[0], 6)}  spread DV01 {round_decimal(r[1], 6)}")
    with decimal_context():
        back = price_from_curve(ts, settle, curve, solved.z_spread).clean_price
        checks.check(abs(back - market) < Decimal("1e-30"), "z-spread reprices the bond (round trip)")
    checks.check(r[0] > 0 and r[1] > 0, "spread duration and DV01 are positive")


'''

t = read("src/bondengine/cli.py")
if t is not None:
    t = rep(
        t,
        "from bondengine.io.loaders import BondInput, load_bonds_json, load_demand_csv",
        "from bondengine.io.loaders import BondInput, load_bonds_json, load_curve_json, load_demand_csv",
        "cli loaders import",
    )
    t = rep(
        t,
        "from bondengine.engine.fast import",
        "from bondengine.engine.curve_pricing import price_from_curve, spread_risk, z_spread_from_price\n"
        "from bondengine.engine.fast import",
        "cli curve_pricing import",
    )
    t = rep(t, "def _portfolio_check(", CURVE_STEP + "def _portfolio_check(", "cli insert _curve_check")
    t = rep(
        t,
        '''    print("\\n[2/4] Fast (NumPy) engine vs exact engine on a synthetic portfolio")
    _portfolio_check(args.portfolio, checks)
    print("\\n[3/4] Price elasticity of demand (sample data)")
    _elasticity_report(args, checks)
    print("\\n[4/4] Quick benchmark")''',
        '''    print("\\n[2/5] Discounting on a zero curve with a z-spread (sample curve)")
    _curve_check(args, checks)
    print("\\n[3/5] Fast (NumPy) engine vs exact engine on a synthetic portfolio")
    _portfolio_check(args.portfolio, checks)
    print("\\n[4/5] Price elasticity of demand (sample data)")
    _elasticity_report(args, checks)
    print("\\n[5/5] Quick benchmark")''',
        "cli step numbering 2-4",
    )
    t = rep(t, "[1/4] Exact", "[1/5] Exact", "cli step 1/5")
    t = rep(
        t,
        '    d.add_argument("--portfolio"',
        '    d.add_argument("--curve", default=str(DATA_DIR / "sample_curve.json"), help="zero curve JSON")\n'
        '    d.add_argument("--portfolio"',
        "cli --curve argument",
    )
    t = rep(
        t,
        "from bondengine.numerics import decimal_context",
        "from bondengine.numerics import decimal_context, round_decimal",
        "cli numerics import",
    )
    pathlib.Path("src/bondengine/cli.py").write_text(t, encoding="utf-8")

u = read("tests/unit/test_cli.py")
if u is not None:
    u = rep(
        u,
        '("1/4", "2/4", "3/4", "4/4", "ALL CHECKS PASSED")',
        '("1/5", "2/5", "3/5", "4/5", "5/5", "z-spread", "ALL CHECKS PASSED")',
        "test_cli step markers",
    )
    pathlib.Path("tests/unit/test_cli.py").write_text(u, encoding="utf-8")

# ------------------------------------------------------------------ loader test
LOADER_TEST = '''

def test_sample_curve_loads_and_bad_curves_are_rejected(tmp_path: Path) -> None:
    from bondengine.io.loaders import load_curve_json

    curve = load_curve_json(DATA / "sample_curve.json")
    assert len(curve.pillars) == 3 and curve.valuation_date == date(2026, 4, 20)
    assert curve.pillars[0].zero_rate == Decimal("0.0620")
    bad = tmp_path / "c.json"
    for payload in (
        [],
        {"valuation_date": "2026-04-20"},
        {"valuation_date": "2026-04-20", "pillars": [{"date": "2026-07-20"}]},
        {"valuation_date": "2026-04-20", "pillars": [], "bogus": 1},
        {"valuation_date": "2026-04-20", "interpolation": "CUBIC", "pillars": []},
    ):
        bad.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValidationError):
            load_curve_json(bad)
    with pytest.raises(ValidationError):
        load_curve_json(tmp_path / "missing.json")
'''
v = read("tests/unit/test_loaders.py")
if v is not None and "test_sample_curve_loads" not in v:
    pathlib.Path("tests/unit/test_loaders.py").write_text(v.rstrip("\n") + "\n" + LOADER_TEST, encoding="utf-8")

# ------------------------------------------------------------------ docs
DECISIONS = '''

## D-028: Zero Curve Model and Interpolation (completes D-005)
- **Decision**: `ZeroCurve` holds strictly increasing pillar dates after the valuation date with Decimal zero rates, its own day count (default ACT/365F; ACT/ACT ICMA rejected because it needs a coupon frequency) and compounding (continuous, or 1/2/4/12). Two interpolators: linear in the quoted zero rate, and log-linear in the discount factor (piecewise-constant forwards). Outside the pillars a `CurveError` is raised unless `extrapolation=FLAT`, which holds the nearest quoted zero constant.
- **Rejected**: Cubic/spline interpolation (can create negative forwards and needs more validation); silent extrapolation; building a curve from floats.
- **Limit (stated)**: neither interpolator guarantees monotone discount factors for a steeply *inverted* curve, because the quotes themselves can imply negative forwards. The monotonicity test is therefore restricted to non-inverted curves.

## D-029: Curve Pricing Conventions
- **Decision**: `P_dirty = sum CF_i * DF(t_i) * exp(-z * t_i)`. Cash-flow amounts come from the accrual schedule (a holiday never changes a coupon); discounting uses the adjusted payment dates, with `t_i` measured by the curve's day count from the valuation date. The valuation date must equal the settlement date. Payments on or before it are omitted; if none remain a `CurveError` is raised. Accrued interest is the reference engine's, so clean = dirty - accrued.
- **Rationale**: Mirrors D-001 (accrual unadjusted, payment adjusted) and keeps one definition of accrued interest across engines.

## D-030: z-Spread Solver and Spread Risk
- **Decision**: The z-spread is continuously compounded. Price is strictly decreasing in z, so the root is bracketed (expanding to |z| <= 8) and found by safeguarded Newton on `ln P(z) - ln(target)` with bisection fallback; unreachable targets raise `NumericalError`. Spread duration `sum(t_i PV_i) / P` and spread DV01 `sum(t_i PV_i) * 1e-4` are analytic and checked against central bumps of the pricer.
- **Rejected**: Reporting "effective duration" from a bump (noisy, slower); a periodic z-spread (the SPEC defines it continuous).
- **Rationale**: On a flat curve consistent with a yield, spread duration equals Macaulay duration exactly, which is also tested.
'''

AI_LOG = '''

## 2026-12-06: A false invariant in my own plan, and a repeated precision slip (Claude, chat)

**Tool:** Claude (developer for M3b).

1. **False premise.** My M3b brief, written earlier in this project, said discount factors must
   be strictly decreasing for non-negative rates. While designing the tests I checked it:
   for a steeply inverted curve the quoted zeros themselves imply negative forward rates, so
   neither interpolator yields monotone discount factors. I restricted the test to non-inverted
   curves and recorded the limit in D-028 instead of asserting something untrue.
2. **Precision slip, again.** One new test compared Decimals with `==` in Python's default
   28-digit context against 50-digit engine output and failed. Same root cause as D-012 and
   the CLI entry above; the test now runs inside the project's decimal context.
3. **Mutation checks.** Because the curve tests passed almost immediately, I broke the code on
   purpose twice (log-linear interpolation made linear; wrong sign on the z-spread discount).
   One and four tests failed respectively, so the tests do detect those faults.
'''

for path, text, marker in (
    ("docs/DECISIONS.md", DECISIONS, "## D-028"),
    ("docs/AI_LOG.md", AI_LOG, "A false invariant in my own plan"),
):
    body = read(path)
    if body is not None and marker not in body:
        pathlib.Path(path).write_text(body.rstrip() + "\n" + text, encoding="utf-8")

# ------------------------------------------------------------------ README
r = read("README.md")
if r is not None:
    r = rep(
        r,
        "2. **Fast engine vs exact engine** on a seeded synthetic portfolio covering every convention.\n"
        "3. **Price elasticity of demand** from sample (price, quantity) data, with a bootstrap\n"
        "   confidence interval, reliability guards and a bounded price recommendation.\n"
        "4. **Quick benchmark**: throughput, latency percentiles, speed-up and parity.",
        "2. **Zero-curve discounting**: price a bond off a sample curve, solve its z-spread against the\n"
        "   market price, and report spread duration and DV01.\n"
        "3. **Fast engine vs exact engine** on a seeded synthetic portfolio covering every convention.\n"
        "4. **Price elasticity of demand** from sample (price, quantity) data, with a bootstrap\n"
        "   confidence interval, reliability guards and a bounded price recommendation.\n"
        "5. **Quick benchmark**: throughput, latency percentiles, speed-up and parity.",
        "README demo steps",
    )
    r = rep(
        r,
        "engine/fast.py        vectorized",
        "engine/curve_pricing  zero-curve discounting, z-spread solver, spread risk (models/curve.py)\n"
        "engine/fast.py        vectorized",
        "README layout",
    )
    r = rep(r, "D-001 to D-026", "D-001 to D-030", "README decision range")
    r = rep(
        r,
        "data/             sample_bonds.json  sample_demand.csv  holidays_in.json",
        "data/             sample_bonds.json  sample_curve.json  sample_demand.csv  holidays_in.json",
        "README data list",
    )
    r = rep(
        r,
        "| Fast engine equals exact engine;",
        "| Zero curve, interpolation, z-spread, spread risk | `tests/invariants/test_curve_invariants.py` |\n"
        "| Fast engine equals exact engine;",
        "README test table",
    )
    r = rep(
        r,
        "- Fixed-rate and zero-coupon bullet bonds; amortizing, floating, callable and curve-based\n"
        "  discounting are not implemented.",
        "- Fixed-rate and zero-coupon bullet bonds; amortizing, floating and callable structures are not\n"
        "  implemented. Curve interpolation is not arbitrage-checked (inverted curves can imply negative\n"
        "  forwards).",
        "README limitations",
    )
    pathlib.Path("README.md").write_text(r, encoding="utf-8")

print("Done." if not warnings else "Done, with warnings (fix these by hand):")
for w in warnings:
    print("  WARNING:", w)
print("Next: ruff format src tests && ruff check src tests && mypy --strict src && pytest -q")
