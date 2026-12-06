# Bond Pricing Engine

Deterministic, high-precision bond pricing, risk and demand-elasticity library (`bondengine`).
An exact 50-digit `Decimal` reference engine defines the answers; a vectorized `float64` NumPy
engine reproduces them at millions of bonds per second, and the two are cross-checked
continuously.

## Run it (one command)

```bash
docker build -t bondengine . && docker run --rm bondengine
```

This builds the pinned image and runs the end-to-end demo on the bundled sample data in
roughly 10-20 seconds. The demo is **self-verifying**: it prints a `[PASS]`/`[FAIL]` line for
each invariant and the container exits with code 0 only if every check passed
(1 = a check failed, 2 = invalid input).

Without Docker (Python 3.12 and GNU make): `make run`. Tests: `make test` (ruff, `mypy --strict`,
pytest). Windows helper: `.\scripts\local.ps1 test` / `run`.

## What the demo does

1. **Exact engine** on six sample bonds (ACT/ACT ICMA, ACT/365F, 30/360 US, 30E/360, a zero,
   a long first stub, EOM, business-day adjustment): clean/dirty price, accrued interest, yield
   from price, modified duration, convexity, DV01.
2. **Fast engine vs exact engine** on a seeded synthetic portfolio covering every convention.
3. **Price elasticity of demand** from sample (price, quantity) data, with a bootstrap
   confidence interval, reliability guards and a bounded price recommendation.
4. **Quick benchmark**: throughput, latency percentiles, speed-up and parity.

## Commands

```bash
python -m bondengine                      # demo (default)
python -m bondengine price --bonds data/sample_bonds.json --holidays data/holidays_in.json
python -m bondengine elasticity --csv data/sample_demand.csv --unit-cost 40
python -m bondengine bench --quick        # or without --quick for 1M-bond batches
PYTHONPATH=src python bench/parity_100k.py   # 100k-pair parity vs the exact engine (~4 min)
```

Bond JSON records give a settlement date and either a `yield` or a `clean_price` (see
`data/sample_bonds.json`). JSON numbers are parsed as `Decimal`, never as binary floats.

## Architecture

```
term sheet + settlement
        |
conventions/  calendar -> schedule (stubs, EOM, adjustment) -> day-count fractions
        |
engine/reference.py   exact Decimal pricing, accrued, solver.py (yield from price),
        |             risk.py (duration, convexity, DV01)
        |  prepare once (cash flows, fractional period w) -> frozen float64 arrays
engine/fast.py        vectorized price / risk / yield for whole books; length-bucketed
                      layout, chunked, bounded memory
elasticity/demand.py  log-log OLS + seeded bootstrap, guards, price recommendation
cli.py                demo | price | elasticity | bench
```

Key ideas (full reasoning in `docs/DECISIONS.md`, D-001 to D-026):
- **Numerics policy**: all reference arithmetic runs in one 50-digit context with no
  intermediate rounding; rounding happens only at the output boundary.
- **Prepare once, price many times**: the convention-heavy work is done exactly once, the hot
  loop is pure NumPy.
- **Failures are explicit**: typed errors for invalid input; the batch solver flags unsolvable
  bonds instead of guessing; elasticity returns reason codes instead of a confident wrong number.

## Repository layout

```
src/bondengine/   conventions/  models/  engine/  elasticity/  io/  cli.py  benchmark.py  synthetic.py
tests/            unit/  invariants/  property/  parity/
data/             sample_bonds.json  sample_demand.csv  holidays_in.json
bench/            bench.py  parity_100k.py
docs/             SPEC.md  DECISIONS.md  AI_LOG.md
```

## Invariants and where they are tested

| Invariant | Tests |
|---|---|
| Schedule integrity, day counts (published ISDA/ICMA/30-360 vectors) | `tests/invariants/test_schedule_invariants.py`, `test_daycount_invariants.py` |
| Price/yield round trip, monotonicity, par, zero-coupon closed form, accrued bounds | `tests/invariants/test_pricing_invariants.py`, `tests/property/` |
| Duration / convexity / DV01 vs independent bumps and closed forms | `tests/invariants/test_risk_invariants.py` |
| Fast engine equals exact engine; bucketing, chunking, determinism | `tests/parity/` (+ `bench/parity_100k.py`) |
| Elasticity recovery, CI coverage, scale invariance, guards | `tests/invariants/test_elasticity_invariants.py` |
| Loaders and CLI exit codes | `tests/unit/` |

## Limits (stated plainly)

- Fixed-rate and zero-coupon bullet bonds; amortizing, floating, callable and curve-based
  discounting are not implemented.
- Elasticity assumes constant elasticity and observational prices; it is descriptive, not causal.
- Benchmarks are single-process; scale-out is discussed in the write-up.
