# SPEC: High-Precision Bond Pricing Engine (Problem 1)

Status: v1 (supervisor-authored). The developer agent implements against this. If the spec is ambiguous or wrong, STOP and report; do not silently decide.

## 1. Goal

A deterministic, high-throughput bond pricing engine that:
1. Ingests a bond term sheet and market data (yield curve and/or quoted yield/price).
2. Builds an exact cash-flow schedule under real-world conventions (day count, business-day adjustment, stubs, EOM).
3. Prices (yield -> price, price -> yield, curve-based), and returns accrued interest, clean/dirty price, duration, convexity, DV01.
4. Estimates **price elasticity of demand** from observed (price, quantity) data and recommends a price.
5. Runs in two modes with proven numerical parity: an exact **reference engine** (Decimal) and a **vectorized fast engine** (NumPy).

## 2. Scope

### Must have
| Area | Requirement |
|---|---|
| Day counts | 30/360 US (Bond Basis), 30E/360, ACT/360, ACT/365F, ACT/ACT ICMA, ACT/ACT ISDA |
| Calendars | Weekends + configurable holiday list (JSON). Conventions: Unadjusted, Following, Modified Following, Preceding. EOM rule flag |
| Frequencies | 1, 2, 4, 12 per year; zero-coupon |
| Stubs | Short/long first and last stub via issue date, first coupon date, maturity |
| Coupon types | Fixed, zero. Bullet redemption |
| Pricing | Yield->price (periodic compounding at coupon frequency, fractional first period), price->yield (Newton with bisection/Brent fallback), accrued, clean, dirty |
| Curve pricing | Discount via zero curve (linear on zero rates, plus log-linear on DF) + optional z-spread |
| Risk | Macaulay, modified duration, convexity, DV01 (analytic and bump-and-reprice) |
| Elasticity | See section 5 |
| Batch API | Price N bonds in one call (vectorized) |
| CLI | `price`, `batch`, `elasticity`, `bench` |

### Stretch (only after all Must-haves are green)
Amortizing schedules, step-up coupons, floating with a flat forward assumption, simple callable (yield-to-worst).

### Out of scope
Live market feeds, UI beyond CLI/JSON/report, option-adjusted analytics.

## 3. Mathematical formulation

Notation: face F, annual coupon rate c, frequency f, yield y (nominal, compounded f times/year), accrual fraction of period k per day-count = tau_k, remaining coupons n, settlement date s.

- Coupon k: `C_k = F * c * tau_k` (for ICMA conventions tau_k = 1/f for full periods).
- Fraction to next coupon: `w = DaysBetween(s, next_coupon) / DaysInPeriod` (period convention consistent with day count).
- **Dirty price**: `P_dirty = sum_{k=1..n} C_k / (1 + y/f)^(w + k - 1)  +  F / (1 + y/f)^(w + n - 1)`
- **Accrued**: `AI = F * c * tau(last_coupon, s)`; **Clean** = Dirty - AI.
- **Yield solve** (D-014): solve `ln P_dirty(u) - ln(target) = 0` in `u = ln(1 + y/f)` with safeguarded Newton inside a guaranteed bracket and Brent/bisection fallback; map back with `y = f*(exp(u) - 1)`. This keeps `1 + y/f > 0` at every step.
- **Curve price**: `P = sum CF_i * DF(t_i) * exp(-z * t_i)`.
- **Macaulay**: `D = sum t_i * PV_i / P`. **Modified**: `D / (1 + y/f)`. **DV01**: `-dP/dy * 0.0001`. **Convexity**: `(1/P) d2P/dy2`.

## 4. Numerics policy (decide once, test everywhere)
- Reference engine: `decimal.Decimal`, context precision >= 40, `ROUND_HALF_EVEN` internally with **no intermediate rounding**.
- Rounding happens only at the output boundary, per configured convention (default: price 6 dp, yield 8 dp). Document the choice in SUBMISSION.md.
- Fast engine: float64 NumPy, vectorized across bonds (pad cash-flow arrays to max length with masked zeros).
- Parity tolerance between engines: abs diff <= 1e-8 in price (per 100 face) on the randomized suite. Measure and report the worst case actually observed.
- No wall-clock time, no unseeded randomness, no dict-order dependence anywhere in pricing paths.

## 5. Price elasticity of demand (interpretation, state as assumption in SUBMISSION.md)

The brief lists "price elasticity of demand" without a definition. Our interpretation: on a bond marketplace, demand (quantity requested/filled) responds to quoted price. Given observations `(price_i, quantity_i)` for a bond or bucket:
- Model: constant-elasticity `ln Q = a + eps * ln P + noise`, estimated by OLS (robust option: Huber). `eps = d ln Q / d ln P`.
- Also report arc elasticity between two points and a **bootstrap confidence interval** (seeded) for eps.
- Output: `eps`, CI, R^2, and a **recommended price within [floor, cap]** maximizing revenue `P*Q(P)` (eps < -1 implies lower price raises revenue; eps > -1 implies raise; flag |eps| near 1).
- Link to bond math: show how the demand response to a yield change composes with duration (dP/P = -D_mod * dy).
- Guards: need >= N observations and price variation; if eps >= 0 or CI spans zero, return `status="unreliable"` rather than a confident number.

## 6. Architecture (suggested layout)

```
src/bondengine/
  conventions/   daycount.py  calendar.py  schedule.py
  models/        termsheet.py (frozen validated dataclasses (D-010))  curve.py
  engine/        reference.py (Decimal)  fast.py (NumPy)  solver.py  risk.py
  elasticity/    demand.py
  io/            loaders.py  report.py
  cli.py
tests/ unit/  invariants/  property/  parity/  regression/
data/ sample_bonds.json  sample_curve.json  sample_demand.csv  holidays_in.json
bench/ bench.py
```
Pure functions, immutable inputs, no global mutable state (thread-safe by construction). Schedules cached by term-sheet hash; cache hit must equal recompute (tested).

## 7. Invariants (each must have an automated test)

| # | Invariant |
|---|---|
| I1 | **Determinism**: same input -> bit-identical Decimal output across runs and processes |
| I2 | **Round trip**: `price(yield(p)) == p` within 1e-10 (reference), over random bonds |
| I3 | **Monotonicity**: price strictly decreasing in yield; yield solver result unique |
| I4 | **Par**: coupon == yield on a coupon date -> clean price == 100 |
| I5 | **Zero-coupon** matches closed form `F / (1+y/f)^(f*T)` |
| I6 | **Accrued bounds**: 0 <= AI < one full coupon; AI == 0 on coupon date; dirty = clean + AI |
| I7 | **Schedule integrity**: dates strictly increasing; periods contiguous; principal sums to F; last flow includes principal; adjusted dates are business days |
| I8 | **Day-count**: ACT/360 and ACT/365F additive; ACT/ACT ICMA full period == 1/f exactly; 30/360 variants match published example vectors |
| I9 | **Risk identities**: mod = mac/(1+y/f); analytic DV01 ~ bump DV01 (1e-6 rel); convexity > 0 for bullets |
| I10 | **Engine parity**: fast vs reference within 1e-8 per 100 face; pytest samples 2,500 bonds, `bench/parity_100k.py` covers >= 100k (bond, yield) pairs (D-022) |
| I11 | **Rounding only at output** (test by perturbation: no intermediate quantization) |
| I12 | **Validation**: invalid inputs raise typed errors; no NaN/inf ever returned silently |
| I13 | **Elasticity**: recovers known eps on synthetic data (CI coverage ~95% across seeds); invariant to quantity scaling; unreliable flagged when no price variation |

## 8. Edge cases that must be in tests
Leap day (Feb 29) issue/maturity/settlement; EOM schedules (Feb 28/29, 30, 31); settlement on coupon date and on the day before; settlement in last coupon period; short and long first/last stubs; maturity on weekend/holiday per each adjustment convention; negative and zero yield; very high yield (>100%); 30-year and <1-period bonds; zero coupon; frequencies 1/2/4/12; price at extremes (e.g. 0.01, 500); duplicate/unsorted holiday lists; empty or tiny elasticity datasets.

## 9. Performance targets (measure, report, never fake)
Report p50/p95/p99 single-bond latency (reference and fast), batch throughput (bonds/sec) at 1k/100k/1M, yield-solver iterations (mean/max), memory at 1M bonds, and speedup fast vs reference. Record CPU, RAM, Python and NumPy versions, and seed in the benchmark output.

## 10. Milestones (each ends with green tests and a supervisor review)
- **M0** Skeleton, pins, Dockerfile, Makefile, CI-style `make test`
- **M1** Day counts + calendar + schedule, with invariant tests (I7, I8)
- **M2** Reference pricer: price/yield/accrued (I2-I6, I11, I12)
- **M3** Risk measures + curve pricing (I9)
- **M4** Fast NumPy engine + parity (I10) + batch API
- **M5** Elasticity module (I13)
- **M6** Benchmarks + `make run` demo under 3 minutes
- **M7** README, SUBMISSION.md (<= 800 words), freeze commit