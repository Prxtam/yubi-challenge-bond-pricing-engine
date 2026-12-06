# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Pritam Bera
**Institution & Roll Identifier:** VIT Chennai | 23BCE1768
**GitHub Repository Link:** https://github.com/Prxtam/yubi-challenge-bond-pricing-engine
**Target Commit Hash:** fda46fa3cf78fa3abb059912c75ae27e5b381483

## 1. Problem Definition
Price fixed-income instruments deterministically and at high throughput under real term-sheet conventions: day counts, business-day adjustment, stubs, end-of-month rules, cash-flow schedules and market yields. Also estimate price elasticity of demand, which the brief leaves undefined: I interpret it as quantity demanded responding to quoted price, estimated from (price, quantity) observations.

## 2. Solution Approach with Use Case
1. User supplies a term sheet (JSON), a settlement date, and a yield or a clean price.
2. The engine builds the exact schedule and returns clean/dirty price, accrued interest, yield-to-maturity, modified duration, convexity and DV01.
3. Bonds can also be discounted on a zero curve with a z-spread, and the z-spread solved from a market price.
4. For a book, bonds are prepared once; repricing as yields move is one vectorized call.
5. (price, quantity) data yields an elasticity, a bootstrap interval, reliability flags and a bounded price recommendation.
6. `docker run` executes all of this and checks its own invariants.

Trade-offs: an exact Decimal engine is the source of truth and a float64 engine is the fast path, tied by a parity test. Accrual dates stay unadjusted while payment dates adjust (market standard; keeps par pricing exact). Unsolvable inputs are flagged, never guessed.

## 3. User Interface Design
CLI only: `python -m bondengine [demo|price|elasticity|bench]`. Exit code 0 means every check passed, 2 means invalid input.

## 4. System Architecture & Technical Approach
Dirty price = Σ CF_k / (1+y/f)^(w+k−1), where w is the fractional first period (ICMA quasi-coupon periods when applicable). Accrued = F·c·τ; clean = dirty − accrued. Yield solves ln P(u) = ln target in u = ln(1+y/f), using safeguarded Newton inside a bracket with bisection fallback, which keeps 1+y/f > 0. Duration, convexity and DV01 are analytic. Curve pricing: P = Σ CF·DF(t)·e^(−z·t), with linear-zero or log-linear-DF interpolation and discounting at adjusted payment dates; the z-spread uses the same bracketed Newton/bisection solver, and spread duration and DV01 are analytic. Elasticity: ln Q = a + ε ln P by OLS, with a seeded pairs bootstrap.

Choices: 50-digit Decimal with rounding only at output; frozen dataclasses; LRU-cached schedules; fast path as length-bucketed float64 matrices with log1p/exp discounting and chunked processing.

## 5. Invariants, Concurrency & Edge Conditions
Tested invariants: bit-identical determinism; price↔yield round trip; monotonic price; par bond prices at 100; zero-coupon closed form; dirty = clean + accrued; schedule integrity; day-count vectors; risk identities against independent bumps; fast = exact within 1e-8; flat zero curve reproduces yield pricing exactly; z-spread closed form and round trip; spread risk against central bumps; typed errors, no silent NaN. Pure functions and immutable inputs make the engine thread-safe.

Edge cases: leap days, EOM Feb 28/29/30/31, short and long stubs, settlement on a coupon date, negative and above-100% yields, zero-coupon ICMA, holiday-adjusted maturity, unreachable prices, flat-price elasticity data, curve extrapolation errors, holiday-shifted discount dates. 614 automated tests run in CI.

## 6. Empirical Benchmarks & Performance Metrics
Environment: AMD64 Family 25 Model 80 (AuthenticAMD), 16 logical cores, 16.5 GB RAM, Windows 11, Python 3.12.10, NumPy 2.3.3, seed 20261205. Book: 5,000 distinct seeded bonds covering every convention; larger batches repeat it.

| Metric | Result |
|---|---|
| Fast pricing, 1M bonds | 0.561 s (1.78M bonds/s) |
| Single-bond price latency p50/p95/p99, exact | 540 / 6,292 / 15,557 µs |
| Single-bond price latency p50/p95/p99, fast | 34.6 / 45.4 / 64.4 µs |
| Batch speed-up vs exact | ≈4,044× |
| Yield solver, 100k bonds | 100% converged, mean 4.0, max 7 iterations |
| Parity vs exact, 5,000 pairs | max error 9.1e-14 per 100 face |
| Elasticity 95% CI coverage | 94.3% over 300 seeds |

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: two engines cost duplicate logic but buy provable accuracy; bucketing adds code but cuts 1M-bond memory from 2.86 GB (dense) to 274 MB; constant elasticity is simple but not causal. Not implemented: amortizing, floating and callable bonds; curve interpolation is not arbitrage-checked (an inverted curve can imply negative forward rates); curve pricing runs on the exact engine only, not the vectorized fast path; market data enters as quoted yields, prices or zero rates.

At 10× scale the bottleneck is exact preparation (about 908 µs per bond, 1,102 bonds/s), not pricing. Remedies: cache by term-sheet hash, shard preparation across processes, and stream chunks (10M bonds ≈ 2.7 GB resident otherwise). For a JVM stack, port preparation to BigDecimal and java.time.

## 8. AI Assistance Audit Log
Tools: Antigravity (Gemini 4 Hydrogen) built M0–M2. Grok Build (Grok 4.7) was used as an independent auditor of that code and planned M3. Claude (chat) supervised and built M3a–M6. Using a second model as auditor caught a bug that the first model's own tests missed (below).

Flaws found:
- **Dockerfile** assumed setuptools was in the image. CI failed; I reproduced it in a clean Linux environment and removed the editable install.
- **Zero-coupon ACT/ACT ICMA** could be priced but not scheduled. A cross-model audit caught it; one shared helper plus regression tests fixed it.
- **A wrong "textbook" duration (4.45)** in a test. The closed-form oracle gave 4.3931; the code was right.
- **A dense layout** needing 2.9 GB at 1M bonds led to bucketing.
- **CLI and curve tests** wrongly failed under Python's 28-digit default context; they now run in the project context.
- **A false invariant** in the curve plan (discount factors strictly decreasing) fails for inverted curves; I restricted the test and documented the limit. Mutation checks confirmed the curve tests catch deliberate bugs.