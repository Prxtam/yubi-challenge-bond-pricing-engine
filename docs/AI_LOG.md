# AI Assistance Audit Log

## 2026-12-05 (M2): Yield solver stall at deep negative yield (`y = -1.5`)
- **What was wrong**: The initial `yield_from_price` solver operated directly on `f(y) = P_dirty(y) - target_dirty` with a secant fallback lacking mandatory bracket-halving. At `y = -1.5` (`f = 2`, `target_dirty = 66,103,230.50`), `P_dirty(y)` is sharply convex near the `-f` asymptote, causing Newton steps to exit the bracket and the unguarded secant step (`flo ~ +1e14`, `fhi ~ -6.6e7`) to hug the right endpoint instead of contracting `[lo, hi]`.
- **How it was diagnosed**: Caught immediately by `test_i3_monotonicity_and_uniqueness` in `tests/invariants/test_pricing_invariants.py`, which raised `NumericalError` after 100 iterations on `y = -1.5`.
- **Fix**: Reformulated the solver in the smooth log-compounding coordinate `u = ln(1 + y/f)` solving `ln(P_dirty(u)) - ln(target_dirty) = 0` (D-014) and enforced a strict 5% interior margin plus mandatory bisection whenever bracket width does not contract by at least 50%.
- **Guard test**: `test_i3_monotonicity_and_uniqueness` (including `y = -1.5`) and `test_property_i2_roundtrip_and_i6_accrued` in `tests/property/test_pricing_property.py`.

## 2026-12-05: Dockerfile assumed setuptools existed in the image

**Tool:** Antigravity (agent-generated Dockerfile, milestone M0/M2)

**What went wrong:** The agent's Dockerfile ran `pip install --no-build-isolation -e .`
while the image only installed `requirements.txt` (numpy). The slim Python base image
does not ship setuptools, and setuptools was listed only in `requirements-dev.txt`.
Locally everything passed because the dev environment had setuptools installed, and the
agent could not run Docker on the Windows machine, so the problem was never exercised.

**How it was found:** The first GitHub Actions run (Linux runner) failed at the
"Build Docker image" step. Lint, mypy --strict and all 231 tests passed on Linux, which
narrowed it to the container build. I reproduced the error in a clean Linux environment
with only runtime requirements installed: `ModuleNotFoundError: No module named 'setuptools'`.

**Root cause:** An untested assumption that the image had build tooling, plus a
dev/runtime dependency split that hid it on my machine.

**Fix:** The image does not need the package installed. `PYTHONPATH=/app/src` already
makes `bondengine` importable, so I removed the editable install and the unused
`pyproject.toml` copy from the Dockerfile.

**Guard:** CI now builds the image and runs the default entrypoint on every push, so an
unbuildable container fails visibly.

## 2026-12-05: Zero-coupon ACT/ACT ICMA bonds could be priced but not scheduled

**Tool:** Antigravity (original code); found by Grok Build (Grok 4.7) during handoff review.

**What went wrong:** `generate_schedule` computed the zero-coupon accrual with plain
`year_fraction`, which rejects ACT/ACT ICMA. The pricer had its own private quasi-period
logic, so the two modules disagreed. The original tests only used ACT/365F for zeros, so
231 passing tests hid it. A related inconsistency: zero-coupon yield ignored `adjusted_accrual`.

**Diagnosis and fix:** The audit compared the code to the binding decisions D-001..D-014.
I replaced the duplicated logic with one shared helper (D-015), made the zero-coupon path
honour `adjusted_accrual` (D-016), and added regression tests for both.

## 2026-12-05: Wrong hand-computed constant in a test (Claude)

**Tool:** Claude (switched after the agent quotas ran out).

**What went wrong:** While writing the M3a tests, the model asserted that a 5-year 6%
semi-annual par bond has Macaulay duration "about 4.45 years" from memory.

**Diagnosis:** The implementation failed that assertion while an independent closed-form
par-bond test passed. Re-deriving by hand, (1.03/0.06) * (1 - 1.03^-10) = 4.3931, so the
code was right and the remembered constant was wrong. I corrected the test and kept both
checks: a closed-form oracle and a hand-derived value.

**Lesson:** Tests need independent oracles; an AI's remembered "textbook value" is not one.

## 2026-12-05: Three flaws in AI-written M4 code and tests (Claude, chat)

**Tool:** Claude 

1. **Memory design flaw.** The first fast-engine layout was one dense (N, Kmax) matrix.
   While estimating benchmark memory I noticed one 30-year monthly bond (360 flows) would
   force every row to 360 columns: about 2.9 GB for 1M bonds. Fix: length-bucketed batches
   (D-020); the same book needs 274 MB and padding waste is bounded below 2x.
2. **Generator produced bonds the engine rightly rejects.** The synthetic portfolio builder
   only constructed term sheets, so parity tests crashed later with "Non-increasing accrual
   period" (a tiny stub collapsing after business-day adjustment). Fix: the generator now
   validates every case through the real preparation pipeline and skips rejected ones.
3. **Wrong premise in a test.** I asserted that a target price of 1e40 is unreachable. The
   solver converged for long bonds, and it was right: such a price exists at a very negative
   yield. I replaced the target with 1e300 (outside every bond's search bracket) and
   documented the solver's search domain (D-021).


## 2026-12-06: Elasticity module: API smell and "green on first run" check (Claude, chat)

**Tool:** Claude 

1. **Unused argument in a first-draft API.** The first draft of the yield-shift helper took a
   `dirty_price` parameter, and the test passed one. While implementing I noticed the maths
   never uses it (the price *ratio* depends only on duration, convexity and the shift). I
   removed it from the signature and the test.
2. **Tests that passed first time were not trusted.** All 27 elasticity tests passed on the
   first run, so I checked they could fail: the measured CI coverage was 94.3% (nominal 95%),
   and a negative control with a deliberately halved interval covered only 67%, which the
   0.90-0.99 test band rejects.

## 2026-12-06: Correct engine values reported as FAIL by my own CLI checks (Claude, chat)

**Tool:** Claude 

**What went wrong:** The first version of the CLI printed `[FAIL]` for the identity
`dirty = clean + accrued` and for `modified = Macaulay / (1 + y/f)` on every sample bond,
although the engine's numbers were right.

**Diagnosis:** The engine returns 50-digit Decimals, but my CLI evaluated the checks with
plain `+`, `-`, `*` in Python's default 28-digit context, so an exact-equality test and a 1e-30
tolerance could not hold. It is the same class of bug as D-012, now in caller code.

**Fix:** The checks run inside the project's `decimal_context()` and compare with an explicit
1e-40 tolerance. The demo now also exits non-zero on any failed check, so this kind of mistake
cannot pass silently (D-027).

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