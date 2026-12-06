# Architecture & Convention Decisions

All binding design, financial convention, and engineering decisions are logged here with the chosen option, rejected alternatives, and rationale.

## D-001: Business-Day Adjustment Scope (Accrual vs. Payment Dates)
- **Decision**: Adjust **payment dates only** by default; keep accrual period start/end dates unadjusted. Expose an explicit `adjusted_accrual: bool = False` flag on the term sheet. Yield-based pricing (street convention) uses the unadjusted schedule; curve pricing discounts at adjusted payment dates. `"Coupon date"` in invariants `I4` and `I6` refers to the unadjusted accrual date.
- **Rejected**: Adjusting both accrual and payment dates by default.
- **Rationale**: Standard fixed-rate government and corporate bonds accrue on unadjusted schedules (`tau_k = 1/f` under ICMA/30-360) and only shift cash-flow settlement/payment to business days. Adjusting accrual dates by default alters coupon amounts on holidays and breaks par-on-coupon-date symmetry (`I4`).

## D-002: 30/360 Day-Count Variants
- **Decision**: Support two explicitly named variants:
  1. `30/360 US` (Bond Basis / SIA):
     - If `D1` is the last day of February (28 in non-leap, 29 in leap) and `D2` is the last day of February, set `D2 = 30`.
     - If `D1` is the last day of February, set `D1 = 30`.
     - If `D2 == 31` and `D1` (after adjustment) is `30` or `31`, set `D2 = 30`.
     - If `D1 == 31`, set `D1 = 30`.
  2. `30E/360 Eurobond` (Eurobond Basis / ISDA 2006 4.16(g)):
     - If `D1 == 31`, set `D1 = 30`.
     - If `D2 == 31`, set `D2 = 30` (no February EOM adjustment).
- **Rejected**: Plain 30/360 ISDA without February EOM adjustment, or 30E/360 ISDA.
- **Rationale**: Explicit naming avoids ambiguity across US Bond Basis and Eurobond conventions, and allows verification against published example vectors (`I8`).

## D-003: Stub Specification and Schedule Derivation
- **Decision**: Term sheets accept optional `first_coupon_date` and optional `penultimate_coupon_date` (no stub-type input enum).
  - If neither is provided: step backward from `maturity` using the EOM-aware period rule; any front mismatch with `issue_date` yields a first stub.
  - If `first_coupon_date` only is provided: `[issue_date, first_coupon_date]` is the first period, and regular periods step forward from `first_coupon_date` to `maturity` (yielding a last stub if `maturity` does not align).
  - If `penultimate_coupon_date` only is provided: `[penultimate_coupon_date, maturity]` is the last period, and regular periods step backward from `penultimate_coupon_date` to `issue_date`.
  - If both are provided: validate that the span between `first_coupon_date` and `penultimate_coupon_date` is an exact integer multiple of regular periods (`12 / frequency` months, EOM-aware), raising a typed validation error otherwise.
  - Stub type (`none`, `short_first`, `long_first`, `short_last`, `long_last`, or combined) is a **derived output field** on the generated schedule. Long stubs must be strictly shorter than 2 full periods (otherwise raise a typed validation error).
- **Rejected**: Requiring a user-supplied `stub_type` enum on the term sheet.
- **Rationale**: Expressing stubs via coupon anchor dates matches market term sheets and makes schedule generation unambiguous and deterministic.

## D-004: ACT/ACT ICMA Quasi-Coupon Periods and `w` Definition
- **Decision**:
  - For `ACT/ACT ICMA`, stub accrual fractions and fractional period `w` use notional (quasi-coupon) reference periods stepped at regular `12 / f` month boundaries. In a long first stub, `w` can exceed `1`.
  - For all other day-count conventions, `w = DaysBetween(s, next_coupon) / DaysBetween(prev_coupon, next_coupon)` under that convention, where `prev_coupon` is the previous scheduled unadjusted date (`issue_date` when `s` is inside a first stub).
  - Invariant `I4` (par on coupon date when `coupon == yield`) is scoped to regular bonds without stubs; stub bonds are tested separately for coupon-day-count consistency and hand-computed PV consistency.
- **Rejected**: Clamping `w <= 1` for ICMA long stubs, or forcing par pricing (`I4`) on stubbed cash flows.
- **Rationale**: Matches ICMA Rule 251 street convention while preserving exact mathematical consistency on irregular first/last periods.

## D-005: Zero-Coupon Compounding and Curve Conventions
- **Decision**:
  - Zero-coupon bonds require an explicit `compounding_frequency` (1, 2, 4, or 12; no silent default). Year fraction `T` in `F / (1 + y/f)^(f*T)` uses the bond's own day-count convention from settlement `s` to maturity.
  - Yield curves carry explicit `compounding` (default: `"continuous"`) and `day_count` (default: `"ACT/365F"`), plus `valuation_date`.
  - Time `t_i` in curve pricing is measured from the curve's `valuation_date` to each adjusted payment date using the curve's day-count convention; `valuation_date` must equal `settlement_date`, otherwise a typed error is raised.
  - Out-of-range tenors raise a typed error by default; `extrapolation="flat"` is opt-in.
- **Rejected**: Silently defaulting zero-coupon frequency to semi-annual or silently extrapolating out-of-range curve tenors.
- **Rationale**: Prevents hidden convention mismatches between bond quoting and curve discounting (`AGENTS.md` §7).

## D-006: Price Elasticity Guards and Bootstrap Parameters
- **Decision**:
  - Reliability guards: require `N >= 10` observations, `>= 3` distinct price levels, and relative price spread `(max(P) - min(P)) / min(P) > 0.001` (0.1%); otherwise return `status="unreliable"`. Also return `status="unreliable"` if `eps >= 0` or the bootstrap CI spans `0`.
  - Flag `"near unit-elastic"` if `-1` lies inside the 95% bootstrap CI or `|eps + 1| <= 0.1`.
  - Bootstrap configuration: `2000` resamples, percentile confidence interval, and a fixed deterministic default seed (configurable).
- **Rejected**: Ad-hoc minimum sample size or unseeded bootstrap resampling.
- **Rationale**: Ensures deterministic, statistically grounded elasticity diagnostics (`I1`, `I13`).

## D-007: Cross-Platform Build, Paths, and Line Endings
- **Decision**: The `Makefile` is the primary build/test/run interface (targeting Linux/Docker evaluation). All Python file paths use `pathlib.Path`. `.gitattributes` enforces LF (`eol=lf`) across source, config, and test files, and `scripts/local.ps1` provides a Windows PowerShell convenience wrapper for local runs.
- **Rejected**: Maintaining separate primary build pipelines or platform-specific string paths.
- **Rationale**: Guarantees identical behavior in Linux CI/Docker containers while keeping Windows local development ergonomic.

## D-008: Repository & Package Naming
- **Decision**: Keep the repository name `yubi-challenge-bond-pricing-engine` (remote `https://github.com/Prxtam/yubi-challenge-bond-pricing-engine`) and root workspace directory unchanged. Name the Python package `bondengine` (`src/bondengine/`) and use `"Bond Pricing Engine"` in docstrings, README, CLI help, Dockerfile, and sample data, free of company or vendor names.
- **Rejected**: Vendor-branded package namespaces inside `src/`.
- **Rationale**: Keeps the library clean, general-purpose, and portable.

## D-009: Numerics and Output Rounding Boundary
- **Decision**: All reference engine arithmetic uses `decimal.Decimal` with local/module context precision `>= 40` (configured at 50 digits) and `ROUND_HALF_EVEN` internally, with **zero intermediate rounding**. Public pricing/yield APIs return exact unrounded `Decimal` values; output rounding (`6` dp for price, `8` dp for yield by default) is applied only at presentation/serialization/CLI boundaries.
- **Rejected**: Rounding `yield` or `price` return values inside core engine functions.
- **Rationale**: Intermediate or return-value rounding of yield to 8 dp would cause `price(yield(p))` round-trip error up to `~1e-7`, violating `I2` (`<= 1e-10`) and `I11`.

## D-010: Immutable Domain Models (`frozen` Dataclasses)
- **Decision**: Model term sheets, schedules, cash flows, calendars, and curves as `@dataclass(frozen=True)` (with `slots=True`) and explicit `__post_init__` validation raising typed exceptions (`ValidationError` subclasses).
- **Rejected**: Mutable classes or Pydantic models inside the hot/cached reference path.
- **Rationale**: Frozen dataclasses are deeply immutable, hashable out of the box (for deterministic schedule caching), dependency-free, and strictly checked by `mypy --strict`.

## D-011: Schedule Caching Strategy
- **Decision**: Cache generated schedules using `functools.lru_cache` keyed on the immutable `(TermSheet, HolidayCalendar.key)` pair (where holiday dates are normalized into a sorted `tuple[date, ...]`).
- **Rejected**: Global mutable cache dictionaries or hashing unsorted/mutable inputs.
- **Rationale**: Thread-safe, deterministic, and guarantees cache hits equal fresh recomputation (`I1`, `I7`).

## D-012: Isolated 50-Digit Decimal Context and Repeating-Fraction Additivity
- **Decision**: Core `bondengine` modules wrap arithmetic in `decimal.localcontext(prec=50, rounding=ROUND_HALF_EVEN)` rather than mutating Python's global `decimal.getcontext()`. In `tests/conftest.py`, an `autouse` fixture establishes the same 50-digit local context so caller-side `Decimal` assertions (`+`, `/`) do not silently truncate at Python's 28-digit default. For non-terminating base-10 fractions (`ACT/360`, `ACT/365F`, `ACT/ACT ISDA`), property tests assert exact integer `days_between` additivity and `year_fraction` additivity within `1e-45` (accounting for 1-ULP rounding at the 50th significant digit).
- **Rejected**: Mutating global `decimal.getcontext()` at package import time, or weakening tolerances below 40 digits.
- **Rationale**: Preserves zero global mutable state (`AGENTS.md`) while keeping all arithmetic at >= 40 digits (`SPEC` §4).

## D-013: Settlement Date Domain and Output Boundary Rounding
- **Decision**: `settlement_date` must satisfy `issue_date <= settlement_date < maturity_date` (otherwise `ValidationError` is raised). `PriceResult` and `YieldResult` store full-precision unrounded `Decimal` values and expose `.rounded(price_dp=6, yield_dp=8)` using `ROUND_HALF_EVEN` for presentation/output boundaries only.
- **Rejected**: Allowing `settlement_date == maturity_date` (zero remaining flows) or rounding inside `price_from_yield` / `yield_from_price` return values.
- **Rationale**: Guarantees at least one future cash flow for yield solving and satisfies `I2` (`1e-10` round-trip) and `I11` (no intermediate quantization).

## D-014: Log-Compounding Yield Solver Transform and Bracketed Fallback
- **Decision**: Solve `ln(P_dirty(u)) - ln(target_dirty) = 0` in the log-compounding coordinate `u = ln(1 + y/f)` using safeguarded Newton-Raphson inside a guaranteed bracket `[lo_u, hi_u]` with Brent-style secant + mandatory bisection fallback, and map back via `y = f * (exp(u) - 1)`.
- **Rejected**: Solving `P_dirty(y) - target_dirty = 0` directly in `y` without log/domain transform.
- **Rationale**: Eliminates the vertical asymptote at `y -> -f+`, makes the objective nearly linear at extreme deep-negative yields (`y = -1.5`, price ~ `6.6e7`) and extreme high yields (`price = 0.01`), and guarantees `1 + y/f > 0` at every step.

## D-015: Zero-Coupon ACT/ACT ICMA Schedules Share the Pricer's Quasi-Period Logic
- **Decision**: `schedule.zero_coupon_year_fraction(ts, start, end)` is the single source of the zero-coupon year fraction for both `generate_schedule` and the reference pricer. For ACT/ACT ICMA it builds quasi-coupon dates anchored at maturity, stepped by `12/f` months (backward, and forward if the end lies after maturity), where `f` is the explicit zero-coupon compounding frequency (D-005).
- **Rejected**: Leaving `generate_schedule` calling plain `year_fraction` (raised `ConventionError` for ICMA zeros); duplicating quasi-date logic in two modules.
- **Rationale**: Found by a cross-model audit (Grok Build) at handoff: schedule and pricer disagreed on whether such a bond was schedulable. One helper removes the divergence; regression tests tie the schedule fraction to the pricer exponent `w/f`.

## D-016: Zero-Coupon Yield Honours `adjusted_accrual`
- **Decision**: With `adjusted_accrual=True`, `T` for a zero-coupon bond runs from settlement to the business-day-adjusted maturity (using the supplied calendar and the term sheet's convention); with `False` it runs to the contractual maturity. An adjusted maturity on or before settlement raises `ValidationError`.
- **Rejected**: Always measuring to contractual maturity (inconsistent with D-001 and with the coupon-bond path).
- **Rationale**: One rule for the `adjusted_accrual` flag across all bond types.

## D-017: Schedule Cache Key Is (TermSheet, HolidayCalendar.key)
- **Decision**: The calendar name is not part of the cache key and is not used to build the cached calendar; schedules do not store it. Calendars with the same holidays share a cache entry.
- **Rejected**: Keying on the name as well (cache misses with no effect on dates); the misleading `bdc_name` parameter was removed.
- **Rationale**: Matches D-011 exactly; a test asserts identical objects for same-holiday calendars with different names and distinct objects for different holidays.

## D-018: Yield Risk Conventions (M3a)
- **Decision**: Cash flow `k` is discounted at `g^(w+k)`, `g = 1 + y/f`. `D_mac = sum((w+k)/f * PV_k) / P_dirty` in years; `D_mod = D_mac/g`; `dP/dy = -sum((w+k) PV_k) / (g f)`; `d2P/dy2 = sum((w+k)(w+k+1) PV_k) / (g^2 f^2)`; convexity `= d2P/dy2 / P_dirty` (years squared); `DV01 = -dP/dy * 0.0001`, in price units per `face_value`. Clean and dirty DV01 coincide because accrued interest is yield-independent. Reported values are analytic; central-difference bumps of the reference pricer (h = 1e-6 for DV01, 1e-4 for the second difference) are the independent test oracles.
- **Rejected**: Reporting finite-difference values (noise and cost); using the pricer's own derivative as the only oracle (not independent).
- **Rationale**: Exact, fast, and cross-checked three ways (bump, second difference, closed forms for par and zero-coupon bonds).

## D-019: Fast Engine = Prepare Once (Decimal) + Price Many Times (float64 NumPy)
- **Decision**: Schedules, accrued interest and the fractional period `w` come from the exact Decimal engine and are frozen into read-only float64 arrays (`PreparedBatch`). Repricing as yields move touches only NumPy. Discount factors use `exp(-(w+k) * log1p(y/f))`; rows are processed in chunks (default 65,536 bonds) so temporary memory is bounded; chunking is bit-for-bit result-neutral (tested).
- **Rejected**: Re-implementing schedule/day-count logic in float64 (would duplicate and risk diverging from the exact engine); a Python loop per bond; `(1 + y/f) ** e` (less accurate for large `e`).
- **Rationale**: The expensive, convention-heavy part is done once and exactly; the hot loop is pure arithmetic. Accuracy contract: |fast - reference| <= 1e-8 per 100 face (I10), verified by tests and bench/parity_100k.py.

## D-020: Length-Bucketed Layout Instead of One Dense Padded Matrix
- **Decision**: `BucketedBatch` groups bonds into power-of-two cash-flow-count buckets (4, 8, ..., 512) and scatters results back to the caller's order.
- **Rejected**: A single dense (N, Kmax) matrix. One 30-year monthly bond has 360 flows, so 1M rows would need ~2.9 GB of cash flows; bucketing used 274 MB for the same 1M-bond book (about 12x smaller) and padding waste is <2x per bucket.
- **Rationale**: Memory and time scale with real cash flows rather than with the longest bond.

## D-021: Vectorized Yield Solver With Flagged Failure
- **Decision**: Safeguarded Newton in `u = ln(1 + y/f)` on `ln P(u) - ln(target)` with a per-bond bracket and bisection fallback (vector analogue of D-014). Search domain is `1 + y/f >= e^-3` up to a per-bond upper limit; targets outside it return `converged=False` and a NaN yield instead of a guess; `strict=True` raises `NumericalError`.
- **Rejected**: Returning the last iterate silently; letting one bad bond abort a whole batch.
- **Rationale**: In a 100k-bond batch one distressed price must not corrupt or kill the rest, and callers must be able to tell exactly which rows failed.

## D-022: Parity Evidence Scale
- **Decision**: pytest checks I10 on 2,500 diverse bonds (fast, runs in CI); `bench/parity_100k.py` checks >= 100,000 (bond, yield) pairs against the Decimal reference on demand.
- **Rejected**: Running 100k Decimal evaluations in every CI run (several minutes on one core).
- **Rationale**: Keeps CI fast while still producing the large-sample evidence the SPEC asks for.

## D-023: Elasticity Estimator = Log-Log OLS + Seeded Pairs Bootstrap (float64)
- **Decision**: `ln Q = a + eps ln P + noise`, `eps` by OLS, 95% percentile CI from 2,000 seeded pairs-bootstrap resamples (default seed fixed, overridable). Statistics use float64 NumPy, not Decimal.
- **Rejected**: Decimal arithmetic (no benefit: the estimate is statistical, not an accounting identity); analytic OLS standard errors (assume normal homoskedastic noise; the bootstrap does not); Huber/robust regression (out of scope for the time available, listed as a limitation).
- **Rationale**: Few assumptions, vectorised (about a millisecond per fit), and reproducible. Calibration is measured, not assumed: across 300 seeds with n = 40 and noise sigma 0.2, the 95% CI covered the true elasticity 94.3% of the time; a deliberately halved interval covers 67% and fails the test band.

## D-024: Reliability Guards (extends D-006)
- **Decision**: `status="unreliable"` unless N >= 10, >= 3 distinct prices (rounded to 1e-6), (max - min)/median price > 0.1%, `eps < 0`, and the CI excludes zero. If the data cannot identify `eps` (too few points, no price variation) no number is returned (`None`); if a number exists but fails the sign or CI test it is reported with reasons and never converted into a recommendation. A degenerate bootstrap (fewer than 95% of resamples with price variation) is also flagged.
- **Rejected**: Always returning a point estimate; silently clipping eps to negative.
- **Rationale**: A confident-looking elasticity from a flat price series is the dangerous failure mode; callers get explicit reason codes instead.

## D-025: Recommendation Logic and Its Limits
- **Decision**: Without a unit cost, the revenue `exp(a) P^(1+eps)` is monotone, so the optimum is a bound: floor if `eps < -1`, cap if `eps > -1`, "indifferent" (no price) if near unit-elastic (-1 inside the CI or |eps + 1| <= 0.1). With a unit cost `c`, profit `(P - c) Q(P)` gives the interior Lerner price `P* = c eps / (1 + eps)` for `eps < -1`, clipped to [floor, cap]; for `eps >= -1` the price goes to the cap.
- **Limitations (stated, not hidden)**: constant elasticity is an assumption; observed prices are endogenous (dealers move prices with demand), so the estimate is descriptive, not causal; synthetic data only in this submission.

## D-026: Composition With Bond Duration and Convexity
- **Decision**: `yield_shift_quantity_response` takes modified duration, convexity and a yield shift, forms the second-order price ratio `1 - D dy + 0.5 C dy^2`, then the quantity ratio `ratio^eps`. It is tested against exact repricing with the reference engine.
- **Rationale**: Connects the two halves of the brief (bond pricing and demand): a yield move becomes a price move (duration/convexity), then a demand move (elasticity).


## D-027: Self-Verifying Default Command
- **Decision**: `python -m bondengine` (the Docker `CMD`) runs a demo that evaluates invariant checks (I2, I6, I9, I10, elasticity guards) and returns exit code 0 only if all pass (1 = check failed, 2 = invalid input). The benchmark lives inside the package (`bondengine.benchmark`) so the CLI and `bench/bench.py` share one implementation.
- **Rejected**: A demo that only prints numbers (a broken build could still "succeed"); keeping benchmarks outside the package (not runnable from the container entrypoint).
- **Rationale**: `docker run` doubles as a smoke test: CI fails if the container's own end-to-end verification fails.
