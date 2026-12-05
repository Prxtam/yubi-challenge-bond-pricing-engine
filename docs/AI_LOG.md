# AI Assistance Audit Log

## 2026-12-05 (M2): Yield solver stall at deep negative yield (`y = -1.5`)
- **What was wrong**: The initial `yield_from_price` solver operated directly on `f(y) = P_dirty(y) - target_dirty` with a secant fallback lacking mandatory bracket-halving. At `y = -1.5` (`f = 2`, `target_dirty = 66,103,230.50`), `P_dirty(y)` is sharply convex near the `-f` asymptote, causing Newton steps to exit the bracket and the unguarded secant step (`flo ~ +1e14`, `fhi ~ -6.6e7`) to hug the right endpoint instead of contracting `[lo, hi]`.
- **How it was diagnosed**: Caught immediately by `test_i3_monotonicity_and_uniqueness` in `tests/invariants/test_pricing_invariants.py`, which raised `NumericalError` after 100 iterations on `y = -1.5`.
- **Fix**: Reformulated the solver in the smooth log-compounding coordinate `u = ln(1 + y/f)` solving `ln(P_dirty(u)) - ln(target_dirty) = 0` (D-014) and enforced a strict 5% interior margin plus mandatory bisection whenever bracket width does not contract by at least 50%.
- **Guard test**: `test_i3_monotonicity_and_uniqueness` (including `y = -1.5`) and `test_property_i2_roundtrip_and_i6_accrued` in `tests/property/test_pricing_property.py`.
