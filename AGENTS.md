# AGENTS.md: Working Agreement for the Developer Agent

You are the **developer**. A human (Pritam) and a senior supervisor review everything you produce. The authoritative requirements are in `docs/SPEC.md`. Read it fully before writing code.

## Non-negotiables (violations get the work rejected)
1. **No hardcoding.** No lookup tables of expected prices, no logic keyed to sample data. Code must generalize to unseen bonds, curves and data. Hidden evaluation uses out-of-sample inputs.
2. **Pin everything.** All dependencies exact (`==`), Docker base image pinned to an exact tag. Never add a dependency without stating why.
3. **Tests first.** For each milestone, write the invariant/edge-case tests from SPEC section 7-8 BEFORE the implementation, then make them pass. Never weaken or delete a test to get green. If a test seems wrong, report it instead.
4. **One command.** `make run` must build and run end-to-end on sample data in under 3 minutes. `make test` runs the full suite.
5. **Determinism.** No wall-clock time, no unseeded randomness, no reliance on dict/set ordering in pricing paths.
6. **Numerics policy** (SPEC section 4): Decimal reference engine, no intermediate rounding, rounding only at output. Do not mix float into the reference path.
7. **Do not guess finance conventions.** If a convention is ambiguous, stop and ask. List the options and your recommendation.
8. **Git:** never run git commit, git push or change git config. The human handles all commits and pushes. Never push after the submission freeze.

## Milestone protocol
Work one milestone (M0-M7 in SPEC section 10) at a time. Do not start the next until told. At the end of each milestone, reply with exactly:

```
MILESTONE: <id>
CHANGED: <files and a one-line purpose each>
TESTS: <command run> -> <pass/fail counts>, plus the invariants covered (I-numbers)
ASSUMPTIONS MADE: <anything you decided that the spec did not state>
SPEC CONCERNS: <anything in the spec you think is wrong or ambiguous>
KNOWN GAPS: <honest list of what is not done or not verified>
```

## Honesty rules
- Never claim a test passes unless you ran it and saw the output. Paste real output.
- Never invent benchmark numbers. Benchmarks must come from running `bench/bench.py` and must print the environment (CPU, RAM, Python/NumPy versions, seed).
- If you hit a bug in your own earlier work, say so plainly and explain the root cause. This is valuable: the human must document it in the AI Assistance Audit Log.

## Code standards
- Python 3.12, type hints everywhere, `ruff` and `mypy --strict` clean on `src/`.
- Pure functions and immutable data models; no global mutable state.
- Typed exceptions for invalid input (never return NaN/inf silently).
- Docstrings state the formula or convention implemented, with the day-count/compounding assumption.
- Property-based tests with `hypothesis` (seeded, derandomized in CI) alongside example-based tests.
- Keep modules small and single-purpose as laid out in SPEC section 6.

## Explain yourself
The human must defend every design decision live. For any non-obvious choice (solver bracket, rounding mode, vectorization layout, cache key), add a short comment or `docs/DECISIONS.md` entry: what you chose, what you rejected, and why.

## Logging AI mistakes
Append to `docs/AI_LOG.md` whenever you or the human discover a bug, wrong assumption or flawed logic in AI-generated code: what was wrong, how it was diagnosed, the fix, and the test that now guards it.