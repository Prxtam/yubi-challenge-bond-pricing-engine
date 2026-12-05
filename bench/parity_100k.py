"""One-off I10 evidence: fast engine vs exact Decimal engine on >= 100k (bond, yield) pairs.

Run:  PYTHONPATH=src python bench/parity_100k.py [--bonds 5000] [--yields-per-bond 20]
Takes a few minutes because the Decimal reference is the slow side by design.
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np

from bondengine.engine.fast import BucketedBatch, price_batch
from bondengine.engine.reference import prepare_bond_pricing, price_prepared_and_derivative
from bondengine.synthetic import DEFAULT_SEED, random_bond_cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonds", type=int, default=5000)
    ap.add_argument("--yields-per-bond", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=1, help="vary to cover new yields")
    args = ap.parse_args()
    cases = random_bond_cases(args.bonds)
    prepared = [prepare_bond_pricing(c.term_sheet, c.settlement_date) for c in cases]
    faces = np.array([float(c.term_sheet.face_value) for c in cases])
    batch = BucketedBatch.from_prepared(prepared, faces.tolist())
    rng = random.Random(DEFAULT_SEED + args.seed_offset)
    worst = 0.0
    pairs = 0
    for _ in range(args.yields_per_bond):
        ys = [c.yield_rate.__class__(rng.randrange(-100, 2500)) / 10000 for c in cases]
        got = price_batch(batch, np.array([float(v) for v in ys])).dirty
        ref = np.array(
            [
                float(price_prepared_and_derivative(p, v)[0])
                for p, v in zip(prepared, ys, strict=True)
            ]
        )
        err = np.abs(got - ref) * 100.0 / faces
        worst = max(worst, float(err.max()))
        pairs += len(cases)
    print(json.dumps({"pairs": pairs, "max_abs_err_per_100_face": worst, "tolerance": 1e-8}))


if __name__ == "__main__":
    main()
