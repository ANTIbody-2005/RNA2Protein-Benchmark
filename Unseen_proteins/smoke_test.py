#!/usr/bin/env python
"""
Minimal check that the unseen-protein models run.

    conda activate implement && python smoke_test.py

A few thousand PBMC cells, one 80/20 split **over the protein panel** (the analogue of an 80/20
cell split for a task whose held-out unit is a protein). Prints the median per-protein r over the
held-out 20%. Not a benchmark result - one fold on a subsample.

Exit code 0 only if every requested model produced a finite median r.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# appended, not inserted: ../Unseen_cells also has a `models` module and would shadow this one
sys.path.append(os.path.join(HERE, "..", "Unseen_cells"))
from common import load_dataset, score_per_protein  # noqa: E402
from models import REGISTRY                          # noqa: E402

DEFAULT = ["RNA", "Expression_neighbors"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT, choices=list(REGISTRY))
    ap.add_argument("--dataset", default="GSE164378_PBMC")
    ap.add_argument("--n-cells", type=int, default=4000)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print(f"loading {a.dataset}, {a.n_cells} cells ...", flush=True)
    ctx = load_dataset(a.dataset, need=("hvg", "pca"), max_cells=a.n_cells, seed=a.seed)
    P = ctx["n_proteins"]
    perm = np.random.default_rng(a.seed).permutation(P)
    n_unseen = int(round(P * a.test_frac))
    unseen = np.sort(perm[:n_unseen])
    seen = np.sort(perm[n_unseen:])
    print(f"  {ctx['n_cells']} cells, {P} proteins: "
          f"{len(seen)} seen / {len(unseen)} held out (80/20 over proteins)\n", flush=True)

    ok, bad = [], []
    for name in a.models:
        spec = REGISTRY[name]
        t0 = time.time()
        try:
            pred = spec["fn"](ctx, seen, unseen)
            assert pred.shape == (ctx["n_cells"], len(unseen)), pred.shape
            df = score_per_protein(pred, ctx["Y_clr"][:, unseen], ctx["proteins"][unseen],
                                   ctx["dataset"], name)
            med = float(np.nanmedian(df.pearson))
            if not np.isfinite(med):
                raise RuntimeError("median r is not finite")
            print(f"  PASS  {name:22s} median r = {med:+.3f}   "
                  f"median RMSE = {np.nanmedian(df.rmse):.3f}   "
                  f"{int(df.pearson.notna().sum())}/{len(unseen)} proteins   "
                  f"[{spec['native']}]  {time.time() - t0:.0f}s", flush=True)
            ok.append(name)
        except Exception as exc:
            print(f"  FAIL  {name:22s} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            if os.environ.get("SMOKE_TRACEBACK"):
                traceback.print_exc()
            bad.append(name)

    print(f"\n{len(ok)}/{len(a.models)} models ran: {', '.join(ok) if ok else '-'}")
    if bad:
        print(f"failed: {', '.join(bad)}")
        sys.exit(1)
    print("ALL REQUESTED MODELS RAN")


if __name__ == "__main__":
    main()
