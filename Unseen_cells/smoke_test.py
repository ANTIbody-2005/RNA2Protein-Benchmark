#!/usr/bin/env python
"""
Minimal end-to-end check: does every model actually run?

    conda activate implement && python smoke_test.py            # the implement-env models
    conda activate tfm       && python smoke_test.py --models TabICL TabPFN_v3
    python smoke_test.py --models Seurat scLinear               # shells out to spider_gpu

Takes a few thousand PBMC cells, one random 80/20 split, fits each model once and prints the
median per-protein r. **These numbers are not benchmark results** - a single small split on a
subsample says nothing about generalisation. The point is that the plumbing works: the model
fits, returns the right shape, and lands on the right scale.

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
from common import load_dataset, score_per_protein  # noqa: E402
from models import REGISTRY, needs_for              # noqa: E402
from run_benchmark import native_target, zscore_cols  # noqa: E402

DEFAULT = ["RNA", "PCA_Ridge", "PCA_MLP", "cTPnet", "cheating"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT, choices=list(REGISTRY), metavar="MODEL")
    ap.add_argument("--dataset", default="GSE164378_PBMC")
    ap.add_argument("--n-cells", type=int, default=4000)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print(f"loading {a.dataset}, {a.n_cells} cells ...", flush=True)
    ctx = load_dataset(a.dataset, need=needs_for(a.models), max_cells=a.n_cells, seed=a.seed)
    n = ctx["n_cells"]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(n)
    n_test = int(round(n * a.test_frac))
    test_idx = np.sort(perm[:n_test])
    train_idx = np.sort(perm[n_test:])
    print(f"  {n} cells, {ctx['n_proteins']} proteins, "
          f"{len(train_idx)} train / {len(test_idx)} test (80/20)\n", flush=True)

    ok, bad = [], []
    for name in a.models:
        spec = REGISTRY[name]
        t0 = time.time()
        try:
            pred = spec.fn(ctx, train_idx, test_idx)
            assert pred.shape == (len(test_idx), ctx["n_proteins"]), \
                f"shape {pred.shape}, expected {(len(test_idx), ctx['n_proteins'])}"
            truth = native_target(ctx, spec.native)[test_idx]
            if spec.native == "log1p":
                pred, truth = zscore_cols(pred), zscore_cols(truth)
            df = score_per_protein(pred, truth, ctx["proteins"], ctx["dataset"], name)
            med = float(np.nanmedian(df.pearson))
            med_rmse = float(np.nanmedian(df.rmse))
            finite = int(df.pearson.notna().sum())
            if not np.isfinite(med):
                raise RuntimeError("median r is not finite")
            print(f"  PASS  {name:12s} median r = {med:+.3f}   median RMSE = {med_rmse:.3f}   "
                  f"{finite}/{ctx['n_proteins']} proteins   [{spec.native}]  "
                  f"{time.time() - t0:.0f}s", flush=True)
            ok.append(name)
        except Exception as exc:
            print(f"  FAIL  {name:12s} {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            if os.environ.get("SMOKE_TRACEBACK"):
                traceback.print_exc()
            bad.append(name)

    print(f"\n{len(ok)}/{len(a.models)} models ran: {', '.join(ok) if ok else '-'}")
    if bad:
        print(f"failed: {', '.join(bad)}")
        print("(set SMOKE_TRACEBACK=1 for full tracebacks; check the model's environment "
              "in models/__init__.py REGISTRY)")
        sys.exit(1)
    print("ALL REQUESTED MODELS RAN")


if __name__ == "__main__":
    main()
