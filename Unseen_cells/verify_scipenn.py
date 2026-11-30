#!/usr/bin/env python
"""Re-run sciPENN on a few held-out groups and compare with the saved predictions of the original
benchmark run (preds/sciPENN_pred_log1p_<split>_<dataset>.f32).

    python Unseen_cells/verify_scipenn.py --dataset GSE245108_BM --split 5fold --groups 0 1 \
        --old-preds $R2P_DATA_DIR/baseline_results/preds

Reports, per group and pooled over the groups:
  * median per-protein Pearson r vs truth (log1p CP10K) - old run vs new run
  * median per-protein correlation between the old and the new prediction
sciPENN training is stochastic, so the check is agreement within run-to-run noise, not identity.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import load_dataset, pearson  # noqa: E402
from models import deep  # noqa: E402
from splits import make_splits  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="GSE245108_BM")
    ap.add_argument("--split", default="5fold")
    ap.add_argument("--groups", type=int, nargs="+", default=[0])
    ap.add_argument("--old-preds", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "verify_scipenn.csv"))
    a = ap.parse_args()

    ctx = load_dataset(a.dataset, need=("counts", "scipenn"), use_cache=False)
    N, P = ctx["n_cells"], ctx["n_proteins"]
    old = np.fromfile(f"{a.old_preds}/sciPENN_pred_log1p_{a.split}_{a.dataset}.f32", "<f4")
    assert old.size == N * P, f"old preds size {old.size} != {N}x{P}"
    old = old.reshape(N, P)

    full = list(ctx["proteins_full"])
    ev = [full.index(p) for p in ctx["proteins"]]
    raw = ctx["Y_raw_full"][:, ev].astype(np.float64)
    truth = np.log1p(raw / np.maximum(raw.sum(1, keepdims=True), 1) * 1e4)

    groups = make_splits(ctx, a.split)
    rows = []
    for g in a.groups:
        gid, hide, score = groups[g]
        train_idx, test_idx = np.where(~hide)[0], np.where(score)[0]
        t0 = time.time()
        new = deep.scipenn(ctx, train_idx, test_idx)
        dt = time.time() - t0
        o = old[test_idx]
        r_old = np.array([pearson(o[:, j], truth[test_idx, j]) for j in range(P)])
        r_new = np.array([pearson(new[:, j], truth[test_idx, j]) for j in range(P)])
        r_on = np.array([pearson(o[:, j], new[:, j]) for j in range(P)])
        rows.append((gid, len(train_idx), len(test_idx), np.nanmedian(r_old), np.nanmedian(r_new),
                     np.nanmedian(np.abs(r_new - r_old)), np.nanmedian(r_on), dt))
        print(f"[{a.dataset}/{a.split}/{gid}] n_test={len(test_idx)}  median r old={rows[-1][3]:.3f} "
              f"new={rows[-1][4]:.3f}  median|dr|={rows[-1][5]:.3f}  r(old,new)={rows[-1][6]:.3f}  "
              f"{dt:.0f}s", flush=True)

    import pandas as pd
    df = pd.DataFrame(rows, columns=["group", "n_train", "n_test", "median_r_old", "median_r_new",
                                     "median_abs_dr", "median_r_old_vs_new", "seconds"])
    df.insert(0, "split", a.split)
    df.insert(0, "dataset", a.dataset)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        prev = prev[~((prev.dataset == a.dataset) & (prev.split == a.split) & prev.group.isin(df.group))]
        df = pd.concat([prev, df], ignore_index=True)
    df.to_csv(a.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
