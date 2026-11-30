#!/usr/bin/env python
"""
Zero-shot unseen-protein benchmark: 5-fold cross-validation **over proteins**.

    conda activate implement
    python run_benchmark.py --models RNA Expression_neighbors
SPIDER and scProTrans run from their own drivers in external/ (see external/README.md).

The RNA and Expression_neighbors rows in `results/` were produced by this runner on all four
datasets; the SPIDER and scProTrans rows come from the external drivers' original runs.

The split
---------
The panel of proteins is shuffled into 5 folds. For each fold the proteins in it are treated as
never measured: the model may use the other four folds' ADT and all of the RNA, and must predict
the held-out proteins. Every cell is scored, so `n` for the per-protein Pearson r is the number
of cells, and the sample the median is taken over is the protein panel.

There is no cell-level split at all: the generalisation being tested is across the *protein*
axis, not the cell axis. A model can therefore be perfect here and useless in
`../Unseen_cells`, and vice versa.

Outputs (under --out, default ./results/rerun):
    allmethods_<model>_unseenP_per_protein.csv    dataset, protein, method, pearson, rmse, nrmse
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# appended, not inserted: ../Unseen_cells also has a `models` module and would shadow this one
sys.path.append(os.path.join(HERE, "..", "Unseen_cells"))
from common import load_dataset, score_per_protein, strata_of   # noqa: E402
from models import FIGURE_ORDER, REGISTRY            # noqa: E402

N_FOLD = 5
SEED = 0
DATASETS = ["GSE164378_PBMC", "GSE245108_BM", "Heyn_Tonsil_CITE", "Monocyte"]


def protein_folds(n_proteins: int, seed: int = SEED, n_fold: int = N_FOLD) -> np.ndarray:
    idx = np.random.default_rng(seed).permutation(n_proteins)
    chunks = np.array_split(idx, n_fold)
    out = np.empty(n_proteins, int)
    for f, ch in enumerate(chunks):
        out[ch] = f
    return out


def run_one(ctx, model_name: str, out_dir: str, log=print):
    spec = REGISTRY[model_name]
    P = ctx["n_proteins"]
    fold = protein_folds(P)
    oof = np.full((ctx["n_cells"], P), np.nan, np.float32)
    t0 = time.time()
    log(f"  {model_name} / {ctx['dataset']}: {N_FOLD} protein folds, {P} proteins")

    for f in range(N_FOLD):
        unseen = np.where(fold == f)[0]
        seen = np.where(fold != f)[0]
        try:
            pred = spec["fn"](ctx, seen, unseen)
        except Exception as exc:
            log(f"    [skip] fold {f}: {type(exc).__name__}: {str(exc)[:150]}")
            continue
        assert pred.shape == (ctx["n_cells"], len(unseen)), pred.shape
        oof[:, unseen] = pred
        log(f"    fold {f}: {len(unseen)} held-out proteins  {time.time() - t0:.0f}s")

    df = score_per_protein(oof, ctx["Y_clr"], ctx["proteins"], ctx["dataset"], model_name,
                           strata=strata_of(ctx))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"allmethods_{model_name}_unseenP_per_protein.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old[old.dataset != ctx["dataset"]], df], ignore_index=True)
    df.to_csv(path, index=False)
    log(f"    -> median r = {np.nanmedian(df[df.dataset == ctx['dataset']].pearson):.3f}  "
        f"({time.time() - t0:.0f}s)")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=FIGURE_ORDER, choices=list(REGISTRY))
    ap.add_argument("--datasets", nargs="+",
                    default=["GSE164378_PBMC", "GSE245108_BM", "Heyn_Tonsil_CITE"])
    ap.add_argument("--max-cells", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "rerun"))
    a = ap.parse_args()

    for ds in a.datasets:
        ctx = load_dataset(ds, need=("hvg", "pca"), max_cells=a.max_cells)
        print(f"\n[{ds}] {ctx['n_cells']} cells, {ctx['n_proteins']} proteins", flush=True)
        for m in a.models:
            run_one(ctx, m, a.out)


if __name__ == "__main__":
    main()
