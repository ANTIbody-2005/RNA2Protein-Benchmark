#!/usr/bin/env python
"""
Full unseen-cells benchmark: every model x every scenario x every dataset.

    conda activate implement
    python run_benchmark.py --models RNA PCA_Ridge PCA_MLP cTPnet cheating --scenarios 5fold
    python run_benchmark.py --models Seurat scLinear      # needs `spider_gpu` on PATH via RSCRIPT
    conda activate tfm && python run_benchmark.py --models TabICL TabPFN_v3

Every number in `results/per_protein_all_scenarios.csv` with source `rerun` was produced by this
runner (cTP-net and sciPENN on PBMC / BM are the original runs' saved predictions, re-scored; see
the README). The five slowest models - Seurat, scLinear, totalVI, TabICL, TabPFN_v3 - over three
datasets x four scenarios took about 16 h on one RTX 4500 Ada (24 GB) with Seurat/scLinear on the
CPU alongside; the single longest unit is totalVI on the PBMC donor x cell-type holdout (~2.6 h).
Use `smoke_test.py` to check the plumbing, then run one (model, scenario, dataset) at a time.

Out-of-fold assembly: for each split group the model is fitted on `~hide` and predicts on
`score`; the predictions are written into a per-cell matrix, so every cell is predicted exactly
once per scenario and the per-protein score is computed once over all cells.

Outputs, per (dataset, scenario, model):
    <out>/allmethods_<model>_<scenario>_per_protein.csv   dataset, protein, method, pearson, rmse, nrmse
    <out>/preds/<model>_<scenario>_<dataset>.f32          the OOF matrix (only with --save-preds)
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
from common import DATASETS, clr, load_dataset, score_per_protein, strata_of  # noqa: E402
from models import FIGURE_ORDER, REGISTRY, needs_for               # noqa: E402
from splits import SCENARIOS, SCENARIO_LABEL, make_splits          # noqa: E402


def native_target(ctx, native: str):
    """The truth a model is scored against, on the model's own output scale."""
    if native in ("clr", "lognorm_rna"):
        return ctx["Y_clr"]
    if native == "log1p":
        raw = ctx["Y_raw"].astype(np.float64)
        cp = raw / np.maximum(raw.sum(1, keepdims=True), 1) * 1e4
        Z = np.log1p(cp)
        mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0)
        return ((Z - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)
    if native == "log1p_raw":                          # totalVI: log1p of raw ADT counts
        return np.log1p(np.maximum(ctx["Y_raw"].astype(np.float64), 0)).astype(np.float32)
    raise ValueError(f"unknown native scale {native!r}")


def native_prediction(oof, native: str):
    """The prediction on the same scale as `native_target`."""
    if native == "log1p":
        return zscore_cols(oof)
    if native == "log1p_raw":                          # denoised counts -> log1p
        return np.log1p(np.clip(oof, 0, None)).astype(np.float32)
    return oof


def zscore_cols(M):
    mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
    return (M - mu) / np.where(sd > 0, sd, 1)


def run_one(ctx, model_name: str, scenario: str, out_dir: str, save_preds=False, log=print):
    spec = REGISTRY[model_name]
    groups = make_splits(ctx, scenario)
    n, P = ctx["n_cells"], ctx["n_proteins"]
    oof = np.full((n, P), np.nan, np.float32)
    t0 = time.time()
    log(f"  {model_name} / {SCENARIO_LABEL[scenario]} / {ctx['dataset']}: {len(groups)} groups")

    for gi, (gid, hide, score) in enumerate(groups):
        train_idx = np.where(~hide)[0]
        test_idx = np.where(score)[0]
        ctx["_group_index"] = gi                       # lets a model seed per group (totalVI)
        try:
            pred = spec.fn(ctx, train_idx, test_idx)
        except Exception as exc:                       # one bad block must not lose the sweep
            log(f"    [skip] group {gi + 1}/{len(groups)} ({gid}): "
                f"{type(exc).__name__}: {str(exc)[:120]}")
            continue
        assert pred.shape == (len(test_idx), P), (pred.shape, (len(test_idx), P))
        oof[test_idx] = pred
        if (gi + 1) % 5 == 0 or gi + 1 == len(groups):
            log(f"    group {gi + 1}/{len(groups)} ({gid})  {time.time() - t0:.0f}s")

    target = native_target(ctx, spec.native)
    pred = native_prediction(oof, spec.native)
    truth = zscore_cols(target) if spec.native == "log1p" else target
    df = score_per_protein(pred, truth, ctx["proteins"], ctx["dataset"], model_name,
                           strata=strata_of(ctx))
    df.insert(0, "scenario", scenario)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"allmethods_{model_name}_{scenario}_per_protein.csv")
    if os.path.exists(path):                            # accumulate across datasets
        old = pd.read_csv(path)
        df = pd.concat([old[old.dataset != ctx["dataset"]], df], ignore_index=True)
    df.to_csv(path, index=False)
    if save_preds:
        pdir = os.path.join(out_dir, "preds")
        os.makedirs(pdir, exist_ok=True)
        oof.astype("<f4").tofile(os.path.join(pdir, f"{model_name}_{scenario}_{ctx['dataset']}.f32"))
    med = np.nanmedian(df[df.dataset == ctx["dataset"]].pearson)
    log(f"    -> median r = {med:.3f}   ({time.time() - t0:.0f}s)")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=FIGURE_ORDER,
                    choices=list(REGISTRY), metavar="MODEL")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--datasets", nargs="+", default=["GSE164378_PBMC", "GSE245108_BM"],
                    choices=DATASETS)
    ap.add_argument("--max-cells", type=int, default=None,
                    help="subsample cells - for testing only, it changes the numbers")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "rerun"))
    a = ap.parse_args()

    envs = {REGISTRY[m].env for m in a.models}
    if len(envs) > 1:
        print(f"NOTE: the requested models span several environments {sorted(envs)}. "
              f"Run one environment at a time.", flush=True)

    for ds in a.datasets:
        ctx = load_dataset(ds, need=needs_for(a.models), max_cells=a.max_cells)
        print(f"\n[{ds}] {ctx['n_cells']} cells, {ctx['n_proteins']} proteins", flush=True)
        for scenario in a.scenarios:
            for m in a.models:
                run_one(ctx, m, scenario, a.out, save_preds=a.save_preds)


if __name__ == "__main__":
    main()
