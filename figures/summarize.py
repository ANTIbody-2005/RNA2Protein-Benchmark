#!/usr/bin/env python
"""Medians with bootstrap confidence intervals, and paired comparisons against the best method.

    python figures/summarize.py        # rewrites */results/median_*.csv from the per-protein tables

For every (scenario, dataset, metric):
  * median over proteins, with a 95 % percentile-bootstrap CI (proteins resampled, B = 2000);
  * the best method (highest median; the Cheating oracle is never "best"), and for every other
    method the paired-bootstrap CI of  median(method) - median(best)  over the proteins both score.
    `tied_with_best` = that CI includes 0: the data cannot separate the method from the best one.

Proteins are the resampling unit because the per-protein score is the unit the medians are
taken over. This captures protein-panel sampling only, not training-seed variance.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 2000
SEED = 0
NOT_RANKED = {"cheating"}                  # an oracle, not a method
RANKED_METRICS = ("pearson", "pearson_within")


def _boot_idx(n, rng):
    return rng.integers(0, n, size=(B, n))


def summarize(df: pd.DataFrame, keys: list[str], metrics: tuple[str, ...]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    out = []
    for kv, g in df.groupby(keys, sort=False):
        kv = kv if isinstance(kv, tuple) else (kv,)
        for metric in metrics:
            if metric not in g or g[metric].isna().all():
                continue
            wide = g.pivot_table(index="protein", columns="method", values=metric)
            meds = {}
            for m in wide.columns:
                x = wide[m].dropna().to_numpy()
                if len(x) < 5:
                    continue
                bs = np.median(x[_boot_idx(len(x), rng)], axis=1)
                meds[m] = np.median(x)
                out.append(dict(zip(keys, kv), method=m, metric=metric, median=np.median(x),
                                ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                                n_proteins=len(x)))
            if metric not in RANKED_METRICS:
                continue
            cand = {m: v for m, v in meds.items() if m not in NOT_RANKED}
            if not cand:
                continue
            best = max(cand, key=cand.get)
            for rec in out[-len(meds):]:
                m = rec["method"]
                if m == best or m in NOT_RANKED:
                    rec.update(best=best, diff_vs_best=0.0 if m == best else np.nan)
                    if m == best:
                        rec.update(diff_lo=0.0, diff_hi=0.0, tied_with_best=True)
                    continue
                pair = wide[[m, best]].dropna().to_numpy()
                idx = _boot_idx(len(pair), rng)
                d = np.median(pair[:, 0][idx], axis=1) - np.median(pair[:, 1][idx], axis=1)
                lo, hi = np.percentile(d, [2.5, 97.5])
                rec.update(best=best, diff_vs_best=np.median(pair[:, 0]) - np.median(pair[:, 1]),
                           diff_lo=lo, diff_hi=hi, tied_with_best=bool(hi >= 0))
    return pd.DataFrame(out)


def main():
    uc = pd.read_csv(os.path.join(ROOT, "Unseen_cells", "results", "per_protein_all_scenarios.csv"))
    s = summarize(uc, ["scenario", "dataset"], ("pearson", "pearson_within", "rmse", "nrmse"))
    s.to_csv(os.path.join(ROOT, "Unseen_cells", "results", "median_by_scenario.csv"), index=False)

    up = pd.read_csv(os.path.join(ROOT, "Unseen_proteins", "results", "per_protein_unseenP.csv"))
    s2 = summarize(up, ["dataset"], ("pearson", "pearson_within", "rmse"))
    s2.to_csv(os.path.join(ROOT, "Unseen_proteins", "results", "median_unseenP.csv"), index=False)
    print(f"wrote {len(s)} + {len(s2)} rows")


if __name__ == "__main__":
    main()
