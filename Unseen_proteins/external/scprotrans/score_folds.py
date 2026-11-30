#!/usr/bin/env python
"""Score scProTrans fold predictions against the CLR target.   env: implement

    python score_folds.py <dataset> <work_dir> <out_csv>

prediction.csv is (test proteins x cells) in scProTrans's log-CP10k space, not CLR: Pearson r is
comparable across methods, RMSE / NRMSE are not.
"""
import os
import sys

import numpy as np
import pandas as pd

ds, work, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
RX = f"{os.environ['R2P_DATA_DIR']}/r_export"
an = open(f"{RX}/{ds}_adt_names.txt").read().split()
cells = open(f"{RX}/{ds}_cells.txt").read().split()
cidx = {c: i for i, c in enumerate(cells)}
pidx = {p: i for i, p in enumerate(an)}
Y = np.load(f"{RX}/{ds}_truth_clr.npy")
Y = Y if Y.shape[1] == len(an) else Y.T
sdY = Y.std(0)


def pear(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.nan if ok.sum() < 2 or x[ok].std() == 0 or y[ok].std() == 0 else float(np.corrcoef(x[ok], y[ok])[0, 1])


def rmse(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.nan if not ok.any() else float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


rows = []
for k in range(5):
    f = f"{work}/{ds}_fold{k}/prediction.csv"
    if not os.path.exists(f):
        print(f"fold {k}: missing")
        continue
    pred = pd.read_csv(f, index_col=0)
    sub = [c for c in pred.columns if c in cidx]
    ri = [cidx[c] for c in sub]
    for p in pred.index:
        if p in pidx:
            x = pred.loc[p, sub].to_numpy(float)
            y = Y[ri, pidx[p]]
            rm = rmse(x, y)
            rows.append((ds, p, "scProTrans", pear(x, y), rm, rm / sdY[pidx[p]] if sdY[pidx[p]] > 0 else np.nan))
new = pd.DataFrame(rows, columns=["dataset", "protein", "method", "pearson", "rmse", "nrmse"]).drop_duplicates(
    ["dataset", "protein"])
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
if os.path.exists(out_csv):
    new = pd.concat([pd.read_csv(out_csv), new]).drop_duplicates(["dataset", "protein", "method"], keep="last")
new.to_csv(out_csv, index=False)
print(f"{ds}: {int((new.dataset == ds).sum())} proteins, median r={new[new.dataset == ds].pearson.median():.3f}")
