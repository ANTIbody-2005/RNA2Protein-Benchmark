#!/usr/bin/env python
"""Score SPIDER's predictions against the CLR target.   env: implement

    python score_spider.py <work_dir> <out_csv> <dataset> [<dataset> ...]

Reads <work_dir>/<dataset>_out/all_unseen_proteins_predicted.csv (cells x target genes).
"""
import os
import sys

import numpy as np
import pandas as pd

work, out_csv, datasets = sys.argv[1], sys.argv[2], sys.argv[3:]
DATA = os.environ["R2P_DATA_DIR"]
RX = f"{DATA}/r_export"


def pear(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or x[ok].std() == 0 or y[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def rmse(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return np.nan if not ok.any() else float(np.sqrt(np.mean((x[ok] - y[ok]) ** 2)))


cog = pd.read_csv(f"{DATA}/cognate_map.csv")
rows = []
for ds in datasets:
    f = f"{work}/{ds}_out/all_unseen_proteins_predicted.csv"
    if not os.path.exists(f):
        print("MISSING", f)
        continue
    pred = pd.read_csv(f, index_col=0)
    an = open(f"{RX}/{ds}_adt_names.txt").read().split()
    cells = open(f"{RX}/{ds}_cells.txt").read().split()
    Y = np.load(f"{RX}/{ds}_truth_clr.npy")
    Y = Y if Y.shape[1] == len(an) else Y.T
    sdY = Y.std(0)
    gene_of = dict(zip(cog[cog.dataset == ds].protein, cog[cog.dataset == ds].gene))
    pred = pred.reindex(cells)
    n = 0
    for j, p in enumerate(an):
        g = gene_of.get(p)
        if not isinstance(g, str) or g not in pred.columns:
            continue
        x = pred[g].to_numpy(float)
        rm = rmse(x, Y[:, j])
        rows.append((ds, p, "SPIDER", pear(x, Y[:, j]), rm, rm / sdY[j] if sdY[j] > 0 else np.nan))
        n += 1
    print(f"{ds}: scored {n}/{len(an)} proteins")
new = pd.DataFrame(rows, columns=["dataset", "protein", "method", "pearson", "rmse", "nrmse"])
if os.path.exists(out_csv):
    new = pd.concat([pd.read_csv(out_csv), new]).drop_duplicates(["dataset", "protein", "method"], keep="last")
new.to_csv(out_csv, index=False)
print("median r:", new.groupby("dataset").pearson.median().round(3).to_dict())
