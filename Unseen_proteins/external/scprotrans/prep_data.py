#!/usr/bin/env python
"""Build a scProTrans input directory for one dataset.   env: implement

    python prep_data.py <dataset> <out_dir>

<out_dir>/{rna.csv (raw counts, 20k cells x 4000 HVG), protein.csv (raw ADT, eval panel),
fold_map.csv (protein 5-fold = the benchmark's own: array_split of permutation(seed 0))}.
scProTrans cannot take the full cell set, so a fixed 20k-cell subsample (seed 0) is used and
scoring is done on those cells.
"""
import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io as sio
import scipy.sparse as sp

ds, out = sys.argv[1], sys.argv[2]
DATA = os.environ["R2P_DATA_DIR"]
NSUB, NHVG = 20000, 4000
os.makedirs(out, exist_ok=True)
sc.settings.verbosity = 0

a = sc.read_h5ad(f"{DATA}/processed/{ds}.h5ad")
an = np.array(open(f"{DATA}/r_export/{ds}_adt_names.txt").read().split())
rx_cells = np.array(open(f"{DATA}/r_export/{ds}_cells.txt").read().split())
P = np.asarray(sio.mmread(f"{DATA}/r_export/{ds}_adt.mtx").todense()).T          # cells x proteins
rxpos = {c: i for i, c in enumerate(rx_cells)}
common = np.array([c for c in a.obs_names.astype(str) if c in rxpos])
rng = np.random.default_rng(0)
common = common[np.sort(rng.choice(len(common), min(NSUB, len(common)), replace=False))]
a = a[common].copy()
cells = a.obs_names.astype(str).values
Psub = P[[rxpos[c] for c in cells]]

counts = a.layers["counts"]
cnt = a.copy()
cnt.X = counts.copy()
sc.pp.normalize_total(cnt, target_sum=1e4)
sc.pp.log1p(cnt)
sc.pp.highly_variable_genes(cnt, n_top_genes=NHVG, flavor="seurat")
hvg = cnt.var_names[cnt.var.highly_variable].astype(str).values
C = counts[:, [a.var_names.get_loc(g) for g in hvg]]
C = np.asarray(C.todense() if sp.issparse(C) else C)

pd.DataFrame(C, index=cells, columns=hvg).to_csv(f"{out}/rna.csv")
pd.DataFrame(Psub, index=cells, columns=an).to_csv(f"{out}/protein.csv")
fold = {p: f for f, ch in enumerate(np.array_split(np.random.default_rng(0).permutation(len(an)), 5))
        for p in an[ch]}
pd.DataFrame({"protein": an, "fold": [fold[p] for p in an]}).to_csv(f"{out}/fold_map.csv", index=False)
print(f"{ds}: {len(cells)} cells, {len(hvg)} genes, {len(an)} proteins -> {out}")
