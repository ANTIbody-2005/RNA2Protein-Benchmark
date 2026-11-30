#!/usr/bin/env python
"""Export full-gene raw counts + the target gene list for SPIDER.   env: implement

    python export_inputs.py <dataset> <work_dir>

Writes <work_dir>/<dataset>/{counts.mtx (genes x cells, int), genes.txt, cells.txt, meta.csv, eval_genes.txt}.
Reads $R2P_DATA_DIR/processed/<dataset>.h5ad and $R2P_DATA_DIR/cognate_map.csv.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io as sio
import scipy.sparse as sp

ds, work = sys.argv[1], sys.argv[2]
DATA = os.environ["R2P_DATA_DIR"]
OUT = os.path.join(work, ds)
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
a = sc.read_h5ad(f"{DATA}/processed/{ds}.h5ad")
X = sp.csr_matrix(a.layers["counts"] if "counts" in a.layers else a.X)
X.data = np.rint(X.data)
sio.mmwrite(f"{OUT}/counts.mtx", X.T.tocoo().astype(np.int32))
open(f"{OUT}/genes.txt", "w").write("\n".join(map(str, a.var_names)) + "\n")
open(f"{OUT}/cells.txt", "w").write("\n".join(map(str, a.obs_names)) + "\n")
donor = a.obs["donor"].astype(str).values if "donor" in a.obs else np.array(["s1"] * a.n_obs)
pd.DataFrame({"cell": a.obs_names, "study": donor}).to_csv(f"{OUT}/meta.csv", index=False)
cog = pd.read_csv(f"{DATA}/cognate_map.csv")
genes = sorted(set(g for g in cog[cog.dataset == ds].gene if isinstance(g, str)))
open(f"{OUT}/eval_genes.txt", "w").write("\n".join(genes) + "\n")
print(f"{ds}: {X.shape[0]} cells x {X.shape[1]} genes | {len(genes)} target genes ({time.time() - t0:.0f}s)")
