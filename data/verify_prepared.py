#!/usr/bin/env python
"""Compare a freshly prepared data directory with a reference one (e.g. the copy the published
results were produced from).

    python data/verify_prepared.py --new $R2P_DATA_DIR --ref <reference dir>

Checks, per dataset: identical cell order, eval panel, folds/labels, raw ADT, raw RNA counts,
gene order and HVG set; numerically equal CLR target and log-normalised X; PCA equal up to the
sign of each component. Prints one line per check and exits non-zero if any fails.
"""
from __future__ import annotations

import argparse
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread

FAILED = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILED.append(name)


def lines(p):
    return open(p).read().split()


def sparse_equal(A, B, tol=0.0):
    A, B = sp.csr_matrix(A), sp.csr_matrix(B)
    if A.shape != B.shape:
        return False, f"shape {A.shape} vs {B.shape}"
    d = abs(A - B)
    m = d.max() if d.nnz else 0.0
    return m <= tol, f"max|diff|={m:.3g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--datasets", nargs="+",
                    default=["GSE164378_PBMC", "GSE245108_BM", "Monocyte", "Heyn_Tonsil_CITE"])
    a = ap.parse_args()

    for ds in a.datasets:
        print(f"== {ds}")
        rn, rr = f"{a.new}/r_export/{ds}", f"{a.ref}/r_export/{ds}"
        check("cells", lines(f"{rn}_cells.txt") == lines(f"{rr}_cells.txt"))
        check("eval panel", lines(f"{rn}_adt_names.txt") == lines(f"{rr}_adt_names.txt"))
        tn, tr = np.load(f"{rn}_truth_clr.npy"), np.load(f"{rr}_truth_clr.npy")
        tr = tr if tr.shape == tn.shape else tr.T
        check("CLR target", tn.shape == tr.shape and np.allclose(tn, tr, atol=1e-5),
              f"max|diff|={np.abs(tn - tr).max():.2g}" if tn.shape == tr.shape else f"{tn.shape} vs {tr.shape}")
        ok, d = sparse_equal(mmread(f"{rn}_adt.mtx"), mmread(f"{rr}_adt.mtx"))
        check("raw ADT (eval panel)", ok, d)
        if os.path.exists(f"{rr}_meta.csv"):
            mn, mr = pd.read_csv(f"{rn}_meta.csv"), pd.read_csv(f"{rr}_meta.csv")
            check("meta (fold/cell_type/donor/major)", mn.astype(str).equals(mr.astype(str)))

        pn, pr = ad.read_h5ad(f"{a.new}/processed/{ds}.h5ad"), ad.read_h5ad(f"{a.ref}/processed/{ds}.h5ad")
        check("obs order", list(pn.obs_names) == list(pr.obs_names))
        check("genes", list(pn.var_names) == list(pr.var_names), f"{pn.n_vars} vs {pr.n_vars}")
        if list(pn.var_names) != list(pr.var_names):
            continue
        check("HVG set", (pn.var["highly_variable"].to_numpy() == pr.var["highly_variable"].to_numpy()).all())
        ok, d = sparse_equal(pn.X, pr.X, tol=1e-5)
        check("log-normalised X", ok, d)
        ok, d = sparse_equal(pn.layers["counts"], pr.layers["counts"])
        check("raw RNA counts", ok, d)
        if "X_pca" in pr.obsm:
            A, B = np.asarray(pn.obsm["X_pca"]), np.asarray(pr.obsm["X_pca"])
            c = np.array([abs(np.corrcoef(A[:, k], B[:, k])[0, 1]) for k in range(B.shape[1])])
            check("PCA (|r| per component)", c.min() > 0.999, f"min={c.min():.5f}")

    if os.path.exists(f"{a.new}/cognate_map.csv"):
        ref = f"{a.ref}/cognate_map.csv"
        ref = ref if os.path.exists(ref) else f"{a.ref}/baseline_results/baseline_per_protein.csv"
        key = ["dataset", "protein", "gene"]
        n = pd.read_csv(f"{a.new}/cognate_map.csv")[key].drop_duplicates()
        r = pd.read_csv(ref)[key].drop_duplicates()
        r = r[r.dataset.isin(n.dataset)]
        m = n.merge(r, how="outer", indicator=True)
        check("cognate map", (m["_merge"] == "both").all(), f"{(m['_merge'] != 'both').sum()} mismatched rows")

    print("\nALL CHECKS PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
