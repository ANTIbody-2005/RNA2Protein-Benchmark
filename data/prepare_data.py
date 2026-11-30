#!/usr/bin/env python
"""Build the benchmark inputs from the standardised per-sample CITE-seq h5ad files.

    python data/prepare_data.py --h5ad-dir <dataset/02_h5ad> --out $R2P_DATA_DIR [--datasets ...]

Input  (`--h5ad-dir`): one folder per source dataset, one h5ad per sample, in the `dataset-v3`
schema (raw RNA counts in layers['counts'], raw ADT in obsm['protein_counts'], antibody->gene map
in uns['protein_map']). See data/README.md for where each dataset comes from.

Output (`--out`, the directory R2P_DATA_DIR points at):
    processed/<ds>.h5ad              QC'd cells; X = log1p CP10k; layers['counts'] raw RNA;
                                     var['highly_variable'] (2000, seurat flavour); obsm['X_pca'] (50);
                                     obsm['protein_counts'] raw ADT, full panel
    r_export/<ds>_cells.txt          cell order used everywhere
    r_export/<ds>_adt_names.txt      eval panel: proteins whose cognate gene is in the RNA matrix
    r_export/<ds>_truth_clr.npy      (cells, eval proteins) float32 CLR target
    r_export/<ds>_adt.mtx            raw ADT counts of the eval panel, proteins x cells
    r_export/<ds>_meta.csv           cell, fold, cell_type, donor, major
    cognate_map.csv                  dataset, protein, gene

Cell-type labels, folds, donors and major cell-type groups are NOT recomputed: they are read from
the frozen tables in data/splits/<ds>_meta.csv.gz, which are the exact assignments every result in
this repository was produced with (labels: author Azimuth celltype_l2 for PBMC, CellTypist
Immune_All_Low with majority voting for BM / Monocyte, Heyn atlas labels for Tonsil; folds:
StratifiedKFold(5, shuffle, seed 0) on cell_type). Re-running CellTypist / Leiden with other
package versions would give slightly different labels, and with them different folds.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmwrite

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "splits")

# benchmark name -> source folder under --h5ad-dir
SOURCES = {
    "GSE164378_PBMC": "GSE164378_PBMC",
    "GSE245108_BM": "GSE245108_BM",
    "Monocyte": "Li_Monocyte",
    "Heyn_Tonsil_CITE": "Heyn_Tonsil",
}
CELL_DATASETS = ["GSE164378_PBMC", "GSE245108_BM", "Monocyte"]   # unseen-cells benchmark
QC = {"min_genes": 200, "max_pct_mt": 15.0, "min_cells": 3}
N_HVG, N_PCS = 2000, 50


# --------------------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------------------
def norm_protein(n) -> str:
    """Antibody names drift in punctuation across samples (CD101(BB27)_TotalA vs CD101_BB27_TotalA);
    normalise before concatenating so the panels align instead of being inner-joined away."""
    return re.sub(r"[^A-Za-z0-9]+", "_", str(n)).strip("_").upper()


def seurat_clr(M) -> np.ndarray:
    """Seurat CLR, per cell (margin=1): log1p(x / exp(sum_{x>0} log1p(x) / D))."""
    M = np.asarray(M, dtype=np.float64)
    gm = np.exp(np.where(M > 0, np.log1p(M), 0.0).sum(axis=1) / M.shape[1])
    return np.log1p(M / gm[:, None])


def read_meta(ds) -> pd.DataFrame:
    return pd.read_csv(os.path.join(SPLITS, f"{ds}_meta.csv.gz"))


def write_r_export(out, ds, cells, prot_full, adt_full, eval_prots, truth, meta):
    rx = os.path.join(out, "r_export")
    os.makedirs(rx, exist_ok=True)
    with open(f"{rx}/{ds}_cells.txt", "w") as fh:
        fh.write("\n".join(cells) + "\n")
    with open(f"{rx}/{ds}_adt_names.txt", "w") as fh:
        fh.write("\n".join(eval_prots) + "\n")
    np.save(f"{rx}/{ds}_truth_clr.npy", truth.astype(np.float32))
    col = {p: i for i, p in enumerate(prot_full)}
    raw_eval = adt_full[:, [col[p] for p in eval_prots]]
    mmwrite(f"{rx}/{ds}_adt.mtx", sp.csr_matrix(raw_eval.astype(np.float64).T))
    if meta is not None:
        meta.to_csv(f"{rx}/{ds}_meta.csv", index=False)


# --------------------------------------------------------------------------------------
# PBMC / BM / Monocyte  (unseen-cells and unseen-proteins benchmarks)
# --------------------------------------------------------------------------------------
# Samples used per dataset (glob patterns under <h5ad-dir>/<source>/). GSE245108_BM: only the six
# 142-antibody samples of donors BF21 and WF26 that carry author cell-type labels.
SAMPLES = {
    "GSE164378_PBMC": ["GSE164378_PBMC.h5ad"],
    "GSE245108_BM": ["GSE245108_BM__BF21-*.h5ad", "GSE245108_BM__WF26-*.h5ad"],
    "Monocyte": ["Li_Monocyte__*.h5ad"],
}


def training_files(h5ad_dir, ds):
    out = sorted(f for pat in SAMPLES[ds] for f in glob.glob(f"{h5ad_dir}/{SOURCES[ds]}/{pat}"))
    if not out:
        raise FileNotFoundError(f"no samples for {ds} under {h5ad_dir}/{SOURCES[ds]}")
    return out


def load_samples(files):
    parts = []
    for f in files:
        a = ad.read_h5ad(f)
        a.var_names_make_unique()
        pc = a.obsm["protein_counts"]
        pc.columns = [norm_protein(c) for c in pc.columns]
        a.obsm["protein_counts"] = pc
        parts.append(a)
    pm = parts[0].uns["protein_map"].copy()
    pm.index = [norm_protein(i) for i in pm.index]
    a = parts[0] if len(parts) == 1 else ad.concat(parts, join="inner", index_unique="-", merge="first")
    if "counts" not in a.layers:
        a.layers["counts"] = a.X.copy()
    return a, pm


def qc_and_embed(a):
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    sc.pp.filter_cells(a, min_genes=QC["min_genes"])
    a = a[a.obs["pct_counts_mt"] < QC["max_pct_mt"]].copy()
    sc.pp.filter_genes(a, min_cells=QC["min_cells"])
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor="seurat")
    sc.tl.pca(a, n_comps=N_PCS, use_highly_variable=True)
    return a


def prepare_cells_dataset(ds, h5ad_dir, out):
    t0 = time.time()
    a, pm = load_samples(training_files(h5ad_dir, ds))
    n_raw = a.n_obs
    a = qc_and_embed(a)

    meta = read_meta(ds)
    missing = set(meta.cell) - set(a.obs_names)
    if missing:
        raise ValueError(f"{ds}: {len(missing)} cells of the frozen split are not in the QC'd data")
    if a.n_obs != len(meta):
        print(f"[warn] {ds}: QC kept {a.n_obs} cells, frozen split has {len(meta)}; using the split's cells")
    a = a[meta.cell.to_numpy()].copy()
    for c in ("cell_type", "donor", "major", "fold"):
        a.obs[c] = meta[c].to_numpy()

    prots = list(a.obsm["protein_counts"].columns)
    var_pos = set(a.var_names)
    gene_of = {p: pm.loc[p, "gene"] for p in prots
               if p in pm.index and isinstance(pm.loc[p, "gene"], str) and pm.loc[p, "gene"] in var_pos}
    eval_prots = [p for p in prots if p in gene_of]
    adt_full = np.asarray(a.obsm["protein_counts"].values, np.float64)
    truth = seurat_clr(adt_full)[:, [prots.index(p) for p in eval_prots]]   # CLR over the FULL panel

    proc = ad.AnnData(X=a.X, obs=a.obs[["cell_type", "donor", "major", "fold"]].copy(),
                      var=a.var[["highly_variable"]].copy(), layers={"counts": a.layers["counts"]},
                      obsm={"X_pca": a.obsm["X_pca"], "protein_counts": a.obsm["protein_counts"]})
    os.makedirs(f"{out}/processed", exist_ok=True)
    proc.write_h5ad(f"{out}/processed/{ds}.h5ad")
    write_r_export(out, ds, list(a.obs_names), prots, adt_full, eval_prots, truth, meta)
    print(f"{ds}: {n_raw} -> {a.n_obs} cells, {a.n_vars} genes, {len(prots)} proteins "
          f"({len(eval_prots)} eval)  {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame({"dataset": ds, "protein": eval_prots, "gene": [gene_of[p] for p in eval_prots]})


# --------------------------------------------------------------------------------------
# Heyn tonsil  (unseen-proteins benchmark only; one sample, no QC, all 192 proteins)
# --------------------------------------------------------------------------------------
def prepare_tonsil(h5ad_dir, out):
    ds = "Heyn_Tonsil_CITE"
    t0 = time.time()
    a = sc.read_h5ad(f"{h5ad_dir}/{SOURCES[ds]}/Heyn_Tonsil.h5ad")
    if "gene_symbol_canonical" in a.var:
        a.var_names = a.var["gene_symbol_canonical"].astype(str).values
    a.var_names_make_unique()
    counts = a.layers["counts"]
    a.X = counts.copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=N_HVG, flavor="seurat")

    pm = a.uns["protein_map"]
    raw = list(pm["raw_name"]) if "raw_name" in pm else list(pm.index)
    gene = list(pm["gene"])
    pc = a.obsm["protein_counts"]
    pc = pc if isinstance(pc, pd.DataFrame) else pd.DataFrame(pc)
    prots = [c for c in raw if c in pc.columns]
    g_of = dict(zip(raw, gene))
    A = pc[prots].to_numpy(np.float64)
    # NOTE: tonsil uses the centred-log variant (log1p, minus the per-cell mean over proteins), not
    # Seurat CLR. Kept as-is so the published unseen-protein numbers stay reproducible.
    L = np.log1p(A)
    truth = L - L.mean(1, keepdims=True)

    proc = ad.AnnData(X=a.X, obs=a.obs[["cell_type"]].copy(), var=a.var[["highly_variable"]].copy(),
                      layers={"counts": counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)})
    os.makedirs(f"{out}/processed", exist_ok=True)
    proc.write_h5ad(f"{out}/processed/{ds}.h5ad")
    write_r_export(out, ds, list(a.obs_names.astype(str)), prots, A, prots, truth, None)
    print(f"{ds}: {a.n_obs} cells, {len(prots)} proteins  {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame({"dataset": ds, "protein": prots, "gene": [g_of[p] for p in prots]})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad-dir", required=True, help="folder holding <source>/<sample>.h5ad")
    ap.add_argument("--out", default=os.environ.get("R2P_DATA_DIR"), help="default: $R2P_DATA_DIR")
    ap.add_argument("--datasets", nargs="+", default=CELL_DATASETS + ["Heyn_Tonsil_CITE"],
                    choices=list(SOURCES))
    a = ap.parse_args()
    if not a.out:
        ap.error("--out or R2P_DATA_DIR is required")
    sc.settings.verbosity = 0

    maps = [prepare_tonsil(a.h5ad_dir, a.out) if ds == "Heyn_Tonsil_CITE"
            else prepare_cells_dataset(ds, a.h5ad_dir, a.out) for ds in a.datasets]
    path = os.path.join(a.out, "cognate_map.csv")
    new = pd.concat(maps, ignore_index=True)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[~old.dataset.isin(new.dataset)], new], ignore_index=True)
    new.to_csv(path, index=False)
    print(f"wrote {path} ({len(new)} rows)")


if __name__ == "__main__":
    main()
