#!/usr/bin/env python
"""Shared pieces for the unseen-cells benchmark: paths, metrics, CLR, dataset loading."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

# Root of the prepared benchmark data (see data/README.md). Set R2P_DATA_DIR to the directory
# that holds processed/, r_export/ and baseline_results/.
BENCH = os.environ.get("R2P_DATA_DIR")
if not BENCH:
    raise RuntimeError("Set R2P_DATA_DIR to the prepared benchmark data directory (see data/README.md).")
RX = f"{BENCH}/r_export"
PROC = f"{BENCH}/processed"
RES = f"{BENCH}/baseline_results"

DATASETS = ["GSE164378_PBMC", "GSE245108_BM", "Monocyte"]

# Environments without scanpy (`tfm`, `tfm_pfn`) cannot open the h5ad. `load_dataset` therefore
# writes a plain-numpy cache the first time it runs under `implement`, and reads it everywhere
# else. This mirrors what the original benchmark did with cache/pbmc_hvg_X.npy.
# Kept next to the data it was built from, so switching R2P_DATA_DIR never reuses a stale cache.
CACHE_DIR = os.environ.get("R2P_CACHE_DIR", os.path.join(BENCH, "cache"))


# --------------------------------------------------------------------------------------
# metrics - identical to the ones used throughout the original benchmark
# --------------------------------------------------------------------------------------
def pearson(x, y) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or x[m].std() == 0 or y[m].std() == 0:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def rmse(x, y) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return np.nan if not m.any() else float(np.sqrt(np.mean((x[m] - y[m]) ** 2)))


MIN_STRATUM_CELLS = 50


def strata_of(ctx):
    """Cell strata for the within-cell-type metric: major cell type x donor."""
    if ctx.get("major") is None:
        return None
    donor = ctx["donor"] if ctx.get("donor") is not None else np.full(ctx["n_cells"], "-")
    return np.char.add(np.char.add(np.asarray(ctx["major"], str), "|"), np.asarray(donor, str))


def pearson_within(pred, truth, strata, min_cells=MIN_STRATUM_CELLS):
    """Per-protein Pearson r computed INSIDE each stratum (major cell type x donor), averaged over
    strata weighted by cell count. Strata with < min_cells scored cells, or where the prediction
    or the truth is constant, are skipped for that protein.

    The pooled r of `score_per_protein` mixes two things: getting each cell type's mean level
    right, and ranking cells within a cell type. This metric keeps only the second.
    """
    P = pred.shape[1]
    num = np.zeros(P)
    den = np.zeros(P)
    ok_rows = np.isfinite(pred).all(1) & np.isfinite(truth).all(1)
    for s in pd.unique(strata):
        m = (strata == s) & ok_rows
        n = int(m.sum())
        if n < min_cells:
            continue
        A = pred[m].astype(np.float64)
        B = truth[m].astype(np.float64)
        A -= A.mean(0)
        B -= B.mean(0)
        d = np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (A * B).sum(0) / d
        good = np.isfinite(r) & (d > 1e-12)
        num[good] += n * r[good]
        den[good] += n
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def score_per_protein(pred, truth, proteins, dataset, method, strata=None):
    """(n_cells, n_proteins) prediction vs truth -> the standard per-protein table.

    pearson         pooled over every scored cell (as in the original benchmark)
    pearson_within  inside each major-cell-type x donor stratum, cell-weighted (if `strata`)
    nrmse           RMSE / per-protein sd of the truth, so dynamic ranges are comparable
    """
    sd = np.nanstd(truth, 0)
    pw = pearson_within(pred, truth, strata) if strata is not None else np.full(len(proteins), np.nan)
    rows = []
    for j, p in enumerate(proteins):
        rows.append(dict(dataset=dataset, protein=p, method=method,
                         pearson=pearson(pred[:, j], truth[:, j]),
                         pearson_within=pw[j],
                         rmse=rmse(pred[:, j], truth[:, j]),
                         nrmse=(rmse(pred[:, j], truth[:, j]) / sd[j]) if sd[j] > 0 else np.nan))
    return pd.DataFrame(rows)


def clr(M, axis=1):
    """Seurat-style centred log ratio across the protein panel of each cell."""
    M = np.asarray(M, np.float64)
    L = np.log1p(M)
    return (L - L.mean(axis=axis, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def _cache_path(dataset):
    return os.path.join(CACHE_DIR, f"{dataset}_arrays.npz")


def _try_cache(dataset, need):
    """Load the numpy cache if it exists and covers everything `need` asks for."""
    path = _cache_path(dataset)
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    if any(k == "counts" or k == "raw_adt" for k in need) and "counts_data" not in z:
        return None
    if "hvg" in need and "X_hvg" not in z:
        return None
    if "pca" in need and "X_pca" not in z:
        return None
    if "scipenn" in need and "Y_raw_full" not in z:
        return None
    out ={k: z[k] for k in z.files if not k.startswith("counts_")}
    if "counts_data" in z:
        out["counts"] = sp.csr_matrix((z["counts_data"], z["counts_indices"], z["counts_indptr"]),
                                      shape=tuple(z["counts_shape"]))
    for k in ("dataset",):
        out[k] = str(out[k])
    out["cognate"] = dict(zip(out.pop("cognate_proteins"), out.pop("cognate_cols").astype(int)))
    out["n_cells"] = int(out["n_cells"])
    out["n_proteins"] = int(out["n_proteins"])
    return out


def _write_cache(ctx):
    os.makedirs(CACHE_DIR, exist_ok=True)
    d = {k: v for k, v in ctx.items()
         if k not in ("counts", "cognate", "_lognorm_cache") and v is not None}
    d["cognate_proteins"] = np.array(list(ctx["cognate"]), dtype=object)
    d["cognate_cols"] = np.array(list(ctx["cognate"].values()), dtype=np.int64)
    if "counts" in ctx:
        C = ctx["counts"].tocsr()
        d.update(counts_data=C.data, counts_indices=C.indices,
                 counts_indptr=C.indptr, counts_shape=np.array(C.shape))
    np.savez_compressed(_cache_path(ctx["dataset"]), **d)


def _subsample(ctx, max_cells, seed):
    """Keep a random subset of cells, consistently across every per-cell array."""
    n = ctx["n_cells"]
    if max_cells is None or n <= max_cells:
        return ctx
    keep = np.sort(np.random.default_rng(seed).choice(n, max_cells, replace=False))
    for k in ("cells", "major", "donor", "fold", "Y_clr", "Y_raw", "Y_raw_full", "X_hvg", "X_pca",
              "subset_index"):
        if ctx.get(k) is not None:
            ctx[k] = ctx[k][keep]
    if ctx.get("counts") is not None:
        ctx["counts"] = ctx["counts"][keep]
    ctx["n_cells"] = len(keep)
    ctx.pop("_lognorm_cache", None)
    return ctx


def load_dataset(dataset: str, need=("hvg", "pca"), max_cells: int | None = None, seed: int = 0,
                 use_cache: bool = True):
    """Everything a model in this package might need, in one dict.

    Keys
        cells, proteins, genes        identifiers
        Y_clr    (n, P) float32       observed ADT, Seurat CLR - the scoring target for most models
        Y_raw    (n, P) float32       observed raw ADT counts (needed by totalVI / sciPENN)
        X_hvg    (n, H) float32       log-normalised RNA over the 2000 HVGs (the model input)
        X_pca    (n, 50) float32      the dataset's RNA PCA (neighbour graph for the oracle)
        counts   (n, G) csr           raw RNA counts (needed by totalVI / sciPENN)
        major, donor, fold            grouping vectors for the four scenarios
        cognate  dict protein -> gene column index in `genes`
    """
    if use_cache:
        cached = _try_cache(dataset, need)
        if cached is not None:
            return _subsample(cached, max_cells, seed)

    import scanpy as sc
    from scipy.io import mmread

    cells = [ln.strip() for ln in open(f"{RX}/{dataset}_cells.txt")]
    proteins = [ln.strip() for ln in open(f"{RX}/{dataset}_adt_names.txt")]
    n, P = len(cells), len(proteins)

    Y = np.load(f"{RX}/{dataset}_truth_clr.npy")
    Y = (Y if Y.shape == (n, P) else Y.T).astype(np.float32)

    out = dict(dataset=dataset, cells=np.array(cells), proteins=np.array(proteins), Y_clr=Y)
    meta_path = f"{RX}/{dataset}_meta.csv"
    if os.path.exists(meta_path):
        meta = pd.read_csv(meta_path).set_index("cell").reindex(cells)
        out.update(major=meta["major"].astype(str).to_numpy(),
                   donor=meta["donor"].astype(str).to_numpy(),
                   fold=meta["fold"].to_numpy() if "fold" in meta else None)
    else:
        # Tonsil is used by the unseen-protein benchmark only, which needs no cell grouping.
        out.update(major=None, donor=None, fold=None)

    adata = sc.read_h5ad(f"{PROC}/{dataset}.h5ad")
    assert list(adata.obs_names) == cells, f"{dataset}: cell order mismatch"
    out["subset_index"] = np.arange(n)

    out["genes"] = adata.var_names.astype(str).to_numpy()
    if "hvg" in need:
        hv = adata.var["highly_variable"].to_numpy()
        Xh = adata.X[:, hv]
        out["X_hvg"] = np.asarray(Xh.todense() if sp.issparse(Xh) else Xh, np.float32)
        out["hvg_mask"] = hv
    if "pca" in need and "X_pca" in adata.obsm:
        out["X_pca"] = np.asarray(adata.obsm["X_pca"], np.float32)
    if "counts" in need:
        C = adata.layers["counts"]
        out["counts"] = C.tocsr() if sp.issparse(C) else sp.csr_matrix(C)
    if "raw_adt" in need:
        A = mmread(f"{RX}/{dataset}_adt.mtx").T.tocsr()
        out["Y_raw"] = np.asarray(A.todense(), np.float32)
    if "scipenn" in need:
        # sciPENN is trained exactly as in the original benchmark run: on the 5000 genes with the
        # highest variance of the log-normalised RNA over ALL genes (not only the 2000 HVGs), and
        # on the FULL raw ADT panel (prediction is subset to the eval panel afterwards).
        # Variance is computed per column block on dense float32, which gives the same values as
        # the original `Xln.var(0)` on the full dense matrix.
        X = adata.X.tocsc() if sp.issparse(adata.X) else adata.X
        var = np.empty(X.shape[1], np.float32)
        for s in range(0, X.shape[1], 2000):
            blk = X[:, s:s + 2000]
            blk = np.asarray(blk.todense() if sp.issparse(blk) else blk, np.float32)
            var[s:s + 2000] = blk.var(0)
        out["sci_gene_idx"] = np.argsort(-var)[:5000]
        pdf = adata.obsm["protein_counts"]
        out["proteins_full"] = np.array(list(pdf.columns))
        out["Y_raw_full"] = np.asarray(pdf.values, np.float32)

    cog = f"{BENCH}/cognate_map.csv"
    if not os.path.exists(cog):                       # layout of the original project directory
        cog = f"{RES}/baseline_per_protein.csv"
    bp = pd.read_csv(cog)
    bp = bp[bp.dataset == dataset].drop_duplicates("protein")
    vidx = {g: i for i, g in enumerate(out["genes"])}
    out["cognate"] = {p: vidx[g] for p, g in zip(bp.protein, bp.gene)
                      if isinstance(g, str) and g in vidx}
    out["n_cells"], out["n_proteins"] = n, P
    if use_cache:
        try:
            _write_cache(out)
        except Exception as exc:                      # a cache failure must never break a run
            print(f"[warn] could not write the array cache: {type(exc).__name__}: {exc}")
    return _subsample(out, max_cells, seed)


def load_lognorm_column(ctx, gene_col):
    """Log-normalised expression of one gene, for the cognate-RNA baseline."""
    import scanpy as sc
    if "_lognorm_cache" not in ctx:
        adata = sc.read_h5ad(f"{PROC}/{ctx['dataset']}.h5ad")
        ctx["_lognorm_cache"] = adata.X[np.asarray(ctx["subset_index"])]
    X = ctx["_lognorm_cache"][:, gene_col]
    return np.asarray(X.todense() if sp.issparse(X) else X, np.float32).ravel()
