#!/usr/bin/env python
"""
Python side of the R models (Seurat, scLinear).

They live in a different environment (`spider_gpu`: R 4.1.1 + Seurat 4 + scLinear) and cannot be
imported, so the bridge exports one split to a temporary directory, runs `r_models.R` with that
environment's Rscript, and reads the prediction back. Same
`predict(ctx, train_idx, test_idx)` signature as every other model here.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import scipy.sparse as sp
from scipy.io import mmread, mmwrite

HERE = os.path.dirname(os.path.abspath(__file__))
R_SCRIPT = os.path.join(HERE, "r_models.R")
DEFAULT_RSCRIPT = os.path.expanduser("~/anaconda3/envs/spider_gpu/bin/Rscript")


def _export(ctx, train_idx, test_idx, wd):
    # Raw counts of the dataset's 2000 HVGs only, as in the original benchmark: Seurat's own
    # FindVariableFeatures(2000) then keeps exactly these genes, and scLinear normalises them.
    hv = ctx["hvg_mask"]
    counts = ctx["counts"][:, hv]                            # cells x HVG
    genes = ctx["genes"][hv]
    mmwrite(os.path.join(wd, "rna.mtx"), counts.T.tocoo())   # R wants genes x cells
    mmwrite(os.path.join(wd, "adt_clr.mtx"), sp.coo_matrix(ctx["Y_clr"].T))
    for name, vals in (("genes", genes), ("cells", ctx["cells"]),
                       ("adt_names", ctx["proteins"]), ("major", ctx["major"])):
        with open(os.path.join(wd, f"{name}.txt"), "w") as fh:
            fh.write("\n".join(map(str, vals)) + "\n")
    for name, idx in (("train_idx", train_idx), ("test_idx", test_idx)):
        with open(os.path.join(wd, f"{name}.txt"), "w") as fh:
            fh.write("\n".join(str(int(i) + 1) for i in idx) + "\n")   # R is 1-based


def run_r_model(ctx, train_idx, test_idx, model: str, rscript: str | None = None,
                workdir: str | None = None, keep: bool = False):
    rscript = rscript or os.environ.get("RSCRIPT", DEFAULT_RSCRIPT)
    if not os.path.exists(rscript):
        raise RuntimeError(
            f"Rscript not found at {rscript}. The R models need the `spider_gpu` environment; "
            f"see ../../env/README.md. Override with RSCRIPT=/path/to/Rscript.")
    tmp = workdir or tempfile.mkdtemp(prefix=f"{model}_")
    os.makedirs(tmp, exist_ok=True)
    try:
        _export(ctx, train_idx, test_idx, tmp)
        env = dict(os.environ)
        # scLinear -> reticulate -> python. Without this, reticulate finds the base conda
        # python and dies on a NumPy ABI mismatch.
        env.setdefault("RETICULATE_PYTHON",
                       os.path.join(os.path.dirname(os.path.dirname(rscript)), "bin", "python"))
        if model == "scLinear":                         # scran normalisation, once per dataset
            from common import CACHE_DIR
            os.makedirs(CACHE_DIR, exist_ok=True)
            env["SCLINEAR_NORM_CACHE"] = os.path.join(
                CACHE_DIR, f"sclinear_scran_{ctx['dataset']}_{ctx['n_cells']}.rds")
        proc = subprocess.run([rscript, R_SCRIPT, model, tmp],
                              capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"{model} failed (exit {proc.returncode}):\n"
                               f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
        pred = np.asarray(mmread(os.path.join(tmp, "pred_clr.mtx")).todense(), np.float64).T
        cov_path = os.path.join(tmp, "pred_covered.txt")
        if os.path.exists(cov_path):
            covered = np.array([int(x) for x in open(cov_path).read().split()], bool)
            pred[:, ~covered] = np.nan          # proteins this model does not cover
        assert pred.shape[0] == len(test_idx), (pred.shape, len(test_idx))
        return pred.astype(np.float32)
    finally:
        if not keep and workdir is None:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)


def seurat(ctx, train_idx, test_idx, **kw):
    return run_r_model(ctx, train_idx, test_idx, "Seurat", **kw)


def sclinear(ctx, train_idx, test_idx, **kw):
    return run_r_model(ctx, train_idx, test_idx, "scLinear", **kw)


seurat.NATIVE = sclinear.NATIVE = "clr"
seurat.ENV = sclinear.ENV = "spider_gpu (R)"
