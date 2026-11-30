#!/usr/bin/env python
"""
Zero-shot unseen-protein models.

The task is different from the unseen-cells one: every cell is in training, but a *protein* is
held out entirely - no antibody, no ADT column. A model can only reach it through something
that exists for an unmeasured protein: its cognate gene, its coexpression neighbourhood, or a
pretrained representation of the protein itself.

Uniform call:

    predict(ctx, seen_idx, unseen_idx) -> (n_cells, len(unseen_idx))

`ctx` comes from `common.load_dataset` (shared with ../Unseen_cells). `seen_idx` / `unseen_idx`
index the protein panel, not the cells.
"""
from __future__ import annotations

import numpy as np

from _shared import load_lognorm_column

TOP_N = 8            # neighbours averaged, matching the original unseen-protein benchmark
SEED = 0


# --------------------------------------------------------------------------------------
def cognate_rna(ctx, seen_idx, unseen_idx):
    """The floor: the held-out protein's own transcript, log-normalised.

    Needs no training proteins at all, so it is the same number in every split - which is
    exactly why it is the reference: any model that cannot beat it has learned nothing that the
    cognate gene did not already say.
    """
    from _shared import load_lognorm_column
    out = np.full((ctx["n_cells"], len(unseen_idx)), np.nan, np.float32)
    for k, j in enumerate(unseen_idx):
        col = ctx["cognate"].get(ctx["proteins"][j])
        if col is not None:
            out[:, k] = load_lognorm_column(ctx, col)
    return out


cognate_rna.NATIVE = "lognorm_rna"
cognate_rna.ENV = "implement"


# --------------------------------------------------------------------------------------
def coexpression_fingerprint(ctx, n_hvg_cap: int | None = None):
    """(n_proteins, n_hvg) correlation of each protein's cognate gene with the HVG panel, L2-normed.

    This is the representation that makes the zero-shot step possible: it is computed from RNA
    only, so it exists for a protein whose antibody was never run.
    """
    X = ctx["X_hvg"]
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    n = len(Z)
    if n_hvg_cap:
        Z = Z[:, :n_hvg_cap]
    fp = np.zeros((ctx["n_proteins"], Z.shape[1]), np.float32)
    for j, p in enumerate(ctx["proteins"]):
        col = ctx["cognate"].get(p)
        if col is None:
            continue
        g = load_lognorm_column(ctx, col)
        gz = (g - g.mean()) / (g.std() + 1e-6)
        v = (gz @ Z) / n
        fp[j] = v / (np.linalg.norm(v) + 1e-9)
    return fp


def expression_neighbors(ctx, seen_idx, unseen_idx, top_n: int = TOP_N, fp=None):
    """Softmax-weighted average of the most similar SEEN proteins' observed CLR.

    Similarity is the cosine between coexpression fingerprints. The prediction is a copy of
    measured protein from proteins that behave like the target - no RNA -> protein function is
    learned, which is why it is strong on level and weak on anything the neighbours do not share.
    """
    fp = coexpression_fingerprint(ctx) if fp is None else fp
    fpn = fp / (np.linalg.norm(fp, axis=1, keepdims=True) + 1e-9)
    C = fpn @ fpn.T
    Y = ctx["Y_clr"]
    out = np.full((ctx["n_cells"], len(unseen_idx)), np.nan, np.float32)
    seen = np.asarray(seen_idx)
    for k, j in enumerate(unseen_idx):
        sims = C[j, seen]
        if not np.isfinite(sims).any():
            continue
        top = seen[np.argsort(-sims)[:top_n]]
        sv = C[j, top]
        w = np.exp(sv - sv.max())
        w /= w.sum()
        out[:, k] = Y[:, top] @ w
    return out


expression_neighbors.NATIVE = "clr"
expression_neighbors.ENV = "implement"


# --------------------------------------------------------------------------------------
SPIDER_HINT = """
SPIDER is run outside this Python registry, by external/spider/run_spider.sh (R, `spider_gpu`
environment, SPIDER_DIR = clone of github.com/Bin-Chen-Lab/spider with its pretrained weights).

SPIDER is pretrained and never sees this dataset's ADT, so it predicts every target protein in a
single pass - there is no per-fold training, and its score does not depend on the protein folds.
The runner replaces SPIDER::get_gene_coexp with a sparse block computation; the stock version
does not finish on a 19k-gene panel. See external/README.md.
"""


def spider(ctx, seen_idx, unseen_idx):
    """SPIDER zero-shot. Not callable in-process - see SPIDER_HINT."""
    raise RuntimeError(SPIDER_HINT)


spider.NATIVE = "clr"
spider.ENV = "spider_gpu (R, installed SPIDER package)"


SCPROTRANS_HINT = """
scProTrans (github.com/MengyuanZhaoo/ProTrans) is an external PyTorch model with its own
repository and environment. Run it with
external/scprotrans/run_folds.sh after applying external/scprotrans/ProTrans_folds.patch to the
scProTrans code (the patch makes it use this benchmark's protein folds). See external/README.md.

It writes `prediction.csv` per fold as (test proteins x cells) in log-CP10k space - not CLR - so
it is compared on Pearson r only; its RMSE is not comparable to the CLR models.
"""


def scprotrans(ctx, seen_idx, unseen_idx):
    raise RuntimeError(SCPROTRANS_HINT)


scprotrans.NATIVE = "log1p"
scprotrans.ENV = "protrans_run (own repo + environment)"


REGISTRY = {
    "RNA": dict(fn=cognate_rna, display="Cognate RNA", group="baseline",
                native="lognorm_rna", env="implement"),
    "Expression_neighbors": dict(fn=expression_neighbors, display="Expression Neighbors",
                                 group="baseline", native="clr", env="implement"),
    "SPIDER": dict(fn=spider, display="SPIDER", group="domain-specific",
                   native="clr", env="spider_gpu"),
    "scProTrans": dict(fn=scprotrans, display="scProTrans", group="domain-specific",
                       native="log1p", env="protrans_run"),
}

FIGURE_ORDER = ["RNA", "Expression_neighbors", "SPIDER", "scProTrans"]
