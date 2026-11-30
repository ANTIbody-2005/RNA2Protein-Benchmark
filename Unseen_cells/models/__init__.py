#!/usr/bin/env python
"""
Model registry for the unseen-cells benchmark.

Every entry has the same call signature

    predict(ctx, train_idx, test_idx) -> ndarray (len(test_idx), n_proteins)

where `ctx` comes from `common.load_dataset`. `REGISTRY[name]` carries the metadata the runner
needs: which environment it must run in, what scale it outputs, and what extra arrays
`load_dataset` has to provide.

The eleven models of the headline figure, in the order they appear there:

    Baselines               cognate RNA, PCA_Ridge, PCA_MLP
    Domain-specific models  Seurat, scLinear, totalVI, sciPENN, cTP-net
    Tabular foundation      TabICL, TabPFN_v3
    Theoretical limit       Cheating

`NATIVE` matters. Each model is scored on the scale it was trained to produce - CLR for most,
log1p CP10K for totalVI and sciPENN. Converting a model's output into another scale to make a
single table would score it against a target it never optimised.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import baselines, deep, r_bridge, tfm


@dataclass
class ModelSpec:
    name: str            # the label used in the result tables
    display: str         # the label used in the figures
    fn: Callable
    group: str           # baseline / domain-specific / tabular foundation / oracle
    native: str          # scale of the output: clr, log1p, lognorm_rna
    env: str             # conda environment it must run in
    needs: tuple = field(default_factory=lambda: ("hvg", "pca"))
    note: str = ""


REGISTRY = {m.name: m for m in [
    ModelSpec("RNA", "cognate RNA", baselines.cognate_rna, "baseline", "lognorm_rna",
              "implement", ("hvg", "pca"),
              "the protein's own transcript, unfitted; the floor every model must beat"),
    ModelSpec("PCA_Ridge", "PCA_Ridge", baselines.pca_ridge, "baseline", "clr",
              "implement", ("hvg",),
              "ridge on 45 RNA PCs; the linear reference"),
    ModelSpec("PCA_MLP", "PCA_MLP", baselines.pca_mlp, "baseline", "clr",
              "implement", ("hvg",),
              "one 256-unit GELU layer on the same PCs; the non-linear reference"),
    ModelSpec("Seurat", "Seurat", r_bridge.seurat, "domain-specific", "clr",
              "spider_gpu", ("counts",),
              "anchor transfer: copies CLR protein from the training cells a query cell matches"),
    ModelSpec("scLinear", "scLinear", r_bridge.sclinear, "domain-specific", "clr",
              "spider_gpu", ("counts",),
              "regularised linear map from RNA PCA to CLR protein, with its own preprocessing"),
    ModelSpec("totalVI", "totalVI", deep.totalvi, "domain-specific", "log1p",
              "implement", ("counts", "raw_adt"),
              "joint RNA+protein VAE; held-out cells enter as a protein-free batch and are imputed"),
    ModelSpec("sciPENN", "sciPENN", deep.scipenn, "domain-specific", "log1p",
              "implement + upstream source", ("counts", "raw_adt", "scipenn"),
              "encoder-decoder with a protein-specific head; upstream source via third_party/setup_scipenn.sh"),
    ModelSpec("cTPnet", "cTP-net", deep.ctpnet, "domain-specific", "clr",
              "implement", ("hvg",),
              "shared transcriptome trunk with one small read-out head per protein"),
    ModelSpec("TabICL", "TabICL", tfm.tabicl, "tabular foundation", "clr",
              "tfm", ("hvg",),
              "pretrained in-context tabular regressor, PCA-in / PCA-out, no gradient step"),
    ModelSpec("TabPFN_v3", "TabPFN_v3", tfm.tabpfn_v3, "tabular foundation", "clr",
              "tfm", ("hvg",),
              "same wrapper, TabPFN v3 checkpoint"),
    ModelSpec("TabPFN_v2", "TabPFN_v2", tfm.tabpfn_v2, "tabular foundation", "clr",
              "tfm_pfn", ("hvg",),
              "TabPFN v2 line; incompatible with v3, hence its own environment. Not in the figure."),
    ModelSpec("cheating", "Cheating", baselines.cheating, "oracle", "clr",
              "implement", ("pca",),
              "oracle: mean observed CLR of a test cell's 8 nearest test-set neighbours. "
              "Not a predictor - an upper reference for the pooled score, not for within-cell-type r"),
    ModelSpec("HVG_Ridge", "HVG_Ridge", baselines.hvg_ridge, "baseline", "clr",
              "implement", ("hvg",),
              "ridge on the raw 2000 HVGs, no PCA. Not in the figure."),
]}

FIGURE_ORDER = ["RNA", "PCA_Ridge", "PCA_MLP", "Seurat", "scLinear", "totalVI",
                "sciPENN", "cTPnet", "TabICL", "TabPFN_v3", "cheating"]


def needs_for(names) -> tuple:
    """Union of the extra arrays the requested models require from load_dataset."""
    out = set()
    for n in names:
        out |= set(REGISTRY[n].needs)
    return tuple(sorted(out))
