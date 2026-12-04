#!/usr/bin/env python
"""
Tabular foundation models: TabICL and TabPFN.

Both are pretrained transformers for tabular regression that predict **in context**: the
training rows are fed in as a prompt and the test rows are answered in one forward pass, with
no gradient step. They take one scalar target at a time and cap the context length, neither of
which fits a 161k-cell x 205-protein problem, so the benchmark wraps them:

    RNA HVG  -> StandardScaler -> PCA(64)                    the input table
    ADT CLR  -> PCA(32)                                      the output table
    one regressor per output component, all sharing one context of 5,000 training cells
    inverse_transform back to the 205 proteins

Compressing the output to 32 components is what makes this affordable: 32 fits instead of 205,
and the components are ordered so the ones that matter get fitted first. It also regularises -
the reconstruction cannot represent protein-specific noise. These are the settings behind the
published numbers; a later grid search on PBMC found ADT PCA 64 with a 10,000-cell context
somewhat better (donor x cell-type median r 0.24 vs 0.21) at about twice the cost.

Environments (they cannot share one, the two TabPFN generations are incompatible):
    TabICL, TabPFN_v3   ->  `tfm`      (tabicl 2.1.1, tabpfn 8.1.0)
    TabPFN_v2           ->  `tfm_pfn`  (tabpfn 2.2.1)
"""
from __future__ import annotations

import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

RNA_DIM = 64
ADT_DIM = 32
CONTEXT_CAP = 5_000         # training rows shown to the model, one draw per split group
PRED_BATCH = 20_000
TABPFN_N_ESTIMATORS = 4
SEED = 0
TABPFN_V3_CKPT = os.path.expanduser("~/.cache/tabpfn/tabpfn-v3-regressor-v3_default.ckpt")


def _make_regressor(kind: str, device: str = "cuda"):
    if kind == "TabPFN_v3":
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(device=device, model_path=TABPFN_V3_CKPT,
                               n_estimators=TABPFN_N_ESTIMATORS,
                               random_state=SEED, ignore_pretraining_limits=True)
    if kind == "TabPFN_v2":
        from tabpfn import TabPFNRegressor            # the `tfm_pfn` environment
        return TabPFNRegressor(device=device, random_state=SEED)
    if kind == "TabICL":
        from tabicl import TabICLRegressor
        return TabICLRegressor(device=device, random_state=SEED)
    raise ValueError(f"unknown tabular foundation model {kind!r}")


def _fit_predict_scalar(kind, Xtr, ytr, Xte, device="cuda"):
    """One target column, on an already-subsampled context. Batches the prediction."""
    reg = _make_regressor(kind, device)
    reg.fit(Xtr, ytr)
    out = np.concatenate([reg.predict(Xte[i:i + PRED_BATCH])
                          for i in range(0, len(Xte), PRED_BATCH)])
    return np.asarray(out, np.float32)


def tabular_foundation(ctx, train_idx, test_idx, kind: str = "TabICL",
                       rna_dim=RNA_DIM, adt_dim=ADT_DIM, device="cuda", seed=SEED):
    """PCA-in / PCA-out wrapper around a tabular foundation model. Native scale: CLR."""
    rng = np.random.default_rng(seed)
    X = ctx["X_hvg"]
    Y = ctx["Y_clr"]

    scaler = StandardScaler().fit(X[train_idx])
    rna_pca = PCA(min(rna_dim, X.shape[1], len(train_idx) - 1), random_state=seed)
    Ftr = rna_pca.fit_transform(scaler.transform(X[train_idx])).astype(np.float32)
    Fte = rna_pca.transform(scaler.transform(X[test_idx])).astype(np.float32)

    adt_pca = PCA(min(adt_dim, Y.shape[1], len(train_idx) - 1), random_state=seed)
    Ctr = adt_pca.fit_transform(Y[train_idx]).astype(np.float32)

    # one context for the whole group, shared by every output component
    if len(Ftr) > CONTEXT_CAP:
        sel = rng.choice(len(Ftr), CONTEXT_CAP, replace=False)
        Ftr, Ctr = Ftr[sel], Ctr[sel]
    Cte = np.zeros((len(test_idx), Ctr.shape[1]), np.float32)
    for c in range(Ctr.shape[1]):
        Cte[:, c] = _fit_predict_scalar(kind, Ftr, Ctr[:, c], Fte, device=device)
    return adt_pca.inverse_transform(Cte).astype(np.float32)


def tabicl(ctx, train_idx, test_idx, **kw):
    return tabular_foundation(ctx, train_idx, test_idx, kind="TabICL", **kw)


def tabpfn_v3(ctx, train_idx, test_idx, **kw):
    return tabular_foundation(ctx, train_idx, test_idx, kind="TabPFN_v3", **kw)


def tabpfn_v2(ctx, train_idx, test_idx, **kw):
    return tabular_foundation(ctx, train_idx, test_idx, kind="TabPFN_v2", **kw)


for _f in (tabicl, tabpfn_v3):
    _f.NATIVE, _f.ENV = "clr", "tfm"
tabpfn_v2.NATIVE, tabpfn_v2.ENV = "clr", "tfm_pfn"
