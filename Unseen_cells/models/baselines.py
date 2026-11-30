#!/usr/bin/env python
"""
The three baselines and the Cheating oracle. All run in the `implement` environment.

Every model here exposes the same call:

    predict(ctx, train_idx, test_idx) -> (len(test_idx), n_proteins) array

in the model's NATIVE output scale (`NATIVE` attribute). `ctx` is the dict from
`common.load_dataset`.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# hyper-parameters, taken from the original benchmark (Simple_models.ipynb / run_simple_oof_*)
PCA_DIM = 45
ALPHA_PCA = 10.0
ALPHA_HVG = 1e4
MLP_EPOCHS, MLP_BATCH, MLP_LR, MLP_WD, MLP_HIDDEN = 40, 2048, 1e-3, 1e-4, 256
ORACLE_K = 8


# --------------------------------------------------------------------------------------
def cognate_rna(ctx, train_idx, test_idx):
    """The floor: predict each protein by its own cognate transcript, log-normalised.

    Nothing is fitted, so the prediction does not depend on `train_idx` at all. Correlation is
    scale-free, which is why an unscaled transcript can be scored directly against CLR protein;
    the RMSE of this baseline is not meaningful and is reported only for completeness.
    """
    from common import load_lognorm_column
    P = ctx["n_proteins"]
    out = np.full((len(test_idx), P), np.nan, np.float32)
    for j, p in enumerate(ctx["proteins"]):
        col = ctx["cognate"].get(p)
        if col is None:
            continue
        out[:, j] = load_lognorm_column(ctx, col)[test_idx]
    return out


cognate_rna.NATIVE = "lognorm_rna"


# --------------------------------------------------------------------------------------
def _pca_features(X, train_idx, test_idx, dim=PCA_DIM):
    """Standardise on train, PCA on train, standardise the scores again."""
    s1 = StandardScaler().fit(X[train_idx])
    Ztr = s1.transform(X[train_idx]).astype(np.float32)
    Zte = s1.transform(X[test_idx]).astype(np.float32)
    pca = PCA(n_components=min(dim, Ztr.shape[1], len(train_idx) - 1), random_state=0).fit(Ztr)
    s2 = StandardScaler().fit(pca.transform(Ztr))
    return (s2.transform(pca.transform(Ztr)).astype(np.float32),
            s2.transform(pca.transform(Zte)).astype(np.float32))


def pca_ridge(ctx, train_idx, test_idx):
    """Linear ridge on 45 RNA principal components. The reference "is a linear map enough?"."""
    Ptr, Pte = _pca_features(ctx["X_hvg"], train_idx, test_idx)
    return Ridge(alpha=ALPHA_PCA).fit(Ptr, ctx["Y_clr"][train_idx]).predict(Pte).astype(np.float32)


pca_ridge.NATIVE = "clr"


def _train_mlp(Xtr, Ytr, Xte, seed=0):
    import torch
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], MLP_HIDDEN), nn.GELU(),
                        nn.Linear(MLP_HIDDEN, Ytr.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=MLP_LR, weight_decay=MLP_WD)
    lossf = nn.MSELoss()
    Xt = torch.tensor(np.ascontiguousarray(Xtr), device=dev)
    Yt = torch.tensor(np.ascontiguousarray(Ytr), device=dev)
    net.train()
    for _ in range(MLP_EPOCHS):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), MLP_BATCH):
            idx = perm[i:i + MLP_BATCH]
            opt.zero_grad()
            lossf(net(Xt[idx]), Yt[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(np.ascontiguousarray(Xte), device=dev)).cpu().numpy()
    del Xt, Yt, net
    if dev == "cuda":
        torch.cuda.empty_cache()
    return pred.astype(np.float32)


def pca_mlp(ctx, train_idx, test_idx):
    """One hidden layer (256, GELU) on the same 45 PCs. The reference "does non-linearity help?"."""
    Ptr, Pte = _pca_features(ctx["X_hvg"], train_idx, test_idx)
    return _train_mlp(Ptr, ctx["Y_clr"][train_idx], Pte)


pca_mlp.NATIVE = "clr"


def hvg_ridge(ctx, train_idx, test_idx):
    """Ridge straight on the 2000 standardised HVGs (no PCA). Not in the headline figure."""
    s = StandardScaler().fit(ctx["X_hvg"][train_idx])
    Ztr = s.transform(ctx["X_hvg"][train_idx]).astype(np.float32)
    Zte = s.transform(ctx["X_hvg"][test_idx]).astype(np.float32)
    return Ridge(alpha=ALPHA_HVG).fit(Ztr, ctx["Y_clr"][train_idx]).predict(Zte).astype(np.float32)


hvg_ridge.NATIVE = "clr"


# --------------------------------------------------------------------------------------
def cheating(ctx, train_idx, test_idx, k: int = ORACLE_K):
    """An oracle reference, not a predictor.

    Each test cell's protein is the mean OBSERVED CLR of its k nearest neighbours **inside the
    test set** (RNA PCA space). It uses measured ADT that a real model never sees, so it is not
    a method. Because its neighbours share the held-out cell type, it gets each type's mean level
    for free: it is a strong upper reference for the pooled score. Within a cell type it is a
    noisy 8-cell average and NOT a ceiling - trained models can and do exceed it there.

    `train_idx` is ignored on purpose: the neighbours come from the test block itself.
    """
    emb = ctx["X_pca"][test_idx]
    Y = ctx["Y_clr"][test_idx]
    kk = min(k + 1, len(test_idx))
    if kk < 2:
        return np.full((len(test_idx), ctx["n_proteins"]), np.nan, np.float32)
    nbr = NearestNeighbors(n_neighbors=kk).fit(emb).kneighbors(emb, return_distance=False)
    return Y[nbr[:, 1:]].mean(1).astype(np.float32)      # column 0 is the cell itself -> excluded


cheating.NATIVE = "clr"
