#!/usr/bin/env python
"""
The neural / generative RNA -> protein models: cTP-net, totalVI, sciPENN.

Same interface as `baselines.py`:  predict(ctx, train_idx, test_idx) -> (n_test, n_proteins)
in the model's NATIVE scale. Read the NATIVE attribute before comparing across models - totalVI
and sciPENN do not output CLR, and re-scaling them into CLR would score them on a target they
were not trained for.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

CTP_EPOCHS, CTP_BATCH, CTP_LR, CTP_WD = 200, 256, 1e-3, 1e-3
TOTALVI_HVG, TOTALVI_EPOCHS, TOTALVI_BATCH = 4000, 200, 512
SCIPENN_HVG, SCIPENN_EPOCHS = 5000, 40


# --------------------------------------------------------------------------------------
# cTP-net  (reimplementation)
# --------------------------------------------------------------------------------------
def _ctp_module(n_genes, n_proteins):
    import torch
    import torch.nn as nn

    class CTP(nn.Module):
        """Shared trunk, then a per-protein linear read-out of a 64-d protein-specific code.

        This is the cTP-net architecture (Zhou et al. 2020): a common representation of the
        transcriptome feeding one small head per protein, so proteins share the encoder but keep
        their own output map.
        """

        def __init__(self, G, P):
            super().__init__()
            self.f1 = nn.Linear(G, 1000)
            self.f2 = nn.Linear(1000, 256)
            self.h1 = nn.Linear(256, P * 64)
            self.W = nn.Parameter(torch.randn(P, 64) * 0.01)
            self.b = nn.Parameter(torch.zeros(P))
            self.P = P

        def forward(self, x):
            h = torch.relu(self.f2(torch.relu(self.f1(x))))
            k = torch.relu(self.h1(h)).view(-1, self.P, 64)
            return (k * self.W).sum(-1) + self.b

    return CTP(n_genes, n_proteins)


def ctpnet(ctx, train_idx, test_idx, seed: int = 0):
    """cTP-net, trained on CLR ADT. Native scale: CLR."""
    import torch
    import torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = ctx["X_hvg"]
    Y = ctx["Y_clr"]
    torch.manual_seed(seed)
    net = _ctp_module(X.shape[1], Y.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=CTP_LR, weight_decay=CTP_WD)
    lossf = nn.MSELoss()
    Xt = torch.tensor(np.ascontiguousarray(X[train_idx]), device=dev)
    Yt = torch.tensor(np.ascontiguousarray(Y[train_idx]), device=dev)
    for _ in range(CTP_EPOCHS):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), CTP_BATCH):
            idx = perm[i:i + CTP_BATCH]
            opt.zero_grad()
            lossf(net(Xt[idx]), Yt[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(np.ascontiguousarray(X[test_idx]), device=dev)).cpu().numpy()
    del Xt, Yt, net
    if dev == "cuda":
        torch.cuda.empty_cache()
    return pred.astype(np.float32)


ctpnet.NATIVE = "clr"
ctpnet.ENV = "implement"


# --------------------------------------------------------------------------------------
# totalVI
# --------------------------------------------------------------------------------------
TOTALVI_LR = 4e-3
TOTALVI_PBMC_SUB = 40_000     # PBMC only: training cells subsampled per split group


def _totalvi_hvg(ctx, n_hvg):
    """4000 seurat_v3 HVGs chosen ONCE per dataset on all cells (batch = donor), cached in ctx."""
    key = ("_totalvi_hvg", n_hvg)
    if key not in ctx:
        import anndata as ad
        import scanpy as sc
        a = ad.AnnData(X=ctx["counts"].astype(np.float32))
        a.var_names = ctx["genes"]
        a.obs["donor"] = np.asarray(ctx["donor"], str)
        sc.pp.highly_variable_genes(a, n_top_genes=min(n_hvg, a.n_vars), flavor="seurat_v3",
                                    batch_key="donor")
        ctx[key] = np.where(a.var["highly_variable"].to_numpy())[0]
    return ctx[key]


def totalvi(ctx, train_idx, test_idx, n_hvg=TOTALVI_HVG, epochs=TOTALVI_EPOCHS,
            batch_size=TOTALVI_BATCH, lr=TOTALVI_LR, seed: int = 0):
    """totalVI (scvi-tools), joint single-model protocol. Output: denoised protein counts.

    totalVI is a joint VAE over RNA and protein; it has no train/test API, so a cell is held out
    by *relabelling it into a separate batch whose protein counts are all zero*. totalVI treats
    an all-zero-protein batch as "protein not measured" and imputes it, which is exactly the
    held-out prediction. Denoised protein is then read with `transform_batch` pointed at a real
    training batch (the most common donor among the training cells).

    `transform_batch` is not optional: without it the imputation is drawn for the HELDOUT batch,
    whose protein foreground the model never saw, and per-protein r collapses (0.12 vs 0.44 in
    this project's own check).

    Settings follow the original benchmark run:
      * RNA: raw counts of 4000 seurat_v3 HVGs chosen once per dataset (batch = donor);
      * protein: the full raw ADT panel; the eval proteins are read out afterwards;
      * PBMC: the model sees a 40,000-cell subsample of the training cells plus the scored
        cells (seed 1000 + split-group index); BM and Monocyte: every cell, with all cells
        outside the training set masked;
      * 200 epochs, batch 512, lr 4e-3; the empirical protein-background prior only on BM (on
        the larger PBMC and Monocyte panels it diverges to NaN in the first epoch).
    Scored as log1p(prediction) against log1p(raw ADT) of the eval panel (`log1p_raw`).
    """
    import anndata as ad
    import scvi
    import torch

    scvi.settings.seed = seed
    torch.set_float32_matmul_precision("high")

    n = ctx["n_cells"]
    donor = np.asarray(ctx["donor"]).astype(object)
    hv = _totalvi_hvg(ctx, n_hvg)
    tr = np.asarray(train_idx)
    te = np.asarray(test_idx)
    gi = int(ctx.get("_group_index", 0))

    if ctx["dataset"] == "GSE164378_PBMC" and len(tr) > TOTALVI_PBMC_SUB:
        sub = np.random.default_rng(1000 + gi).choice(tr, TOTALVI_PBMC_SUB, replace=False)
        include = np.union1d(sub, te)                    # sorted unique
        masked = np.isin(include, te)
        tb_pool = donor[sub]
    else:
        include = np.arange(n)
        masked = ~np.isin(include, tr)                   # every non-training cell, scored or not
        tb_pool = donor[tr]

    a = ad.AnnData(X=ctx["counts"][include][:, hv].astype(np.float32))
    a.var_names = ctx["genes"][hv]
    a.obs_names = ctx["cells"][include]
    batch = donor[include].copy()
    batch[masked] = "HELDOUT"
    a.obs["batch"] = batch.astype(str)
    prot = ctx["Y_raw_full"][include].copy()
    prot[masked] = 0.0                                  # the mask: no protein for held-out cells
    import pandas as pd
    a.obsm["protein_expression"] = pd.DataFrame(prot, index=a.obs_names,
                                                columns=list(ctx["proteins_full"]))

    scvi.model.TOTALVI.setup_anndata(a, batch_key="batch",
                                     protein_expression_obsm_key="protein_expression")
    model = scvi.model.TOTALVI(a, empirical_protein_background_prior=(ctx["dataset"] == "GSE245108_BM"))
    model.train(max_epochs=epochs, batch_size=batch_size, plan_kwargs={"lr": lr})

    ref_batch = str(pd.Series(tb_pool).value_counts().index[0])
    pos = np.searchsorted(include, te)
    _, prot_denoised = model.get_normalized_expression(
        indices=pos, transform_batch=ref_batch, return_numpy=True)
    full = list(ctx["proteins_full"])
    cols = [full.index(p) for p in ctx["proteins"]]
    return np.asarray(prot_denoised, np.float32)[:, cols]


totalvi.NATIVE = "log1p_raw"
totalvi.ENV = "implement"


# --------------------------------------------------------------------------------------
# sciPENN
# --------------------------------------------------------------------------------------
SCIPENN_HINT = """
sciPENN source not found. It is not pip-installed; the benchmark imports the upstream source.
Run  third_party/setup_scipenn.sh  (clones github.com/jlakkis/sciPENN at the pinned commit) and
    export SCIPENN_SRC=<repo>/third_party/sciPENN/src
"""


def scipenn(ctx, train_idx, test_idx, epochs=SCIPENN_EPOCHS):
    """sciPENN. Native scale: log1p CP10K, z-scored per protein at scoring time.

    Inputs match the original benchmark run exactly: raw counts of the 5000 genes with the
    highest log-normalised variance over all genes (`ctx['sci_gene_idx']`), and the FULL raw ADT
    panel as the training target; the prediction is then subset to the eval panel.
    """
    import sys

    import anndata as ad
    import numpy as np

    src = os.environ.get("SCIPENN_SRC")
    if not src or not os.path.isdir(src):
        raise RuntimeError(SCIPENN_HINT)
    if src not in sys.path:
        sys.path.insert(0, src)
    import sciPENN.sciPENN_API as _sapi                               # noqa: E402
    from sciPENN.sciPENN_API import sciPENN_API                       # noqa: E402
    # Upstream build_dir never terminates on an absolute path (os.path.split("/") == ("/", ""), so
    # its loop never reaches ""); it hangs and grows memory without bound. Only directory creation
    # is replaced - the model and training are untouched.
    _sapi.build_dir = lambda p: os.makedirs(p, exist_ok=True)

    gi = np.asarray(ctx["sci_gene_idx"])
    genes = list(ctx["genes"][gi])
    cnt = ctx["counts"][:, gi].tocsr()
    Yraw = ctx["Y_raw_full"]

    g_tr = ad.AnnData(X=cnt[train_idx].copy()); g_tr.var_names = genes
    p_tr = ad.AnnData(X=Yraw[train_idx].copy()); p_tr.var_names = list(ctx["proteins_full"])
    g_te = ad.AnnData(X=cnt[test_idx].copy()); g_te.var_names = genes

    with tempfile.TemporaryDirectory() as wdir:
        api = sciPENN_API(gene_trainsets=[g_tr], protein_trainsets=[p_tr], gene_test=g_te,
                          batch_size=1024, select_hvg=False, min_cells=0, min_genes=0)
        api.train(n_epochs=epochs, ES_max=8, decay_max=4, weights_dir=wdir, load=False)
        pred = api.predict()
    col = [list(pred.var_names).index(p) for p in ctx["proteins"]]
    return np.asarray(pred.X, np.float32)[:, col]


scipenn.NATIVE = "log1p"
scipenn.ENV = "implement + upstream sciPENN source (see SCIPENN_HINT)"
