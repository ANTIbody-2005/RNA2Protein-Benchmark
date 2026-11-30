#!/usr/bin/env python
"""Draw the headline figures from the per-protein result tables (no data or GPU needed).

    python figures/plot_results.py            # writes figures/*.png

  unseen_cells_pearson.png      per-protein Pearson r, one row per scenario, one column per dataset
  unseen_cells_median.png       median per-protein Pearson r, method x scenario, per dataset
  unseen_proteins_pearson.png   per-protein Pearson r of the zero-shot methods, per dataset
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")

SCENARIOS = [("5fold", "Random 5-fold"), ("loo", "Donor holdout"),
             ("ctLOO", "Cell-type holdout"), ("ctdonorLOO", "Donor x cell-type holdout")]
CELL_DATASETS = ["GSE164378_PBMC", "GSE245108_BM", "Monocyte"]
CELL_METHODS = ["RNA", "PCA_Ridge", "PCA_MLP", "Seurat", "scLinear", "totalVI", "sciPENN", "cTPnet",
                "TabICL", "TabPFN_v3", "cheating"]
CELL_LABEL = {"RNA": "cognate RNA", "cTPnet": "cTP-net", "cheating": "Cheating (oracle)"}
PROT_DATASETS = ["GSE164378_PBMC", "GSE245108_BM", "Heyn_Tonsil_CITE", "Monocyte"]
PROT_METHODS = ["RNA", "Expression_neighbors", "SPIDER", "scProTrans"]

PALETTE = ["#8c8c8c", "#4C72B0", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#CCB974",
           "#64B5CD", "#1f5f8b", "#222222"]


def ridgeline(ax, groups, labels, colors, xlim, overlap=1.4):
    n = len(groups)
    xs = np.linspace(xlim[0], xlim[1], 300)
    for i, (vals, col) in enumerate(zip(groups, colors)):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        base = n - 1 - i
        dd = np.zeros_like(xs)
        if len(vals) > 1 and vals.std() > 1e-9:
            dd = gaussian_kde(vals)(xs)
            dd = dd / dd.max() * overlap
        ax.fill_between(xs, base, base + dd, color=col, alpha=0.8, lw=0.6, edgecolor="black", zorder=n - i)
        if len(vals):
            m = float(np.median(vals))
            ax.plot([m, m], [base, base + overlap], c="black", lw=1.0, zorder=n - i + 0.5)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.2, n - 1 + overlap + 0.2)
    ax.set_xlim(xlim)


def unseen_cells():
    df = pd.read_csv(os.path.join(ROOT, "Unseen_cells", "results", "per_protein_all_scenarios.csv"))
    fig, axes = plt.subplots(len(SCENARIOS), len(CELL_DATASETS),
                             figsize=(5 * len(CELL_DATASETS), 4.2 * len(SCENARIOS)), sharex=True)
    for r, (sc, title) in enumerate(SCENARIOS):
        for c, ds in enumerate(CELL_DATASETS):
            ax = axes[r, c]
            sub = df[(df.scenario == sc) & (df.dataset == ds)]
            meths = [m for m in CELL_METHODS if (sub.method == m).any()]
            ridgeline(ax, [sub[sub.method == m].pearson for m in meths],
                      [CELL_LABEL.get(m, m) for m in meths],
                      [PALETTE[CELL_METHODS.index(m)] for m in meths], (-0.5, 1.0))
            ax.axvline(0, ls="--", c="grey", lw=0.8)
            if r == 0:
                ax.set_title(ds)
            if c == 0:
                ax.set_ylabel(title, fontsize=11, labelpad=10)
            if r == len(SCENARIOS) - 1:
                ax.set_xlabel("per-protein Pearson r")
    fig.suptitle("Unseen cells: per-protein Pearson r (vertical tick = median)", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "unseen_cells_pearson.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    med = pd.read_csv(os.path.join(ROOT, "Unseen_cells", "results", "median_by_scenario.csv"))
    rows = [("pearson", "pooled r (all scored cells)", (-0.1, 0.65)),
            ("pearson_within", "within-cell-type r (major type x donor)", (-0.05, 0.4))]
    fig, axes = plt.subplots(2, len(CELL_DATASETS), figsize=(4.2 * len(CELL_DATASETS) + 1.8, 10.4),
                             sharey=True)
    for r, (metric, label, (vmin, vmax)) in enumerate(rows):
        for k, ds in enumerate(CELL_DATASETS):
            ax = axes[r, k]
            sub = med[(med.dataset == ds) & (med.metric == metric)]
            t = (sub.pivot(index="method", columns="scenario", values="median")
                 .reindex(index=CELL_METHODS, columns=[s for s, _ in SCENARIOS]))
            tie = (sub.pivot(index="method", columns="scenario", values="tied_with_best")
                   .reindex(index=CELL_METHODS, columns=[s for s, _ in SCENARIOS]))
            im = ax.imshow(t.values.astype(float), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
            for i in range(t.shape[0]):
                for j in range(t.shape[1]):
                    v = t.values[i, j]
                    if np.isfinite(v):
                        bold = tie.values[i, j] is True or tie.values[i, j] == True  # noqa: E712
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                                fontweight="bold" if bold else "normal",
                                color="white" if v < vmin + 0.55 * (vmax - vmin) else "black")
            ax.set_xticks(range(len(SCENARIOS)))
            ax.set_xticklabels([t_ for _, t_ in SCENARIOS] if r == 1 else [], rotation=30, ha="right")
            ax.set_yticks(range(len(CELL_METHODS)))
            if k == 0:
                ax.set_yticklabels([CELL_LABEL.get(m, m) for m in CELL_METHODS])
                ax.set_ylabel(label, fontsize=10, labelpad=8)
            if r == 0:
                ax.set_title(ds)
        fig.colorbar(im, ax=list(axes[r]), fraction=0.02, label="median per-protein r")
    fig.text(0.02, -0.035, "bold = best method or statistically tied with it (paired bootstrap, 95 %); "
             "blank = not run, or no saved predictions to compute it from", fontsize=8, color="grey")
    fig.savefig(os.path.join(OUT, "unseen_cells_median.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


def unseen_proteins():
    df = pd.read_csv(os.path.join(ROOT, "Unseen_proteins", "results", "per_protein_unseenP.csv"))
    colors = {"RNA": PALETTE[0], "Expression_neighbors": PALETTE[1], "SPIDER": PALETTE[3],
              "scProTrans": PALETTE[7]}
    fig, axes = plt.subplots(1, len(PROT_DATASETS), figsize=(4.6 * len(PROT_DATASETS), 3.4), sharex=True)
    for ax, ds in zip(axes, PROT_DATASETS):
        sub = df[df.dataset == ds]
        mm = [m for m in PROT_METHODS if (sub.method == m).any()]
        ridgeline(ax, [sub[sub.method == m].pearson for m in mm], mm, [colors[m] for m in mm], (-0.5, 1.0))
        ax.axvline(0, ls="--", c="grey", lw=0.8)
        ax.set_title(ds)
        ax.set_xlabel("per-protein Pearson r")
    fig.suptitle("Unseen proteins (zero-shot): per-protein Pearson r", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "unseen_proteins_pearson.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    unseen_cells()
    unseen_proteins()
    print("wrote", sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
