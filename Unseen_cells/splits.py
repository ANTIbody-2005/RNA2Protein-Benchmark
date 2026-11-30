#!/usr/bin/env python
"""
The four generalisation scenarios.

Each scenario yields a list of `(group_id, hide_mask, score_mask)` triples:

    hide_mask   cells whose protein must NOT be visible while fitting this group
    score_mask  cells whose predictions are collected and scored

For the first three scenarios the two coincide - the held-out block is exactly the test set.
The fourth separates them, and that separation is the whole point of it (see below).

    random 5-fold        hide = score = fold == k
        Cells are shuffled into 5 folds. Train and test share donors and cell types, so this
        measures interpolation only: the model has seen this donor and this cell type.

    Donor holdout        hide = score = donor == d
        A whole donor is removed. Tests transfer across individuals - batch, genetic and
        technical variation - while the cell types stay familiar.

    Cell-type holdout    hide = score = major == c
        A whole major cell type is removed. Tests transfer to a cell state the model has never
        seen, while the donors stay familiar.

    Donor x cell-type    hide = major == c OR donor == d ;  score = major == c AND donor == d
        Both at once. Note the asymmetry: the training set excludes *every* cell of that type
        and *every* cell of that donor, but scoring happens only on their intersection. Hiding
        just the intersection would leak - the model could learn the cell type from the other
        donors and the donor from the other cell types, and then interpolate. This is the
        hardest and the most realistic setting: a new sample from a new individual.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = ("5fold", "loo", "ctLOO", "ctdonorLOO")

SCENARIO_LABEL = {
    "5fold": "random 5-fold",
    "loo": "Donor holdout",
    "ctLOO": "Cell-type holdout",
    "ctdonorLOO": "Donor x cell-type holdout",
}


def make_folds(n_cells: int, n_fold: int = 5, seed: int = 0) -> np.ndarray:
    """Random cell folds, used when the dataset carries no `fold` column."""
    idx = np.random.default_rng(seed).permutation(n_cells)
    chunks = np.array_split(idx, n_fold)
    out = np.empty(n_cells, int)
    for f, ch in enumerate(chunks):
        out[ch] = f
    return out


def make_splits(ctx, scenario: str, min_train: int = 50, min_test: int = 1):
    """-> list of (group_id, hide_mask, score_mask), all boolean arrays over cells."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; pick one of {SCENARIOS}")
    major = ctx["major"]
    donor = ctx["donor"]
    fold = ctx.get("fold")
    if fold is None:
        fold = make_folds(ctx["n_cells"])

    if scenario == "5fold":
        groups = [(f"f{k}", fold == k, fold == k) for k in np.unique(fold)]
    elif scenario == "loo":
        groups = [(f"d_{d}", donor == d, donor == d) for d in pd.unique(donor)]
    elif scenario == "ctLOO":
        groups = [(f"c_{c}", major == c, major == c) for c in pd.unique(major)]
    else:
        groups = [(f"{c}|{d}", (major == c) | (donor == d), (major == c) & (donor == d))
                  for c in pd.unique(major) for d in pd.unique(donor)
                  if ((major == c) & (donor == d)).sum() > 0]

    out = []
    for gid, hide, score in groups:
        if (~hide).sum() < min_train or score.sum() < min_test:
            continue
        out.append((gid, np.asarray(hide), np.asarray(score)))
    return out


def summarise(ctx, scenario: str) -> pd.DataFrame:
    """Group sizes, to sanity-check a scenario before spending GPU hours on it."""
    rows = []
    for gid, hide, score in make_splits(ctx, scenario):
        rows.append(dict(scenario=scenario, group=gid, n_train=int((~hide).sum()),
                         n_score=int(score.sum())))
    return pd.DataFrame(rows)
