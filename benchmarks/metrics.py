"""One definition of every benchmark metric.

Purpose: score a denoised protein matrix and a latent space, the same way for
    every arm and data set. Masks differ between data sets; formulas do not.
Run: imported by benchmarks/score.py; tests in benchmarks/test_metrics.py.
Inputs: none read here.
Outputs: none written here.

Denoising metrics take count-scale values only (raw counts and `native`).
dsb values are not counts, so only AUROC applies to dsb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

# Constants --------------------------------------------------------------------
DETECT = 1.0  # counts; a cell is "positive" at or above this (DecontPro scores)
DEAD = 1e-3  # a protein whose max `native` is below this is dead (user guide)
MIN_GROUP = 50  # a marker needs this many positive and negative cells
NEIGHBOURS = 15  # neighbourhood size for within-donor capture mixing

# Isotype columns, written out per data set; name rules disagreed between scripts.
_TENX = ["IgG1", "IgG2a", "IgG2b"]
ISOTYPES = {
    "mule": [
        "MouseIgG1kappaisotype_PROT",
        "MouseIgG2akappaisotype_PROT",
        "Mouse IgG2bkIsotype_PROT",
        "RatIgG2bkIsotype_PROT",
    ],
    "pdc101": [
        "Armenian-Hamster-IgG-Isotype-Ctrl_control_ADT",
        "Mouse-IgG1--isotype-Ctrl_control_ADT",
        "Mouse-IgG2a--isotype-Ctrl_control_ADT",
        "Mouse-IgG2b--isotype-Ctrl_control_ADT",
        "Rat-IgG1--Isotype-Ctrl_control_ADT",
        "Rat-IgG1-k-Isotype-Ctrl_control_ADT",
        "Rat-IgG2a--Isotype-Ctrl_control_ADT",
        "Rat-IgG2b--Isotype-Ctrl_control_ADT",
        "Rat-IgG2c--Isotype-Ctrl_control_ADT",
    ],
    "malt": [f"{x}_control_ADT" for x in _TENX],
    "pbmc3p31": [f"{x}_control_ADT" for x in _TENX],
    "pbmc5p": [f"{x}_control_ADT" for x in _TENX],
    "tenx": [f"{x}_control_TotalSeqB" for x in _TENX],
    "sim": ["IgG1_iso", "IgG2a_iso"],
    "holdout": [
        f"{x}_control_ADT"
        for x in ["Mouse-IgG1", "Mouse-IgG2a", "Mouse-IgG2b", "Rat-IgG1", "Rat-IgG2a", "Rat-IgG2b", "Hamster-IgG"]
    ],
}

# CellTypist Immune_All_Low label -> lineage group (frozen scorer 64_arbiter.py).
RNA_GROUPS = {
    "Tcm/Naive helper T cells": "CD4 T",
    "Tem/Effector helper T cells": "CD4 T",
    "Regulatory T cells": "CD4 T",
    "Tcm/Naive cytotoxic T cells": "CD8 T",
    "Tem/Trm cytotoxic T cells": "CD8 T",
    "Tem/Temra cytotoxic T cells": "CD8 T",
    "MAIT cells": "other T",
    "B cells": "B",
    "Naive B cells": "B",
    "Memory B cells": "B",
    "Age-associated B cells": "B",
    "Germinal center B cells": "B",
    "Proliferative germinal center B cells": "B",
    "CD16+ NK cells": "NK",
    "NK cells": "NK",
    "Classical monocytes": "classical mono",
    "Non-classical monocytes": "non-classical mono",
}
_NOT_B = ["CD4 T", "CD8 T", "other T", "NK", "classical mono", "non-classical mono"]
# Marker stem -> (positive groups, negative groups), from 64_arbiter.py.
RNA_CONTRASTS = {
    "CD3": (["CD4 T", "CD8 T", "other T"], ["B", "NK", "classical mono", "non-classical mono"]),
    "CD4": (["CD4 T"], ["CD8 T", "B", "NK"]),
    "CD8": (["CD8 T"], ["CD4 T", "B", "classical mono", "non-classical mono"]),
    "CD14": (["classical mono"], ["CD4 T", "CD8 T", "other T", "B", "NK"]),
    "CD16": (["NK", "non-classical mono"], ["CD4 T", "CD8 T", "B"]),
    "CD19": (["B"], _NOT_B),
    "CD20": (["B"], _NOT_B),
    "CD56": (["NK"], ["CD4 T", "CD8 T", "B", "classical mono", "non-classical mono"]),
}
# FACS-sorted lineages of PDC101 (obs "lineage").
SORTED_CONTRASTS = {
    "CD3": (["CD4 T", "CD8 T"], ["monocyte"]),
    "CD4": (["CD4 T"], ["CD8 T"]),
    "CD8": (["CD8 T"], ["CD4 T"]),
    "CD14": (["monocyte"], ["CD4 T", "CD8 T"]),
}


# Antibody names that differ from the marker stem; the last five are gene symbols (GSE328561).
STEM_ALIASES = {"CD8a": "CD8", "CD8A": "CD8", "CD3D": "CD3", "FCGR3A": "CD16", "MS4A1": "CD20", "NCAM1": "CD56"}


def marker_stem(protein: str) -> str:
    """'CD8a_TotalSeqB', 'CD8a_ADT' or 'CD8_PROT' -> 'CD8'."""
    name = protein.split("_")[0]
    return STEM_ALIASES.get(name, name)


def marker_masks(proteins: list[str], group: pd.Series, contrasts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive and negative (cell, marker protein) masks from a cell grouping.

    Only markers with MIN_GROUP cells on both sides get a column.
    """
    positive, negative = {}, {}
    for protein in proteins:
        if marker_stem(protein) not in contrasts:
            continue
        pos_groups, neg_groups = contrasts[marker_stem(protein)]
        pos, neg = group.isin(pos_groups), group.isin(neg_groups)
        if pos.sum() >= MIN_GROUP and neg.sum() >= MIN_GROUP:
            positive[protein], negative[protein] = pos, neg
    return pd.DataFrame(positive), pd.DataFrame(negative)


# Denoising --------------------------------------------------------------------
def removal(raw: pd.DataFrame, denoised: pd.DataFrame, negative: pd.DataFrame) -> float:
    """Share of raw counts removed from cells that should be empty.

    Per protein: 1 - mean(denoised) / mean(raw) over the negative cells (the NRC
    of the scPDA scripts). The result is the median over proteins with raw counts.
    `negative` is a boolean frame; its columns are the proteins scored.
    """
    values = {}
    for protein in negative.columns:
        cells = negative.index[negative[protein]]
        before = raw.loc[cells, protein].mean()
        if before > 0:
            values[protein] = 1 - denoised.loc[cells, protein].mean() / before
    return float(np.median(list(values.values())))


def detection_rate(denoised: pd.DataFrame, mask: pd.DataFrame) -> float:
    """Mean over proteins of the share of masked cells with value >= DETECT.

    On positive cells this is the Positive Score; on negative cells the Negative
    Score.
    """
    rates = [(denoised.loc[mask.index[mask[p]], p] >= DETECT).mean() for p in mask.columns if mask[p].any()]
    return float(np.mean(rates))


def lineage_auroc(values: pd.DataFrame, positive: pd.DataFrame, negative: pd.DataFrame) -> float:
    """Mean over markers of the AUROC of positive against negative cells."""
    scores = []
    for protein in positive.columns:
        pos = positive.index[positive[protein]]
        neg = negative.index[negative[protein]]
        v = values.loc[pos.append(neg), protein]
        truth = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        scores.append(roc_auc_score(truth, v))
    return float(np.mean(scores))


def native_log1p_rmse(estimate: pd.DataFrame, truth: pd.DataFrame) -> float:
    """Simulation only: RMSE of log1p(native) against log1p of the planted native rate.

    Over every cell and every protein of `estimate`. Descriptive (ADR-0012).
    """
    error = np.log1p(estimate) - np.log1p(truth.loc[estimate.index, estimate.columns])
    return float(np.sqrt(np.mean(error.to_numpy() ** 2)))


def dead_proteins(denoised: pd.DataFrame, isotypes: list[str]) -> list[str]:
    """Non-isotype proteins that the method switched off in every cell."""
    specific = denoised.drop(columns=isotypes, errors="ignore")
    return sorted(specific.columns[specific.max() < DEAD])


def flat_proteins(raw: pd.DataFrame, denoised: pd.DataFrame, isotypes: list[str]) -> list[str]:
    """Descriptive: proteins whose denoised values lost the raw cell ranking.

    Rank correlation with raw below 0.1. `max < DEAD` favours methods with a
    positive floor, so this is reported beside it.
    """
    specific = denoised.drop(columns=isotypes, errors="ignore")
    rho = specific.rank().corrwith(raw.loc[specific.index, specific.columns].rank())
    return sorted(rho.index[~(rho >= 0.1)])


# Latent space -----------------------------------------------------------------
def capture_mixing_within_donor(latent: np.ndarray, donor: np.ndarray, batch: np.ndarray, label: np.ndarray) -> float:
    """Observed over expected share of other-capture neighbours, same donor and type.

    Among each cell's NEIGHBOURS nearest neighbours, keep those of its donor and
    cell type. Observed: share from another capture. Expected: that share among
    all cells of the donor and type. 1 is fully mixed, 0 fully separated.
    Donors seen in one capture only do not count.
    """
    nn = NearestNeighbors(n_neighbors=NEIGHBOURS + 1).fit(latent)
    idx = nn.kneighbors(latent, return_distance=False)[:, 1:]
    same = (donor[idx] == donor[:, None]) & (label[idx] == label[:, None])
    other = same & (batch[idx] != batch[:, None])
    cells = pd.DataFrame({"donor": donor, "label": label, "batch": batch})
    group_size = cells.groupby(["donor", "label"])["batch"].transform("size")
    own_size = cells.groupby(["donor", "label", "batch"])["batch"].transform("size")
    expected = ((group_size - own_size) / (group_size - 1)).to_numpy()
    use = (expected > 0) & (same.sum(axis=1) > 0)
    if not use.any():
        return float("nan")
    observed = other.sum(axis=1)[use] / same.sum(axis=1)[use]
    return float(observed.sum() / expected[use].sum())


# Comparisons ------------------------------------------------------------------
def paired_difference(arm: pd.Series, reference: pd.Series) -> dict:
    """Arm minus reference, paired by seed index: mean, SD (ddof=1) and n."""
    d = (arm - reference).dropna()
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "n": int(len(d))}


def non_dominated(scores: pd.DataFrame, floors: pd.Series) -> list[str]:
    """Arms that no other arm dominates. Higher is better in every column.

    Arm B dominates arm A when B is at least A minus the floor on every axis and
    more than the floor above A on one axis. `scores` is arms x axes.
    """
    keep = []
    for a in scores.index:
        gap = scores.drop(index=a) - scores.loc[a]
        dominated = (gap.ge(-floors, axis=1).all(axis=1)) & (gap.gt(floors, axis=1).any(axis=1))
        if not dominated.any():
            keep.append(a)
    return keep
