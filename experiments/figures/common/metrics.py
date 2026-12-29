"""Single-definition ddof=1 denoising, coexpression, and paired statistical metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

DETECT = 1.0
DEAD = 1e-3
MIN_GROUP = 50
NEIGHBOURS = 15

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
SORTED_CONTRASTS = {
    "CD3": (["CD4 T", "CD8 T"], ["monocyte"]),
    "CD4": (["CD4 T"], ["CD8 T"]),
    "CD8": (["CD8 T"], ["CD4 T"]),
    "CD14": (["monocyte"], ["CD4 T", "CD8 T"]),
}
STEM_ALIASES = {"CD8a": "CD8", "CD8A": "CD8", "CD3D": "CD3", "FCGR3A": "CD16", "MS4A1": "CD20", "NCAM1": "CD56"}


def removal(raw: pd.DataFrame, denoised: pd.DataFrame, negative: pd.DataFrame) -> float:
    """Share of raw counts removed from cells that should be empty (median over proteins)."""
    values = {}
    for protein in negative.columns:
        cells = negative.index[negative[protein]]
        before = raw.loc[cells, protein].mean()
        if before > 0:
            values[protein] = 1 - denoised.loc[cells, protein].mean() / before
    return float(np.median(list(values.values())))


def detection_rate(denoised: pd.DataFrame, mask: pd.DataFrame) -> float:
    """Mean over proteins of the share of masked cells with value >= ``DETECT``."""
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
    """Simulation RMSE of ``log1p(native)`` against ``log1p`` of the planted native rate."""
    error = np.log1p(estimate) - np.log1p(truth.loc[estimate.index, estimate.columns])
    return float(np.sqrt(np.mean(error.to_numpy() ** 2)))


def dead_proteins(denoised: pd.DataFrame, isotypes: list[str]) -> list[str]:
    """Non-isotype proteins whose max denoised count stays below ``DEAD``."""
    specific = denoised.drop(columns=isotypes, errors="ignore")
    return sorted(specific.columns[specific.max() < DEAD])


def flat_proteins(raw: pd.DataFrame, denoised: pd.DataFrame, isotypes: list[str]) -> list[str]:
    """Non-isotype proteins whose Spearman rank correlation with raw falls below 0.1."""
    specific = denoised.drop(columns=isotypes, errors="ignore")
    rho = specific.rank().corrwith(raw.loc[specific.index, specific.columns].rank())
    return sorted(rho.index[~(rho >= 0.1)])


def capture_mixing_within_donor(latent: np.ndarray, donor: np.ndarray, batch: np.ndarray, label: np.ndarray) -> float:
    """Observed over expected share of other-capture neighbours within the same donor and cell type."""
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

__all__ = [
    "DEAD",
    "DETECT",
    "ISOTYPES",
    "MIN_GROUP",
    "RNA_CONTRASTS",
    "RNA_GROUPS",
    "SORTED_CONTRASTS",
    "STEM_ALIASES",
    "capture_mixing_within_donor",
    "cd4_cd8_boundary_stratification",
    "clr_transform",
    "count_dual_positive_rate",
    "dead_proteins",
    "detection_rate",
    "fdp_at_tpr95",
    "flat_proteins",
    "gated_dual_positive_rate",
    "lineage_auroc",
    "marker_masks",
    "marker_stem",
    "native_log1p_rmse",
    "off_lineage_coexp_rho",
    "paired_seed_summary",
    "rare_marker_fg_p995",
    "realized_tpr_at_threshold",
    "removal",
    "resolve_protein_col",
    "true_coexp_recall_at_tpr95",
    "within_lineage_pos_rho",
    "within_lineage_truth_rho",
    "z_donor_program_slope",
]


def clr_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Seurat-style across-cell CLR normalization on non-negative ADT counts."""
    arr = np.log1p(np.clip(df.to_numpy(dtype=np.float64), 0.0, None))
    geom = np.mean(arr, axis=1, keepdims=True)
    return pd.DataFrame(arr - geom, index=df.index, columns=df.columns)


def marker_stem(protein: str) -> str:
    """Resolve canonical stem across 10x, Mulè, and PDC101 (e.g. ``anti-human_CD4_<bc>`` -> ``CD4``)."""
    s = str(protein)
    for pref in ("anti-human-mouse-rat_", "anti-human-mouse_", "anti-human_", "Hu_"):
        if s.startswith(pref):
            s = s[len(pref) :]
            break
    name = s.split("_")[0]
    return STEM_ALIASES.get(name, name)


def marker_masks(proteins: list[str], group: pd.Series, contrasts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive and negative (cell, marker protein) masks using extended ``marker_stem``."""
    positive, negative = {}, {}
    for protein in proteins:
        stem = marker_stem(protein)
        if stem not in contrasts:
            continue
        pos_groups, neg_groups = contrasts[stem]
        pos, neg = group.isin(pos_groups), group.isin(neg_groups)
        if pos.sum() >= MIN_GROUP and neg.sum() >= MIN_GROUP:
            positive[protein], negative[protein] = pos, neg
    return pd.DataFrame(positive), pd.DataFrame(negative)


def resolve_protein_col(columns: pd.Index | list[str], stem: str) -> str | None:
    """Find the column matching a canonical marker stem (e.g. ``'CD8'`` -> ``'CD8a_TotalSeqB'`` or ``'CD8_PROT'``)."""
    for col in columns:
        if marker_stem(str(col)) == stem:
            return str(col)
    return None


def within_lineage_pos_rho(
    raw: pd.DataFrame,
    denoised: pd.DataFrame,
    positive_mask: pd.DataFrame,
) -> float:
    """Median Spearman rank correlation with raw counts inside each marker's positive lineage."""
    rhos = []
    for col in positive_mask.columns:
        cells = positive_mask.index[positive_mask[col]]
        if len(cells) < 10:
            continue
        r = spearmanr(raw.loc[cells, col].to_numpy(float), denoised.loc[cells, col].to_numpy(float)).statistic
        if np.isfinite(r):
            rhos.append(float(r))
    return float(np.median(rhos)) if rhos else float("nan")


def _tpr_threshold(values: np.ndarray, pos_mask: np.ndarray, tpr: float = 0.95) -> float:
    """Threshold giving ``tpr`` sensitivity on ``pos_mask`` (lower quantile ``1 - tpr``).

    Returns ``nan`` for non-negative scores whose positive fraction ``P(v > 0 | pos)``
    falls below ``tpr``, so sensitivity matching is never silently violated by clamping.
    """
    pos_vals = values[pos_mask]
    pos_vals = pos_vals[np.isfinite(pos_vals)]
    if len(pos_vals) == 0:
        return float("nan")
    fin = values[np.isfinite(values)]
    is_nonneg = len(fin) > 0 and float(np.nanmin(fin)) >= 0.0
    if is_nonneg and float(np.mean(pos_vals > 0.0)) < float(tpr):
        return float("nan")
    q = float(np.quantile(pos_vals, max(0.0, min(1.0, 1.0 - float(tpr)))))
    if is_nonneg and q <= 0.0:
        return float("nan")
    return q


def realized_tpr_at_threshold(values: np.ndarray, pos_mask: np.ndarray, threshold: float) -> float:
    """Actual sensitivity achieved at ``threshold`` on ``pos_mask``."""
    if not np.isfinite(threshold):
        return float("nan")
    pos_vals = values[pos_mask]
    pos_vals = pos_vals[np.isfinite(pos_vals)]
    if len(pos_vals) == 0:
        return float("nan")
    return float(np.mean(pos_vals >= threshold))


def fdp_at_tpr95(
    values: pd.DataFrame,
    prot_a: str,
    prot_b: str,
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    eval_mask: np.ndarray,
    *,
    tpr: float = 0.95,
) -> float:
    """Sensitivity-matched false double-positive rate on ``eval_mask`` at ``tpr`` per marker."""
    va = values[prot_a].to_numpy(dtype=np.float64)
    vb = values[prot_b].to_numpy(dtype=np.float64)
    ta = _tpr_threshold(va, pos_a, tpr=tpr)
    tb = _tpr_threshold(vb, pos_b, tpr=tpr)
    if not (np.isfinite(ta) and np.isfinite(tb)):
        return float("nan")
    valid = eval_mask & np.isfinite(va) & np.isfinite(vb)
    if not valid.any():
        return float("nan")
    return float(np.mean((va[valid] >= ta) & (vb[valid] >= tb)))


def true_coexp_recall_at_tpr95(
    values: pd.DataFrame,
    prot_a: str,
    prot_b: str,
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    true_both_mask: np.ndarray,
    *,
    tpr: float = 0.95,
) -> float:
    """Dual-positive recall on genuine coexpressing cells (e.g., B cells for CD19/CD20) at ``tpr``."""
    return fdp_at_tpr95(values, prot_a, prot_b, pos_a, pos_b, true_both_mask, tpr=tpr)


def count_dual_positive_rate(
    values: pd.DataFrame,
    prot_a: str,
    prot_b: str,
    eval_mask: np.ndarray,
    *,
    threshold: float = 3.0,
) -> float:
    """Fraction of ``eval_mask`` cells with both proteins >= ``threshold``."""
    va = values[prot_a].to_numpy(dtype=np.float64)
    vb = values[prot_b].to_numpy(dtype=np.float64)
    valid = eval_mask & np.isfinite(va) & np.isfinite(vb)
    if not valid.any():
        return float("nan")
    return float(np.mean((va[valid] >= threshold) & (vb[valid] >= threshold)))


def gated_dual_positive_rate(
    calls: pd.DataFrame,
    prot_a: str,
    prot_b: str,
    eval_mask: np.ndarray,
) -> float:
    """Fraction of ``eval_mask`` cells called positive for both markers in boolean ``calls``."""
    ca = calls[prot_a].fillna(False).to_numpy(dtype=bool)
    cb = calls[prot_b].fillna(False).to_numpy(dtype=bool)
    if not eval_mask.any():
        return float("nan")
    return float(np.mean(ca[eval_mask] & cb[eval_mask]))


def off_lineage_coexp_rho(
    values: pd.DataFrame,
    prot_a: str,
    prot_b: str,
    off_mask: np.ndarray,
) -> float:
    """Induced Spearman correlation between ``prot_a`` and ``prot_b`` in cells expressing neither."""
    va = values[prot_a].to_numpy(dtype=np.float64)[off_mask]
    vb = values[prot_b].to_numpy(dtype=np.float64)[off_mask]
    keep = np.isfinite(va) & np.isfinite(vb)
    if keep.sum() < 20 or np.std(va[keep]) == 0 or np.std(vb[keep]) == 0:
        return float("nan")
    r = float(spearmanr(va[keep], vb[keep]).statistic)
    return float("nan") if not np.isfinite(r) else r


def within_lineage_truth_rho(
    truth_native: pd.DataFrame,
    denoised: pd.DataFrame,
    positive_mask: pd.DataFrame,
) -> float:
    """Median Spearman rank correlation against planted ``truth_native`` inside each positive lineage."""
    rhos = []
    for col in positive_mask.columns:
        cells = positive_mask.index[positive_mask[col]]
        if len(cells) < 10:
            continue
        t_v = truth_native.loc[cells, col].to_numpy(float)
        d_v = denoised.loc[cells, col].to_numpy(float)
        if np.std(t_v) == 0 or np.std(d_v) == 0:
            continue
        r = spearmanr(t_v, d_v).statistic
        if np.isfinite(r):
            rhos.append(float(r))
    return float(np.median(rhos)) if rhos else float("nan")


def rare_marker_fg_p995(
    raw: pd.DataFrame,
    denoised: pd.DataFrame,
    cell_mask: np.ndarray,
    marker_col: str,
) -> dict[str, float]:
    """Quantify rare-population marker preservation (e.g., CD303+ pDCs at ~0.5% abundance)."""
    r_all = raw[marker_col].to_numpy(dtype=np.float64)
    d_all = denoised[marker_col].to_numpy(dtype=np.float64)
    r_pos = r_all[cell_mask]
    d_pos = d_all[cell_mask]
    d_neg = d_all[~cell_mask]
    r_p995 = float(np.quantile(r_all, 0.995))
    d_p995 = float(np.quantile(d_all, 0.995))
    return {
        "n_pos_cells": int(cell_mask.sum()),
        "pos_frac_pct": float(100.0 * cell_mask.mean()),
        "raw_pos_median": float(np.median(r_pos)) if len(r_pos) else float("nan"),
        "denoised_pos_median": float(np.median(d_pos)) if len(d_pos) else float("nan"),
        "pos_retention_ratio": float(np.median(d_pos) / max(np.median(r_pos), 1e-6)) if len(d_pos) else float("nan"),
        "neg_median": float(np.median(d_neg)) if len(d_neg) else float("nan"),
        "raw_p995": r_p995,
        "denoised_p995": d_p995,
        "fg_p995_ratio": float(d_p995 / max(r_p995, 1e-6)),
        "pos_detect_ge1": float(np.mean(d_pos >= 1.0)) if len(d_pos) else float("nan"),
        "neg_detect_ge1": float(np.mean(d_neg >= 1.0)) if len(d_neg) else float("nan"),
    }


def z_donor_program_slope(
    z_mat: np.ndarray,
    adata,
    truth: dict[str, Any],
) -> float:
    """Linear slope of pairwise donor Euclidean distances in ``z`` vs planted donor-level gaps."""
    from scipy.spatial.distance import pdist

    ct = str(truth["donor_program_cell_type"])
    levels = truth["donor_levels"]["level"]
    ct_mask = (adata.obs["cell_type"].astype(str) == ct).to_numpy()
    donors = adata.obs["donor"].astype(str).to_numpy()
    d_names = [str(d) for d in levels.index if np.any(ct_mask & (donors == str(d)))]
    if len(d_names) < 4:
        return float("nan")
    centroids = np.vstack([z_mat[ct_mask & (donors == d)].mean(axis=0) for d in d_names])
    z_dists = pdist(centroids, metric="euclidean")
    lv_vals = levels.loc[d_names].to_numpy(dtype=np.float64)
    l_dists = np.abs(lv_vals[:, None] - lv_vals[None, :])[np.triu_indices(len(d_names), k=1)]
    if np.std(l_dists) < 1e-12:
        return float("nan")
    slope = float(np.cov(l_dists, z_dists, ddof=1)[0, 1] / np.var(l_dists, ddof=1))
    return slope


def cd4_cd8_boundary_stratification(
    values: pd.DataFrame,
    prot_cd4: str,
    prot_cd8: str,
    rna_embed: np.ndarray,
    cd4_mask: np.ndarray,
    cd8_mask: np.ndarray,
    cd4_rna_umi: np.ndarray | None = None,
    *,
    tpr: float = 0.95,
    k: int = 30,
) -> dict[str, pd.DataFrame]:
    """Stratify false CD4+CD8+ DP rate by RNA-kNN lineage boundary proximity and CD4 mRNA UMIs."""
    va = values[prot_cd4].to_numpy(dtype=np.float64)
    vb = values[prot_cd8].to_numpy(dtype=np.float64)
    t4 = _tpr_threshold(va, cd4_mask, tpr=tpr)
    t8 = _tpr_threshold(vb, cd8_mask, tpr=tpr)
    valid_tpr = np.isfinite(t4) and np.isfinite(t8)
    dp = (va >= t4) & (vb >= t8) if valid_tpr else np.zeros(len(va), dtype=bool)

    t_mask = cd4_mask | cd8_mask
    t_idx = np.flatnonzero(t_mask)
    is_cd4_t = cd4_mask[t_idx]
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(t_idx)), metric="euclidean").fit(rna_embed[t_idx])
    nbrs = nn.kneighbors(rna_embed[t_idx], return_distance=False)[:, 1:]
    same_frac = np.mean(is_cd4_t[nbrs] == is_cd4_t[:, None], axis=1)
    opp_frac = 1.0 - same_frac

    bins = [(-0.01, 0.05, "Pure core (0–5% opp. kNN)"), (0.05, 0.25, "Intermediate (5–25% opp. kNN)"), (0.25, 1.01, "Boundary (>25% opp. kNN)")]
    boundary_rows = []
    for lo, hi, label in bins:
        bm = (opp_frac >= lo) & (opp_frac < hi)
        boundary_rows.append(
            {
                "stratum": label,
                "n_cells": int(bm.sum()),
                "fdp_tpr95": float(np.mean(dp[t_idx][bm])) if (valid_tpr and bm.any()) else float("nan"),
                "dp_ge3": float(np.mean((va[t_idx][bm] >= 3.0) & (vb[t_idx][bm] >= 3.0))) if bm.any() else float("nan"),
            }
        )

    umi_rows = []
    if cd4_rna_umi is not None:
        u_t = cd4_rna_umi[t_idx]
        for label, um in [("CD4 mRNA = 0", u_t == 0), ("CD4 mRNA = 1", u_t == 1), ("CD4 mRNA >= 2", u_t >= 2)]:
            umi_rows.append(
                {
                    "stratum": label,
                    "n_cells": int(um.sum()),
                    "fdp_tpr95": float(np.mean(dp[t_idx][um])) if (valid_tpr and um.any()) else float("nan"),
                    "dp_ge3": float(np.mean((va[t_idx][um] >= 3.0) & (vb[t_idx][um] >= 3.0))) if um.any() else float("nan"),
                }
            )
    return {"boundary": pd.DataFrame(boundary_rows), "cd4_umi": pd.DataFrame(umi_rows)}


def paired_seed_summary(
    df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    *,
    arm_col: str = "arm",
    seed_col: str = "seed",
    ref_arm: str = "totalVI",
    ddof: int = 1,
) -> pd.DataFrame:
    """Compute mean, SD (ddof=1), SEM, and paired differences against ``ref_arm``."""
    agg = (
        df.groupby([*group_cols, arm_col], as_index=False)[value_col]
        .agg(mean="mean", sd=lambda s: float(np.std(s.to_numpy(float), ddof=ddof)) if len(s) > 1 else 0.0, n="size")
    )
    agg["sem"] = agg["sd"] / np.sqrt(np.maximum(agg["n"], 1))
    ref_df = df[df[arm_col] == ref_arm][[*group_cols, seed_col, value_col]].rename(columns={value_col: "_ref"})
    merged = df.merge(ref_df, on=[*group_cols, seed_col], how="left")
    merged["_diff"] = merged[value_col] - merged["_ref"]
    diff_agg = (
        merged.groupby([*group_cols, arm_col], as_index=False)["_diff"]
        .agg(
            diff_vs_ref_mean="mean",
            diff_vs_ref_sd=lambda s: float(np.std(s.dropna().to_numpy(float), ddof=ddof)) if s.notna().sum() > 1 else 0.0,
        )
    )
    return agg.merge(diff_agg, on=[*group_cols, arm_col], how="left")
