"""Refit Mulè et al. (2022) PBMC showcase with newest HDProVI defaults and regenerate all 8 doc figures."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hdprovi_docs")

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import torch
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

from hdprovi import (
    HDProVI,
    latent_stability,
    summarize_protein_seed_stability,
)
from hdprovi.preprocessing import AmbientProfile

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("HDPROVI_DATA_DIR", ROOT / "data"))
MULE_H5AD = Path(os.environ.get("HDPROVI_MULE_H5AD", DATA_DIR / "prepared" / "mule" / "adata.h5ad"))
MULE_AMBIENT = Path(os.environ.get("HDPROVI_MULE_AMBIENT", DATA_DIR / "prepared" / "mule" / "ambient_profile.json"))
OUT = ROOT / "docs" / "_static" / "user_guide"
OUT.mkdir(parents=True, exist_ok=True)

ISOTYPES = [
    "MouseIgG1kappaisotype_PROT",
    "MouseIgG2akappaisotype_PROT",
    "Mouse IgG2bkIsotype_PROT",
    "RatIgG2bkIsotype_PROT",
]
HELD_OUT = ["d201", "d256"]

plt.rcParams.update(
    {
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
    }
)


def _coarse_ct(label: str) -> str:
    s = str(label)
    if "helper T" in s or "Treg" in s:
        return "CD4 T cells"
    if "cytotoxic T" in s or "MAIT" in s or "gamma-delta" in s:
        return "CD8 / MAIT T"
    if "NK" in s:
        return "NK cells"
    if "B cells" in s or "Plasma" in s:
        return "B cells"
    if "monocytes" in s or "Macrophages" in s:
        return "Monocytes"
    if "DC" in s:
        return "Dendritic cells"
    return "Other"


def _fit_full(adata_base: ad.AnnData, amb: AmbientProfile, seed: int) -> tuple[HDProVI, ad.AnnData]:
    t0 = time.perf_counter()
    adata = adata_base.copy()
    adata.uns.pop("_scvi_uuid", None)
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=ISOTYPES,
    )
    model.train(
        max_epochs=150,
        n_epochs_kl_warmup=100,
        accelerator="gpu",
        devices=1,
        batch_size=256,
        enable_progress_bar=False,
    )
    print(f"Fitted full Mulè seed={seed} in {time.perf_counter() - t0:.1f}s (protein_dropout_rate={model.module.protein_dropout_rate})", flush=True)
    return model, adata


def _smooth_marginal_sqrt_density(
    vals: np.ndarray,
    hi: float,
    *,
    n_bins: int = 240,
    sigma_bins: float = 2.6,
    total_n: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute boundary-reflected smooth density on [0, hi] and return (centers, sqrt(density))."""
    edges = np.linspace(0.0, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if vals.size == 0:
        return centers, np.zeros_like(centers)
    clipped = np.clip(vals, 0.0, hi)
    counts, _ = np.histogram(clipped, bins=edges)
    denom = float(total_n if total_n is not None else vals.size) * float(edges[1] - edges[0])
    density = counts.astype(np.float64) / max(denom, 1e-12)
    smooth = gaussian_filter1d(density, sigma=sigma_bins, mode="reflect")
    return centers, np.sqrt(np.clip(smooth, 0.0, None))


def plot_coexpression_figure(
    raw_prot: pd.DataFrame,
    tvi_native: pd.DataFrame,
    nat_post: pd.DataFrame,
    nat_gated: pd.DataFrame,
    stained_mask: np.ndarray,
    all_coarse: np.ndarray,
    out_path: Path,
    *,
    scvi_version: str | None = None,
    seed: int = 0,
) -> dict[str, dict[str, dict[str, float]]]:
    """Render 4x4 biaxial coexpression scatter grid with top & right sqrt-density marginals."""
    rng = np.random.default_rng(seed)
    stained_idx = np.flatnonzero(stained_mask)
    coexp_sub_idx = np.sort(rng.choice(stained_idx, size=min(12_000, len(stained_idx)), replace=False))
    coexp_lineage_all = all_coarse[stained_idx]
    coexp_lineage_sub = all_coarse[coexp_sub_idx]
    tcell_mask_stained = np.isin(coexp_lineage_all, ["CD4 T cells", "CD8 / MAIT T"])

    ver = scvi_version or str(getattr(scvi, "__version__", "1.5.3"))
    coexp_methods = [
        ("Raw ADT", raw_prot),
        (f"totalVI (scvi-tools {ver})", tvi_native),
        ("HDProVI native_posterior", nat_post),
        ("HDProVI compound-gated", nat_gated),
    ]
    coexp_pairs = [
        ("CD4_PROT", "CD8_PROT", "CD4 × CD8\n(mutually exclusive)"),
        ("CD3_PROT", "CD19_PROT", "CD3 × CD19\n(T vs. B)"),
        ("CD19_PROT", "CD14_PROT", "CD19 × CD14\n(B vs. Mono)"),
        ("CD19_PROT", "CD20_PROT", "CD19 × CD20\n(true B-cell pair)"),
    ]
    coexp_palette = {
        "CD4 T cells": "#4e79a7",
        "CD8 / MAIT T": "#59a14f",
        "B cells": "#e15759",
        "NK cells": "#f28e2b",
        "Monocytes": "#b07aa1",
        "Dendritic cells": "#76b7b2",
        "Other": "#bab0ac",
    }
    draw_order = ["Other", "Dendritic cells", "NK cells", "Monocytes", "B cells", "CD8 / MAIT T", "CD4 T cells"]
    thresh_log = float(np.log1p(3.0))

    coexp_stats: dict[str, dict[str, dict[str, float]]] = {}
    fig = plt.figure(figsize=(14.4, 13.0))
    outer = GridSpec(4, 4, figure=fig, left=0.075, right=0.99, top=0.905, bottom=0.045, wspace=0.14, hspace=0.27)

    for r_idx, (px, py, pair_label) in enumerate(coexp_pairs):
        pair_key = f"{px.replace('_PROT', '')}_{py.replace('_PROT', '')}"
        coexp_stats[pair_key] = {}
        xmax = float(
            max(
                np.percentile(np.log1p(np.clip(raw_prot.iloc[stained_idx][px].to_numpy(dtype=float), 0.0, None)), 99.8),
                np.percentile(np.log1p(np.clip(tvi_native.iloc[stained_idx][px].to_numpy(dtype=float), 0.0, None)), 99.8),
            )
        )
        ymax = float(
            max(
                np.percentile(np.log1p(np.clip(raw_prot.iloc[stained_idx][py].to_numpy(dtype=float), 0.0, None)), 99.8),
                np.percentile(np.log1p(np.clip(tvi_native.iloc[stained_idx][py].to_numpy(dtype=float), 0.0, None)), 99.8),
            )
        )
        x_hi = xmax * 1.04
        y_hi = ymax * 1.04

        row_top_axes = []
        row_right_axes = []
        row_top_max = 0.0
        row_right_max = 0.0

        for c_idx, (m_name, df_m) in enumerate(coexp_methods):
            inner = outer[r_idx, c_idx].subgridspec(
                2, 2, height_ratios=[0.24, 1.0], width_ratios=[1.0, 0.24], hspace=0.04, wspace=0.04
            )
            ax = fig.add_subplot(inner[1, 0])
            ax_top = fig.add_subplot(inner[0, 0], sharex=ax)
            ax_right = fig.add_subplot(inner[1, 1], sharey=ax)

            xv_all = df_m.iloc[stained_idx][px].to_numpy(dtype=float)
            yv_all = df_m.iloc[stained_idx][py].to_numpy(dtype=float)
            xv_log_all = np.log1p(np.clip(xv_all, 0.0, None))
            yv_log_all = np.log1p(np.clip(yv_all, 0.0, None))

            dual3 = 100.0 * float(np.mean((xv_all >= 3.0) & (yv_all >= 3.0)))
            stat_entry: dict[str, float] = {"dual_ge3_pct": dual3}
            xv_sub = np.log1p(np.clip(df_m.iloc[coexp_sub_idx][px].to_numpy(dtype=float), 0.0, None))
            yv_sub = np.log1p(np.clip(df_m.iloc[coexp_sub_idx][py].to_numpy(dtype=float), 0.0, None))

            ax.axvline(thresh_log, color="#7b8794", ls=":", lw=0.75, alpha=0.55, zorder=1)
            ax.axhline(thresh_log, color="#7b8794", ls=":", lw=0.75, alpha=0.55, zorder=1)
            for ct in draw_order:
                m_ct = coexp_lineage_sub == ct
                if m_ct.any():
                    ax.scatter(
                        xv_sub[m_ct],
                        yv_sub[m_ct],
                        s=1.9,
                        alpha=0.52,
                        c=coexp_palette[ct],
                        edgecolors="none",
                        rasterized=True,
                        zorder=2,
                    )

            # Top marginal (x-marker): overall filled sqrt-density + lineage curves
            gx, dx_all = _smooth_marginal_sqrt_density(xv_log_all, x_hi)
            ax_top.axvline(thresh_log, color="#7b8794", ls=":", lw=0.7, alpha=0.55)
            ax_top.fill_between(gx, 0.0, dx_all, facecolor="#d9e2ec", edgecolor="#486581", lw=0.8, alpha=0.72)
            row_top_max = max(row_top_max, float(dx_all.max()))
            n_total = len(xv_log_all)
            for ct in draw_order:
                m_ct_all = coexp_lineage_all == ct
                if m_ct_all.any():
                    _, dx_ct = _smooth_marginal_sqrt_density(xv_log_all[m_ct_all], x_hi, total_n=n_total)
                    ax_top.plot(gx, dx_ct, color=coexp_palette[ct], lw=1.05, alpha=0.92)

            # Right marginal (y-marker): overall filled sqrt-density + lineage curves
            gy, dy_all = _smooth_marginal_sqrt_density(yv_log_all, y_hi)
            ax_right.axhline(thresh_log, color="#7b8794", ls=":", lw=0.7, alpha=0.55)
            ax_right.fill_betweenx(gy, 0.0, dy_all, facecolor="#d9e2ec", edgecolor="#486581", lw=0.8, alpha=0.72)
            row_right_max = max(row_right_max, float(dy_all.max()))
            for ct in draw_order:
                m_ct_all = coexp_lineage_all == ct
                if m_ct_all.any():
                    _, dy_ct = _smooth_marginal_sqrt_density(yv_log_all[m_ct_all], y_hi, total_n=n_total)
                    ax_right.plot(dy_ct, gy, color=coexp_palette[ct], lw=1.05, alpha=0.92)

            row_top_axes.append(ax_top)
            row_right_axes.append(ax_right)

            badge = f"Dual+ ≥3: {dual3:.1f}%"
            if pair_key == "CD4_CD8":
                t_dp = 100.0 * float(np.mean((xv_all[tcell_mask_stained] >= 3.0) & (yv_all[tcell_mask_stained] >= 3.0)))
                stat_entry["tcell_dp_ge3_pct"] = t_dp
                badge += f"\nT-cell DP: {t_dp:.1f}%"
            coexp_stats[pair_key][m_name] = stat_entry
            ax.text(
                0.97,
                0.96,
                badge,
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#cbd2d9", "alpha": 0.92},
                zorder=5,
            )

            ax.set_xlim(-0.18, x_hi)
            ax.set_ylim(-0.18, y_hi)
            ax.grid(alpha=0.18, ls="--")
            ax.tick_params(labelsize=8.0)

            for spine in ("top", "right", "left"):
                ax_top.spines[spine].set_visible(False)
            ax_top.spines["bottom"].set_color("#9fb3c8")
            ax_top.spines["bottom"].set_linewidth(0.7)
            ax_top.set_yticks([])
            ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

            for spine in ("top", "right", "bottom"):
                ax_right.spines[spine].set_visible(False)
            ax_right.spines["left"].set_color("#9fb3c8")
            ax_right.spines["left"].set_linewidth(0.7)
            ax_right.set_xticks([])
            ax_right.tick_params(axis="y", which="both", left=False, labelleft=False)

            if r_idx == 0:
                ax_top.set_title(m_name, fontsize=10.2, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"{pair_label}\nlog1p({py.replace('_PROT', '')})", fontsize=8.4)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xlabel(f"log1p({px.replace('_PROT', '')})", fontsize=8.2, labelpad=2.5)

        for ax_top in row_top_axes:
            ax_top.set_ylim(0.0, max(row_top_max * 1.08, 1e-6))
        for ax_right in row_right_axes:
            ax_right.set_xlim(0.0, max(row_right_max * 1.08, 1e-6))

    legend_handles = [
        Patch(facecolor="#d9e2ec", edgecolor="#486581", lw=0.8, label="All stained cells (√density)"),
        *[
            Line2D([0], [0], marker="o", color=coexp_palette[ct], lw=1.4, markersize=4.8, label=ct)
            for ct in reversed(draw_order)
        ],
        Line2D([0], [0], color="#7b8794", ls=":", lw=1.0, label="3-count cutoff (log1p 3)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.962),
        ncol=5,
        fontsize=8.2,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.suptitle(
        "Mulè et al. (2022) PBMCs: False marker coexpression & marginal √-densities (stained cells)",
        fontsize=11.4,
        fontweight="bold",
        y=0.992,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return coexp_stats


def _render_coexp_from_cache(cache_path: Path, out_path: Path) -> None:
    """Render pbmc_coexpression.png directly from a cached 6-marker .npz archive."""
    data = np.load(cache_path, allow_pickle=False)
    markers = [str(m) for m in data["markers"].tolist()]
    raw_df = pd.DataFrame(data["raw"], columns=markers)
    tvi_df = pd.DataFrame(data["tvi"], columns=markers)
    nat_df = pd.DataFrame(data["nat_post"], columns=markers)
    gated_df = pd.DataFrame(data["nat_gated"], columns=markers)
    scvi_ver = str(data["scvi_version"].item()) if "scvi_version" in data else None
    stats = plot_coexpression_figure(
        raw_df,
        tvi_df,
        nat_df,
        gated_df,
        data["stained_mask"].astype(bool),
        data["all_coarse"].astype(str),
        out_path,
        scvi_version=scvi_ver,
        seed=0,
    )
    print(json.dumps(stats, indent=2), flush=True)


def main() -> None:
    """Refit Mulè PBMC showcase models and regenerate user-guide figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--coexp-cache",
        type=Path,
        default=None,
        help="Optional cached 6-marker .npz archive to regenerate only pbmc_coexpression.png without refitting.",
    )
    args, _ = parser.parse_known_args()
    if args.coexp_cache is not None:
        _render_coexp_from_cache(args.coexp_cache, OUT / "pbmc_coexpression.png")
        return
    adata_base = ad.read_h5ad(MULE_H5AD)
    amb = AmbientProfile.from_dict(json.loads(MULE_AMBIENT.read_text()))

    m1, adata = _fit_full(adata_base, amb, seed=0)
    m2, adata2 = _fit_full(adata_base, amb, seed=1)

    t0_tvi = time.perf_counter()
    adata_tvi = adata_base.copy()
    adata_tvi.uns.pop("_scvi_uuid", None)
    scvi.settings.seed = 0
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    scvi.model.TOTALVI.setup_anndata(adata_tvi, protein_expression_obsm_key="protein", batch_key="batch")
    tvi = scvi.model.TOTALVI(adata_tvi)
    tvi.train(max_epochs=150, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    _, tvi_native = tvi.get_normalized_expression(
        n_samples=10,
        include_protein_background=False,
        return_mean=True,
        gene_list=[adata_tvi.var_names[0]],
    )
    print(f"Fitted totalVI seed=0 in {time.perf_counter() - t0_tvi:.1f}s", flush=True)

    metrics_out: dict[str, object] = {}

    donors_only_mask = (adata.obs["sample"].astype(str) != "unstained").to_numpy()
    donors_only = adata[donors_only_mask].copy()
    donor_ids = sorted(s for s in adata.obs["sample"].astype(str).unique() if s != "unstained")
    rng = np.random.default_rng(0)

    # 1. UMAP + background removal using native_posterior
    print("1/7 Generating pbmc_umap_markers.png...", flush=True)
    u1 = m1.get_latent_representation(adata, give_z=False)
    decomp1 = m1.get_protein_noise_decomposition(adata, n_draws=5, batch_size=512)
    nat_post = decomp1["native_posterior"]
    raw_prot = adata.obsm["protein"]

    sub_idx = np.sort(rng.choice(adata.n_obs, size=15_000, replace=False))
    ad_sub = adata[sub_idx].copy()
    ad_sub.obsm["X_hdprovi_u"] = u1[sub_idx]
    sc.pp.neighbors(ad_sub, use_rep="X_hdprovi_u", n_neighbors=15, random_state=0)
    sc.tl.umap(ad_sub, random_state=0)
    umap_xy = ad_sub.obsm["X_umap"]

    coarse = ad_sub.obs["celltypist"].map(_coarse_ct)
    palette = {
        "CD4 T cells": "#4e79a7",
        "CD8 / MAIT T": "#59a14f",
        "NK cells": "#f28e2b",
        "B cells": "#e15759",
        "Monocytes": "#b07aa1",
        "Dendritic cells": "#76b7b2",
        "Other": "#bab0ac",
    }
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True
    )
    for ct, color in palette.items():
        m = (coarse == ct).to_numpy()
        if m.any():
            ax1.scatter(umap_xy[m, 0], umap_xy[m, 1], s=2.2, alpha=0.7, c=color, label=ct, rasterized=True)
    ax1.set_xlabel("UMAP 1 (cell state u)")
    ax1.set_ylabel("UMAP 2 (cell state u)")
    ax1.set_title("Mulè et al. (2022) PBMC cohort (53,974 cells, 20 donors)")
    ax1.legend(markerscale=3.5, fontsize=8.3, loc="lower left")

    bio_prots = list(nat_post.columns)
    markers = [
        ("CD8_PROT", {"CD8 / MAIT T"}, "CD8 (non-CD8 T)"),
        ("CD16_PROT", {"NK cells", "Monocytes"}, "CD16 (non-NK / Mono)"),
        ("CD3_PROT", {"CD4 T cells", "CD8 / MAIT T"}, "CD3 (non-T cells)"),
        ("CD14_PROT", {"Monocytes"}, "CD14 (non-Monocytes)"),
        ("CD19_PROT", {"B cells"}, "CD19 (non-B cells)"),
    ]
    all_coarse = adata.obs["celltypist"].map(_coarse_ct).to_numpy()
    unstained_mask = (adata.obs["sample"].astype(str) == "unstained").to_numpy()
    stained_mask = ~unstained_mask

    rows = []
    pbmc_marker_stats = {}
    for prot, pos_cts, label in markers:
        neg_m = stained_mask & (~np.isin(all_coarse, list(pos_cts)))
        pos_m = stained_mask & np.isin(all_coarse, list(pos_cts))
        rv, nv = float(np.median(raw_prot.loc[neg_m, prot])), float(np.median(nat_post.loc[neg_m, prot]))
        pv_r, pv_n = float(np.median(raw_prot.loc[pos_m, prot])), float(np.median(nat_post.loc[pos_m, prot]))
        rows.append((label, rv, nv))
        pbmc_marker_stats[prot] = {"pos_raw": pv_r, "pos_nat": pv_n, "neg_raw": rv, "neg_nat": nv}
        print(f"  {prot}: pos {pv_r:.1f}->{pv_n:.1f} | neg {rv:.1f}->{nv:.1f}", flush=True)
    unst_raw_med = float(np.median(raw_prot.loc[unstained_mask, bio_prots].to_numpy()))
    unst_nat_med = float(np.median(nat_post.loc[unstained_mask, bio_prots].to_numpy()))
    rows.append(("Unstained control\n(median, 83 ADTs)", unst_raw_med, unst_nat_med))
    metrics_out["umap_markers"] = pbmc_marker_stats | {"unstained_raw_med": unst_raw_med, "unstained_nat_med": unst_nat_med}
    y = np.arange(len(rows))
    raw_vals, nat_vals = [r[1] for r in rows], [r[2] for r in rows]
    ax2.barh(y + 0.19, raw_vals, height=0.35, color="#c4beb9", edgecolor="#8c8682", lw=0.5, label="Raw ADT")
    ax2.barh(y - 0.19, nat_vals, height=0.35, color="#2b6cb0", edgecolor="#1a4971", lw=0.5, label="HDProVI native_posterior")
    for i, (rv, nv) in enumerate(zip(raw_vals, nat_vals, strict=True)):
        ax2.text(rv + 0.5, i + 0.19, f"{rv:.1f}", va="center", ha="left", fontsize=7.8, color="#555555")
        ax2.text(nv + 0.5, i - 0.19, f"{nv:.1f}", va="center", ha="left", fontsize=7.8, color="#1a4971", fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(raw_vals) * 1.2)
    ax2.grid(axis="x", alpha=0.25, ls="--")
    ax2.set_xlabel("Median count in off-target / control cells")
    ax2.set_title("Background removal in off-target & unstained cells")
    ax2.legend(fontsize=8.4, loc="lower right")
    fig.savefig(OUT / "pbmc_umap_markers.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Before vs after decontamination UMAPs (using native_posterior)
    print("2/8 Generating pbmc_umap_before_after.png...", flush=True)
    ba_markers = [
        ("CD57_PROT", "CD57 (Temra CD8 / NK)"),
        ("CD163_PROT", "CD163 (Monocytes)"),
        ("CD19_PROT", "CD19 (B cells)"),
        ("CD16_PROT", "CD16 (NK / NC-Mono)"),
    ]
    ba_stats = {}
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.4), sharex=True, sharey=True, constrained_layout=True)
    for col, (prot, title) in enumerate(ba_markers):
        raw_all = raw_prot[prot].to_numpy()
        nat_all = nat_post[prot].to_numpy()
        pct_rem = 100.0 * (1.0 - nat_all.sum() / max(raw_all.sum(), 1e-8))
        med_raw, med_nat = float(np.median(raw_all)), float(np.median(nat_all))
        ba_stats[prot] = {"pct_removed": pct_rem, "med_raw": med_raw, "med_nat": med_nat}
        raw_log, nat_log = np.log1p(raw_all[sub_idx]), np.log1p(nat_all[sub_idx])
        vmax = float(np.percentile(raw_log, 99.5))
        print(f"  UMAP {prot}: {pct_rem:.0f}% removed | med {med_raw:.0f} -> {med_nat:.2f}", flush=True)
        for row, (vals, row_label) in enumerate(
            [(raw_log, "Before: Raw log1p(ADT)"), (nat_log, "After: HDProVI log1p(native_posterior)")]
        ):
            ax = axes[row, col]
            order = np.argsort(vals)
            sc_plot = ax.scatter(
                umap_xy[order, 0], umap_xy[order, 1], c=vals[order], cmap="viridis", vmin=0.0, vmax=vmax, s=2.0, alpha=0.85, rasterized=True
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{title}\n({pct_rem:.0f}% removed | med {med_raw:.0f} → {med_nat:.2f})", fontsize=9.2)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=8.8, fontweight="bold")
            if row == 1:
                cbar = fig.colorbar(sc_plot, ax=ax, location="bottom", fraction=0.055, pad=0.04, aspect=24)
                cbar.ax.tick_params(labelsize=7.5)
                cbar.set_label("log1p(count)", fontsize=8.0)
    fig.suptitle(
        "Mulè et al. (2022) PBMCs: Raw ADT vs. HDProVI denoised native_posterior (shared scale per marker)",
        fontsize=11.0,
    )
    fig.savefig(OUT / "pbmc_umap_before_after.png", bbox_inches="tight")
    plt.close(fig)
    metrics_out["umap_before_after"] = ba_stats

    # 3. False marker coexpression comparison (Raw vs totalVI vs HDProVI native_posterior vs compound-gated)
    print("3/8 Generating pbmc_coexpression.png...", flush=True)
    gated_mask = m1.gate_proteins(
        adata,
        threshold=0.5,
        min_native_counts=3.0,
        min_fold_over_background=2.0,
        n_draws=5,
        batch_size=512,
    )
    nat_gated = nat_post * gated_mask.loc[nat_post.index, nat_post.columns].fillna(False).to_numpy(dtype=float)
    coexp_stats = plot_coexpression_figure(
        raw_prot,
        tvi_native,
        nat_post,
        nat_gated,
        stained_mask,
        all_coarse,
        OUT / "pbmc_coexpression.png",
        scvi_version=str(scvi.__version__),
        seed=0,
    )
    metrics_out["coexpression"] = coexp_stats

    # 4. Diagnostics (with new rare_marker_fg_p995=0.50 default!)
    print("4/8 Generating diagnostics.png...", flush=True)
    marker_pairs = {
        "CD3_PROT": "CD3D",
        "CD19_PROT": "MS4A1",
        "CD14_PROT": "CD14",
        "CD8_PROT": "CD8A",
        "CD4_PROT": "CD4",
        "CD16_PROT": "FCGR3A",
        "CD56_PROT": "NCAM1",
    }
    report = m1.run_diagnostics(adata, cell_type_key="celltypist", marker_pairs=marker_pairs, n_draws=3)
    collapse = report.tables["protein_collapse"].copy()
    ppc = report.tables["donor_ppc"].copy()
    print(f"  Diagnostics switched_off={report.switched_off_proteins}, CD303 status={collapse.loc['CD303_PROT', 'status']} (p995_pos={collapse.loc['CD303_PROT', 'p995_pos_prob']:.3f})", flush=True)

    flagged = collapse[collapse["status"].isin(["FAIL", "WARN"])].sort_values("native_fraction")
    canon_show = [
        p
        for p in ["CD303_PROT", "CD14_PROT", "CD56_PROT", "CD16_PROT", "CD19_PROT", "CD8_PROT", "CD45RA_PROT", "HLA-DR_PROT", "CD20_PROT", "CD3_PROT", "CD4_PROT"]
        if p in collapse.index and p not in flagged.index
    ]
    shown = pd.concat([flagged, collapse.loc[canon_show]]).sort_values("native_fraction")
    status_colors = {"FAIL": "#d62728", "WARN": "#f28e2b", "OK": "#2ca02c", "UNMEASURED": "#999999"}
    colors = [status_colors.get(s, "#2ca02c") for s in shown["status"]]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True
    )
    y = np.arange(len(shown))
    ax1.barh(y, shown["native_fraction"].to_numpy(), color=colors, height=0.72, edgecolor="white", lw=0.4)
    ax1.axvline(0.05, color="#b22222", ls="--", lw=1.0, alpha=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([p.replace("_PROT", "") for p in shown.index], fontsize=8.2)
    ax1.set_xlim(0, 1.05)
    ax1.grid(axis="x", alpha=0.25, ls="--")
    ax1.set_xlabel("Native signal share (native / total expected)")
    ax1.set_title("Protein signal health (rare-marker aware)")
    ax1.legend(
        handles=[
            Patch(facecolor="#2ca02c", label=f"OK ({int((collapse['status'] == 'OK').sum())} / {len(collapse)}, incl. pDC CD303)"),
            Patch(facecolor="#f28e2b", label=f"WARN ({int((collapse['status'] == 'WARN').sum())})"),
            Patch(facecolor="#d62728", label=f"FAIL ({int((collapse['status'] == 'FAIL').sum())})"),
        ],
        fontsize=8.0,
        loc="lower right",
    )
    obs_m, pred_m = ppc["observed_mean"].to_numpy(), ppc["predicted_mean"].to_numpy()
    r_ppc = float(np.corrcoef(obs_m, pred_m)[0, 1])
    lim = float(max(obs_m.max(), pred_m.max())) * 1.04
    ax2.scatter(obs_m, pred_m, s=11, alpha=0.45, color="#2b6cb0", edgecolors="none", rasterized=True)
    ax2.plot([0, lim], [0, lim], color="#333333", ls="--", lw=1.1, label="Identity (y = x)")
    ax2.set_xlim(-lim * 0.02, lim)
    ax2.set_ylim(-lim * 0.02, lim)
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(alpha=0.25, ls="--")
    ax2.set_xlabel("Observed donor × protein mean count")
    ax2.set_ylabel("Predicted donor × protein mean count")
    ax2.set_title(f"Donor posterior predictive check (21 samples × 83 ADTs)\nPearson r = {r_ppc:.4f}")
    ax2.legend(fontsize=8.3, loc="upper left")
    fig.savefig(OUT / "diagnostics.png", bbox_inches="tight")
    plt.close(fig)
    metrics_out["diagnostics"] = {
        "n_ok": int((collapse["status"] == "OK").sum()),
        "n_warn": int((collapse["status"] == "WARN").sum()),
        "n_fail": int((collapse["status"] == "FAIL").sum()),
        "n_total": int(len(collapse)),
        "switched_off": list(report.switched_off_proteins),
        "cd303_p995_pos_prob": float(collapse.loc["CD303_PROT", "p995_pos_prob"]),
        "ppc_pearson_r": r_ppc,
    }

    # 5. Decontamination diff
    print("5/8 Generating decontamination_diff.png...", flush=True)
    diff = m1.get_decontamination_diff(adata, group_key=None, n_draws=3)
    fdiff, cdiff = diff["feature_diff"].copy(), diff["cell_diff"].copy()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.0, 1.25]}, constrained_layout=True
    )
    x_raw, y_nat = np.log1p(fdiff["raw_sum"].to_numpy()), np.log1p(fdiff["native_sum"].to_numpy())
    hi = fdiff["pct_diff"].to_numpy() >= 25.0
    ax1.scatter(x_raw[~hi], y_nat[~hi], s=32, alpha=0.8, color="#4e79a7", edgecolors="white", lw=0.4, label="< 25% removed")
    ax1.scatter(x_raw[hi], y_nat[hi], s=38, alpha=0.88, color="#e15759", edgecolors="white", lw=0.4, label="≥ 25% removed")
    lo, hi_lim = min(x_raw.min(), y_nat.min()) - 0.4, max(x_raw.max(), y_nat.max()) + 0.4
    ax1.plot([lo, hi_lim], [lo, hi_lim], color="0.35", ls="--", lw=1.0)
    for prot, (dx, dy) in {"CD223_PROT": (8, -6), "CD294_PROT": (8, 4), "IgA_PROT": (8, -10), "CD57_PROT": (-46, -12), "CD163_PROT": (-54, 4), "CD8_PROT": (-42, 6)}.items():
        if prot in fdiff.index:
            px, py = float(np.log1p(fdiff.loc[prot, "raw_sum"])), float(np.log1p(fdiff.loc[prot, "native_sum"]))
            ax1.annotate(prot.replace("_PROT", ""), (px, py), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, fontweight="bold", color="#222222", arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.7})
    ax1.set_xlim(lo, hi_lim)
    ax1.set_ylim(lo, hi_lim)
    ax1.grid(alpha=0.25, ls="--")
    ax1.set_xlabel("log1p(Raw ADT sum across cohort)")
    ax1.set_ylabel("log1p(Denoised native ADT sum)")
    ax1.set_title("Pre- vs. post-decontamination (83 biological ADTs)")
    ax1.legend(fontsize=8.3, loc="upper left")

    sample_ids = adata.obs["sample"].astype(str).to_numpy()
    order_samples = sorted(s for s in np.unique(sample_ids) if s != "unstained") + ["unstained"]
    box_data = [cdiff.loc[sample_ids == s, "pct_adt_removed"].to_numpy() for s in order_samples]
    bp = ax2.boxplot(box_data, tick_labels=order_samples, showfliers=False, patch_artist=True, widths=0.62, medianprops={"color": "#222222", "lw": 1.4})
    for patch, s in zip(bp["boxes"], order_samples, strict=True):
        patch.set_facecolor("#e15759" if s == "unstained" else "#9ecae1")
        patch.set_edgecolor("#a61e22" if s == "unstained" else "#3182bd")
        patch.set_alpha(0.85)
    ax2.axhline(0.0, color="0.45", ls="--", lw=0.9)
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.tick_params(axis="x", rotation=50, labelsize=8.0)
    ax2.set_ylabel("% ADT counts removed per cell")
    ax2.set_xlabel("Sample (20 stained donors + unstained control)")
    ax2.set_title("Per-sample decontamination distribution")
    fig.savefig(OUT / "decontamination_diff.png", bbox_inches="tight")
    plt.close(fig)
    unst_rem_med = float(np.median(box_data[-1]))
    stained_rem_med = float(np.median([np.median(b) for b in box_data[:-1]]))
    metrics_out["decontamination_diff"] = {"unstained_median_pct_removed": unst_rem_med, "stained_median_pct_removed": stained_rem_med}
    print(f"  Unstained median % removed: {unst_rem_med:.1f}%, stained median: {stained_rem_med:.1f}%", flush=True)

    # 6. Cohort age DA + sample clouds
    print("6/8 Generating cohort_age_and_clouds.png...", flush=True)
    ct_counts = donors_only.obs["celltypist"].value_counts()
    major_cts = ct_counts[ct_counts >= 1500].index.tolist()
    da_all = m1.differential_abundance_test(adata=adata, group_key="age_group", cell_type_key="celltypist", sample_subset=donor_ids, k=30, min_samples_per_group=5, n_permutations=199)
    da = da_all.loc[da_all.index.isin(major_cts)]
    div = m1.get_sample_divergence(adata, k=15, latent="z", max_cells_per_sample=250)
    div_d = div.loc[donor_ids, donor_ids].copy()
    div_d.attrs = dict(div.attrs)
    emb = m1.get_sample_embedding(divergence=div_d, n_bootstrap=3)
    perm = m1.sample_group_test("age_group", divergence=div_d, adata=adata, min_samples_per_group=5)
    audit_idx = np.sort(rng.choice(np.flatnonzero(donors_only_mask), size=4000, replace=False))
    audit = m1.audit_sample_effects(adata=adata, indices=audit_idx, k=15, n_splits=2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True)
    da_plot = da.sort_values("statistic")
    ax1.barh(da_plot.index.astype(str), da_plot["statistic"], color=["#d62728" if p < 0.05 else "#4e79a7" for p in da_plot["pvalue"]], height=0.68, edgecolor="white", lw=0.4)
    ax1.axvline(0.0, color="0.35", ls="--", lw=1.0)
    for i, (_, row) in enumerate(da_plot.iterrows()):
        offset = 0.025 if row["statistic"] >= 0 else -0.025
        ha = "left" if row["statistic"] >= 0 else "right"
        ax1.text(row["statistic"] + offset, i, f"p={row['pvalue']:.3f}", va="center", ha=ha, fontsize=8.0, fontweight="bold" if row["pvalue"] < 0.05 else "normal")
    ax1.grid(axis="x", alpha=0.25, ls="--")
    ax1.set_xlabel("Differential abundance score (old vs. young)")
    ax1.set_title("Donor-aware DA across age groups (n = 20 donors)")
    ax1.set_xlim(da_plot["statistic"].min() - 0.36, da_plot["statistic"].max() + 0.36)

    sample_meta = donors_only.obs.drop_duplicates("sample").set_index("sample")
    share = emb.attrs["variance_share"]
    snr = audit["signal_to_noise_ratio"]
    proc_r = emb.attrs["procrustes_stability"]["procrustes_correlation_mean"]
    for grp_name, grp in emb.groupby(sample_meta.loc[emb.index, "age_group"], observed=True):
        ax2.scatter(grp["MDS1"], grp["MDS2"], s=80, c={"young": "#1b9e77", "old": "#d95f02"}[str(grp_name)], edgecolors="white", lw=0.7, label=f"{grp_name} (n={len(grp)})", zorder=3)
        for sid, row in grp.iterrows():
            ax2.annotate(str(sid), (row["MDS1"], row["MDS2"]), xytext=(5, 4), textcoords="offset points", fontsize=7.8)
    ax2.grid(alpha=0.25, ls="--")
    ax2.margins(0.12)
    ax2.set_xlabel(f"MDS1 ({100 * share[0]:.1f}% var)")
    ax2.set_ylabel(f"MDS2 ({100 * share[1]:.1f}% var)")
    ax2.set_title(
        f"Sample cloud MDS (PERMANOVA R²={perm['permanova']['R2']:.2f}, p={perm['permanova']['pvalue']:.3f})\n"
        f"Null-floor audit SNR = {snr:.1f}× | Procrustes r = {proc_r:.2f}"
    )
    ax2.legend(fontsize=8.6, loc="upper left")
    fig.savefig(OUT / "cohort_age_and_clouds.png", bbox_inches="tight")
    plt.close(fig)
    metrics_out["cohort_age"] = {
        "permanova_r2": float(perm["permanova"]["R2"]),
        "permanova_p": float(perm["permanova"]["pvalue"]),
        "audit_snr": float(snr),
        "procrustes_r": float(proc_r),
        "mds1_var_pct": float(100 * share[0]),
        "mds2_var_pct": float(100 * share[1]),
    }
    print(f"  Age PERMANOVA R2={perm['permanova']['R2']:.3f}, p={perm['permanova']['pvalue']:.3f}, SNR={snr:.2f}, procrustes={proc_r:.3f}", flush=True)

    # 7. Sex DE + two-seed stability of native_posterior
    print("7/8 Generating sex_de_and_stability.png...", flush=True)
    de_sex = m1.differential_expression(adata, group1="M", group2="F", group_key="sex", cell_type_key="celltypist", cell_type="Tcm/Naive helper T cells", n_bootstrap=200)
    rna_de = de_sex["rna"].dropna(subset=["lfc_mean", "prob_de"])

    stab_idx = np.sort(rng.choice(adata.n_obs, size=5000, replace=False))
    ad_stab1, ad_stab2 = adata[stab_idx].copy(), adata2[stab_idx].copy()
    d1_sub = m1.get_protein_noise_decomposition(ad_stab1, n_draws=5, batch_size=512)
    d2_sub = m2.get_protein_noise_decomposition(ad_stab2, n_draws=5, batch_size=512)
    prot_stab = summarize_protein_seed_stability({0: d1_sub, 1: d2_sub}, component="native_posterior")
    lat_stab = latent_stability({0: m1.get_latent_representation(ad_stab1, give_z=False), 1: m2.get_latent_representation(ad_stab2, give_z=False)})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), constrained_layout=True)
    highlight = {"RPS4Y1", "XIST", "DDX3Y", "UTY"}
    is_hl = rna_de.index.isin(highlight)
    ax1.scatter(rna_de.loc[~is_hl, "lfc_mean"], rna_de.loc[~is_hl, "prob_de"], s=14, alpha=0.45, c="#8c8c8c", rasterized=True)
    ax1.scatter(rna_de.loc[is_hl, "lfc_mean"], rna_de.loc[is_hl, "prob_de"], s=52, c="#d62728", edgecolors="white", lw=0.6, zorder=4)
    callouts = {"XIST": (10, -4), "UTY": (-38, -22), "DDX3Y": (-8, -38), "RPS4Y1": (-10, -20)}
    for g, row in rna_de.loc[is_hl].iterrows():
        dx, dy = callouts[str(g)]
        ax1.annotate(str(g), (row["lfc_mean"], row["prob_de"]), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#a61e22", arrowprops={"arrowstyle": "-", "color": "#a61e22", "lw": 0.8})
    ax1.axvline(0.5, color="0.5", ls=":", lw=1.0)
    ax1.axvline(-0.5, color="0.5", ls=":", lw=1.0)
    ax1.set_xlim(-5.5, 6.4)
    ax1.set_ylim(-0.04, 1.07)
    ax1.grid(alpha=0.25, ls="--")
    ax1.set_xlabel("Counterfactual log2 fold-change (Male vs. Female)")
    ax1.set_ylabel("Bootstrap P(|LFC| > 0.5)")
    ax1.set_title("Calibrated donor-bootstrapped RNA DE (CD4 T sex control)")

    r_col = [c for c in prot_stab.columns if "spearman" in c.lower()][0]
    vals = prot_stab[r_col].dropna().sort_values()
    ax2.hist(vals, bins=18, color="#4e79a7", edgecolor="white", lw=0.7)
    ax2.axvline(float(vals.median()), color="#d62728", ls="--", lw=1.6, label=f"Median r = {vals.median():.3f}")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.set_xlabel("Cross-seed Spearman correlation (native_posterior)")
    ax2.set_ylabel(f"Number of biological proteins ({len(vals)} total)")
    knn_ov = float(lat_stab["knn_overlap_mean"])
    ax2.set_title(f"Two-seed stability (seeds 0 vs 1)\nLatent u kNN overlap = {knn_ov:.2f}")
    ax2.legend(fontsize=8.8, loc="upper left")
    fig.savefig(OUT / "sex_de_and_stability.png", bbox_inches="tight")
    plt.close(fig)
    metrics_out["sex_de_stability"] = {
        "n_de_genes": int(rna_de["is_de_fdr"].sum()),
        "n_hvgs": int(len(rna_de)),
        "highlights": {str(g): {"lfc_mean": float(r["lfc_mean"]), "prob_de": float(r["prob_de"])} for g, r in rna_de.loc[is_hl].iterrows()},
        "native_posterior_spearman_median": float(vals.median()),
        "u_knn_overlap": knn_ov,
    }
    print(f"  Sex DE total is_de_fdr={int(rna_de['is_de_fdr'].sum())}, highlights:\n{rna_de.loc[is_hl, ['lfc_mean', 'prob_de', 'is_de_fdr']]}", flush=True)
    print(f"  Two-seed native_posterior Spearman median={vals.median():.3f}, u kNN overlap={knn_ov:.3f}", flush=True)

    # 8. Query mapping OOD with newest protein_dropout_rate=0.15 default + distance_ratio/support_tier!
    print("8/8 Fitting 18-donor reference with protein_dropout_rate=0.15 & generating query_ood.png...", flush=True)
    ref_mask = (~adata_base.obs["sample"].astype(str).isin(HELD_OUT + ["unstained"])).to_numpy()
    q_mask = adata_base.obs["sample"].astype(str).isin(HELD_OUT).to_numpy()
    ref_ad = adata_base[ref_mask].copy()
    ref_ad.uns.pop("_scvi_uuid", None)
    q_base = adata_base[q_mask].copy()
    scvi.settings.seed = 0
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    HDProVI.setup_anndata(ref_ad, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    ref_model = HDProVI(ref_ad, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=amb, isotype_names=ISOTYPES)
    ref_model.train(max_epochs=100, n_epochs_kl_warmup=60, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)

    q_amb = AmbientProfile(
        feature_names=amb.feature_names,
        profile=np.stack([amb.profile, amb.profile]),
        log1p_mean=np.stack([amb.log1p_mean, amb.log1p_mean]),
        log1p_sd=np.stack([amb.log1p_sd, amb.log1p_sd]),
        dsb_log_mean=np.stack([amb.dsb_log_mean, amb.dsb_log_mean]),
        dsb_log_sd=np.stack([amb.dsb_log_sd, amb.dsb_log_sd]),
        n_cell_free=amb.n_cell_free,
        droplet_counts=np.stack([amb.droplet_counts, amb.droplet_counts]) if amb.droplet_counts is not None else None,
        index=tuple(HELD_OUT),
        index_key="sample",
        n_empty_droplets={s: int(amb.n_cell_free) for s in HELD_OUT},
    )
    q_cite = q_base.copy()
    q_cite.uns.pop("_scvi_uuid", None)
    prep_cite = HDProVI.prepare_query_anndata(q_cite, ref_model)
    qm_cite = HDProVI.load_query_data(prep_cite, ref_model, ambient_profile=q_amb, accelerator="gpu")
    qm_cite.train(max_epochs=25, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    ood_full = qm_cite.get_query_ood_diagnostics(prep_cite)

    q_rna = q_base.copy()
    q_rna.uns.pop("_scvi_uuid", None)
    del q_rna.obsm["protein"]
    prep_rna = HDProVI.prepare_query_anndata(q_rna, ref_model)
    qm_rna = HDProVI.load_query_data(prep_rna, ref_model, accelerator="gpu")
    qm_rna.train(max_epochs=25, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    ood_rna = qm_rna.get_query_ood_diagnostics(prep_rna)

    thresh = float(ood_full.attrs.get("ood_threshold", np.nan))
    if not np.isfinite(thresh) and ood_full["is_ood"].any():
        thresh = float(ood_full.loc[ood_full["is_ood"], "knn_distance_to_ref"].min())

    u_ref = ref_model.get_latent_representation(ref_ad, give_z=False)
    u_qf = qm_cite.get_latent_representation(prep_cite, give_z=False)
    pca = PCA(n_components=2, random_state=0).fit(u_ref)
    ref_xy, qf_xy = pca.transform(u_ref), pca.transform(u_qf)
    r_sub = rng.choice(len(ref_xy), size=min(8000, len(ref_xy)), replace=False)
    q_sub = rng.choice(len(qf_xy), size=min(3000, len(qf_xy)), replace=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), constrained_layout=True)
    ax1.scatter(ref_xy[r_sub, 0], ref_xy[r_sub, 1], s=4, c="#d4d4d4", alpha=0.55, label="Reference (18 donors)", rasterized=True)
    tier_sub = ood_full["support_tier"].to_numpy()[q_sub]
    tier_styles = [
        ("in_support", "in_support (ratio ≤ 1.0)", "#1b9e77", 7, 0.65),
        ("moderate_shift", "moderate_shift (1.0 < ratio ≤ 1.5)", "#d95f02", 9, 0.78),
        ("severe_ood", "severe_ood (ratio > 1.5)", "#e41a1c", 12, 0.85),
    ]
    for tier_key, tier_lbl, tier_col, sz, alp in tier_styles:
        tm = tier_sub == tier_key
        if tm.any():
            ax1.scatter(qf_xy[q_sub][tm, 0], qf_xy[q_sub][tm, 1], s=sz, c=tier_col, alpha=alp, label=tier_lbl, rasterized=True)
    ax1.grid(alpha=0.2, ls="--")
    ax1.set_xlabel("u PC1")
    ax1.set_ylabel("u PC2")
    ax1.set_title("Held-out Mulè donors (d201, d256) mapped onto reference")
    ax1.legend(markerscale=2.0, fontsize=7.8, loc="lower left")

    def _tier_pcts(df_ood: pd.DataFrame) -> dict[str, float]:
        vc = df_ood["support_tier"].value_counts(normalize=True) * 100.0
        return {
            "in_support_pct": float(vc.get("in_support", 0.0)),
            "moderate_shift_pct": float(vc.get("moderate_shift", 0.0)),
            "severe_ood_pct": float(vc.get("severe_ood", 0.0)),
            "is_ood_pct": float(100.0 * df_ood["is_ood"].mean()),
        }

    cite_stats = _tier_pcts(ood_full)
    rna_stats = _tier_pcts(ood_rna)
    bp = ax2.boxplot(
        [ood_full["distance_ratio"].to_numpy(), ood_rna["distance_ratio"].to_numpy()],
        tick_labels=[
            f"CITE-seq query\n({cite_stats['in_support_pct']:.1f}% in_support, {cite_stats['moderate_shift_pct']:.1f}% mod, {cite_stats['severe_ood_pct']:.1f}% severe)",
            f"RNA-only query\n({rna_stats['in_support_pct']:.1f}% in_support, {rna_stats['moderate_shift_pct']:.1f}% mod, {rna_stats['severe_ood_pct']:.1f}% severe)",
        ],
        showfliers=False,
        patch_artist=True,
        widths=0.45,
        medianprops={"color": "#222222", "lw": 1.6},
    )
    for patch, color, edge in zip(bp["boxes"], ["#99d8c9", "#fdae6b"], ["#1b9e77", "#d95f02"], strict=True):
        patch.set_facecolor(color)
        patch.set_edgecolor(edge)
        patch.set_lw(1.1)
    ax2.axhline(1.0, color="#d95f02", ls="--", lw=1.2, label="in_support cutoff (ratio = 1.0)")
    ax2.axhline(1.5, color="#e41a1c", ls=":", lw=1.3, label="severe_ood cutoff (ratio = 1.5)")
    ax2.legend(fontsize=8.0, loc="upper left")
    ax2.grid(axis="y", alpha=0.25, ls="--")
    ax2.tick_params(axis="x", labelsize=8.0)
    ax2.set_ylabel("Distance ratio (kNN distance / ref 95th pct)")
    ax2.set_title("OOD distance ratio & support tiers (p_drop = 0.15)")
    fig.savefig(OUT / "query_ood.png", bbox_inches="tight")
    plt.close(fig)
    metrics_out["query_ood"] = {"cite_seq": cite_stats, "rna_only": rna_stats, "ref_threshold": thresh}
    (Path(__file__).resolve().parent / "latest_metrics.json").write_text(json.dumps(metrics_out, indent=2))
    print(f"  Query OOD (p_drop=0.15): CITE-seq={cite_stats['is_ood_pct']:.1f}%, RNA-only={rna_stats['is_ood_pct']:.1f}%", flush=True)
    print("ALL 8 FIGURES REGENERATED WITH NEWEST HDPROVI DEFAULTS!", flush=True)


if __name__ == "__main__":
    main()
