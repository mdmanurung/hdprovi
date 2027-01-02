"""Render Extended Data Figure 8 comparing HDProVI against other ADT denoisers.

Run:     PYTHONPATH=src:experiments/figures .venv/bin/python -W ignore experiments/figures/supp/make_ed_fig8.py
Inputs:  $HDPROVI_METHOD_COMPARISON_DIR/tables/denoise.tsv, denoise_pairs.tsv
         $HDPROVI_METHOD_COMPARISON_DIR/umaps/protein_{tenx_3p_v3,mule}.parquet
Outputs: output/{png,pdf}/ed_fig8.{png,pdf}
         output/tables/ed_fig8_metrics.tsv   dataset x method x seed x metric, as drawn in panel a
         output/tables/ed_fig8_best.tsv      best method(s) per dataset and metric, the yellow rows of panel a
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common.style import DOUBLE_COL_IN, OUT_TABLES, apply_nature_style, save_pub_figure

_DATA_DIR = Path(os.environ.get("HDPROVI_DATA_DIR", Path(__file__).resolve().parents[3] / "data"))
SOURCE = Path(os.environ.get("HDPROVI_METHOD_COMPARISON_DIR", _DATA_DIR / "method_comparison"))
SEED = 20261107
DATASETS = {"sim_realistic": "Simulation", "sim_stress": "Stress\nsimulation", "pdc101": "pdc101\n(FACS)", "mule": "Mulè\nPBMC", "malt": "MALT\ntumour", "tenx_3p_v3": "10x 5k\nPBMC"}
ARMS = {
    "Raw": "#999999", "scAR": "#D55E00", "CellBender": "#CC79A7", "scPDA": "#009E73", "DecontPro": "#7F7F00",
    "totalVI": "#E69F00", "HDProVI": "#0072B2", "HDProVI (trained on all)": "#56B4E9",
}
# metric: title, axis limits, +1 if higher is better, margin within which methods tie for best
METRICS = {
    "removal": ("Background\nremoved (%) ↑", (-5, 105), 1, 1.0),
    "truth_rmse": ("Error against\nplanted truth ↓", (0, 1.25), -1, 0.01),
    "positive_kept": ("True positives\nkept (%) ↑", (30, 103), 1, 1.0),
    "auroc": ("Lineage AUROC\n(%) ↑", (64, 102), 1, 0.5),
    "false_pairs": ("False pairs, both\n≥ 3 counts (%) ↓", (-3, 103), -1, 0.5),
}
MAPS = ["Raw", "scAR", "CellBender", "scPDA", "DecontPro", "totalVI", "HDProVI"]
# One hue family per lineage: T blue, NK purple, B green, myeloid orange to pink
TYPES = {"CD4 T": "#1F78B4", "CD8 T": "#6BAED6", "other T": "#08306B", "NK": "#7B3294", "B": "#33A02C", "classical mono": "#E6550D", "non-classical mono": "#FDAE6B", "DC2": "#FFD92F", "pDC": "#E7298A", "Plasma cells": "#B2DF8A", "other": "#D3D3D3"}


def metrics() -> pd.DataFrame:
    """Long table of the drawn metrics; false pairs are the mean over the mutually exclusive marker pairs."""
    d = pd.read_csv(SOURCE / "tables" / "denoise.tsv", sep="\t")
    pairs = pd.read_csv(SOURCE / "tables" / "denoise_pairs.tsv", sep="\t")
    dual = pairs[pairs["role"] == "exclusive"].groupby(["dataset", "arm", "seed"], as_index=False)["dual_ge3"].mean()
    d = d.merge(dual.rename(columns={"dual_ge3": "false_pairs"}), on=["dataset", "arm", "seed"], how="left", validate="1:1")
    d[["removal", "auroc", "positive_kept", "false_pairs"]] *= 100
    long = d[d["arm"].isin(ARMS)].melt(id_vars=["dataset", "arm", "seed"], value_vars=list(METRICS), var_name="metric")
    return long.dropna(subset="value")


def best(long: pd.DataFrame) -> pd.DataFrame:
    """Best mean per dataset and metric among the denoisers, with every method inside the shared margin."""
    mean = long[long["arm"] != "Raw"].groupby(["dataset", "metric", "arm"], as_index=False)["value"].mean()
    sign = mean["metric"].map({k: v[2] for k, v in METRICS.items()})
    margin = mean["metric"].map({k: v[3] for k, v in METRICS.items()})
    top = (sign * mean["value"]).groupby([mean["dataset"], mean["metric"]]).transform("max")
    return mean[sign * mean["value"] >= top - margin]


def draw_metrics(fig, spec, long: pd.DataFrame, stars: pd.DataFrame):
    """Draw Panel A multi-dataset, multi-metric denoiser comparison."""
    # A dataset lists only the methods that have a run or a stated gap there
    arms = {ds: [a for a in ARMS if a != "HDProVI (trained on all)" or ds == "mule"] for ds in DATASETS}
    axes = spec.subgridspec(len(DATASETS), len(METRICS), wspace=0.1, hspace=0.12, height_ratios=[len(a) for a in arms.values()]).subplots(sharex="col", sharey="row")
    for r, (ds, name) in enumerate(DATASETS.items()):
        for c, (metric, (title, xlim, _, _)) in enumerate(METRICS.items()):
            ax = axes[r, c]
            if r == 0:
                ax.set_title(title, fontsize=6)
            sub = long[(long["dataset"] == ds) & (long["metric"] == metric)]
            if sub.empty:
                ax.set_axis_off()
                if ds == "malt":
                    ax.text(0.5, 1.05, "no planted truth\nin real data", transform=ax.transAxes, ha="center", va="center", fontsize=5, color="#666666")
                continue
            won = set(stars.loc[(stars["dataset"] == ds) & (stars["metric"] == metric), "arm"])
            for i, arm in enumerate(arms[ds]):
                colour = ARMS[arm]
                v = sub.loc[sub["arm"] == arm, "value"].to_numpy()
                if arm in won:
                    ax.axhspan(i - 0.46, i + 0.46, color="#F3E3A1", lw=0, zorder=0)
                if len(v) == 0:
                    ax.text(0.02, i, "not run", transform=ax.get_yaxis_transform(), va="center", fontsize=5, color="#888888")
                    continue
                if v.mean() < xlim[0]:
                    ax.text(0.02, i, f"◄ {v.mean():.0f}", transform=ax.get_yaxis_transform(), va="center", fontsize=5, color=colour)
                    continue
                ax.scatter(v, i + np.linspace(-0.2, 0.2, len(v)) * (len(v) > 1), s=3.5, color=colour, alpha=0.75, lw=0)
                ax.plot([v.mean()] * 2, [i - 0.38, i + 0.38], color=colour, lw=1.3)
            ax.set(yticks=range(len(arms[ds])), yticklabels=arms[ds], ylim=(len(arms[ds]) - 0.4, -0.6), xlim=xlim)
            ax.tick_params(labelsize=5, length=1.5)
            ax.grid(axis="x")
        axes[r, 0].set_ylabel(name, fontsize=6, fontweight="bold")
    fig.align_ylabels(axes[:, 0])
    # The truth column ends at the second row, so its tick labels go there
    axes[1, 1].set_xticks([0, 0.5, 1.0])
    axes[1, 1].tick_params(labelbottom=True)
    axes[2, 0].figure.text(0.985, 0.984, "yellow = best mean (ties shaded together)", fontsize=5, ha="right", va="bottom")
    return axes[0, 0]


def draw_maps(fig, spec):
    """Draw Panel B protein UMAP embeddings across denoising methods."""
    frames = {ds: pd.read_parquet(SOURCE / "umaps" / f"protein_{ds}.parquet") for ds in ("tenx_3p_v3", "mule")}
    rows = [(ds, by) for ds in frames for by in ("cell_type", "CD3", "CD14")]
    axes = spec.subgridspec(len(rows), len(MAPS), wspace=0.05, hspace=0.06).subplots()
    for r, (ds, by) in enumerate(rows):
        for c, method in enumerate(MAPS):
            ax = axes[r, c]
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if r == 0:
                ax.set_title(method, fontsize=6, pad=2)
            m = frames[ds][frames[ds]["method"] == method].sample(frac=1, random_state=SEED)
            if m.empty:
                if by == "CD3":
                    ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center", fontsize=5, color="#888888")
                continue
            if by == "cell_type":
                m = m.sort_values("cell_type", key=lambda s: s != "other", kind="stable")
                kw = {"c": m["cell_type"].map(TYPES)}
            else:
                kw = {"c": m[by].clip(lower=0), "cmap": "OrRd", "vmin": 0, "vmax": m[by].quantile(0.99)}
            ax.scatter(m["umap1"], m["umap2"], s=0.4, lw=0, rasterized=True, **kw)
        axes[r, 0].text(-0.14, 0.5, {"cell_type": "cell type"}.get(by, by), transform=axes[r, 0].transAxes, rotation=90, ha="center", va="center", fontsize=5.5)
    for r, name in ((1, "10x 5k PBMC"), (4, "Mulè PBMC")):
        axes[r, 0].text(-0.42, 0.5, name, transform=axes[r, 0].transAxes, rotation=90, ha="center", va="center", fontsize=6, fontweight="bold")
    # Corner arrows on the last row only
    corner = axes[-1, 0]
    for xy in ((0.28, -0.04), (0.0, 0.24)):
        corner.annotate("", xy=xy, xytext=(0, -0.04), xycoords="axes fraction", arrowprops={"arrowstyle": "-|>", "lw": 0.5, "color": "black", "mutation_scale": 4})
    corner.text(0.0, -0.07, "UMAP1, UMAP2", transform=corner.transAxes, fontsize=5, va="top")
    seen = set().union(*(f["cell_type"].unique() for f in frames.values()))
    axes[1, -1].legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=3, color=h, label=t) for t, h in TYPES.items() if t in seen], loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=5, handletextpad=0.1)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="OrRd", norm=plt.Normalize(0, 1)), cax=axes[4, -1].inset_axes([1.12, 0.1, 0.08, 0.8]), ticks=[0, 1])
    cb.ax.set_yticklabels(["0", "99th percentile\nof the method"], fontsize=5)
    cb.outline.set_linewidth(0.4)
    return axes[0, 0]


def main() -> None:
    """Build Extended Data Figure 8 and its metric summary tables."""
    apply_nature_style()
    long = metrics()
    stars = best(long)
    fig = plt.figure(figsize=(DOUBLE_COL_IN * 0.985, 9.3))
    halves = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.86], hspace=0.1, left=0.17, right=0.985, top=0.95, bottom=0.02)
    draw_metrics(fig, halves[0], long, stars)
    lower = halves[1].subgridspec(1, 2, width_ratios=[1, 0.12], wspace=0)
    draw_maps(fig, lower[0])
    for letter, y in (("A", 0.985), ("B", 0.452)):
        fig.text(0.005, y, letter, fontsize=9, fontweight="bold", va="top")
    long.to_csv(OUT_TABLES / "ed_fig8_metrics.tsv", sep="\t", index=False)
    stars.to_csv(OUT_TABLES / "ed_fig8_best.tsv", sep="\t", index=False)
    save_pub_figure(fig, "ed_fig8")
    print(stars.groupby(["metric", "dataset"])["arm"].agg(", ".join).to_string())


if __name__ == "__main__":
    main()
