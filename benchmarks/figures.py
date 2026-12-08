"""Figures of the default-configuration benchmark.

Purpose: show every arm on the three axes per data set, seeds as points, and the
    averaged differences the decision rule used.
Run: <scvi-test env>/bin/python benchmarks/figures.py
Inputs:
    benchmarks/results.tsv                      [decide.py]
    benchmarks/verdicts/{latent,denoise}/verdict.json [decide.py]
Outputs (docs/reviews/2026-12-08-default-benchmark/figures/, PNG and PDF):
    pareto_latent      batch correction against biology conservation, per data set
    pareto_denoise     removal against Positive Score, per data set
    capture_mixing     within-donor capture mixing (simulation, holdout)
    decision_forest    averaged difference from the package default, with floors
"""

import json
from pathlib import Path

import matplotlib
import pandas as pd
import plotnine as p9

matplotlib.rcParams["pdf.fonttype"] = 42

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "docs/reviews/2026-12-08-default-benchmark/figures"
WIDTH_MM = 183  # Nature double column
DPI = 300
FAMILY_COLOURS = {  # keyed by label; an unknown arm raises
    "totalvi": "#000000",
    "fore_scale": "#009E73",
    "ambient": "#0072B2",
    "ambient_isotype": "#56B4E9",
    "decontpro": "#CC79A7",
    "raw": "#999999",
    "totalVI (scvi-tools)": "#E69F00",
    "scVI": "#F0E442",
    "scAR": "#D55E00",
    "dsb": "#8C564B",
    "scPDA (original)": "#117733",
    "DecontPro (original)": "#882255",
}
BASE_SHAPES = {
    "package defaults": "o",
    "tuned settings": "^",
    "searched settings": "D",
    "prior work (d063)": "v",
    "baseline": "s",
}
BASELINES = {
    "raw": "raw",
    "totalvi_scvitools": "totalVI (scvi-tools)",
    "scvi": "scVI",
    "scar": "scAR",
    "dsb": "dsb",
    "scpda_original": "scPDA (original)",
    "decontpro_original": "DecontPro (original)",
}
DATASETS = {
    "sim_realistic_s301": "sim realistic 301",
    "sim_realistic_s302": "sim realistic 302",
    "sim_stress_s301": "sim stress 301",
    "sim_stress_s302": "sim stress 302",
    "mule": "Mulè",
    "pdc101": "PDC101",
    "tenx": "10x v3",
    "pbmc5p": "10x 5'",
    "malt": "10x MALT",
    "pbmc3p31": "10x 3' v3.1",
    "holdout": "held out (GSE328561)",
}


def theme(height_mm: float, grid: str = "both") -> p9.theme:
    """7 pt text, axes on every panel, legend on the right."""
    major = p9.element_line(color="#d9d9d9", size=0.3)
    return p9.theme_bw(base_size=7) + p9.theme(
        figure_size=(WIDTH_MM / 25.4, height_mm / 25.4),
        legend_position="right",
        strip_background=p9.element_blank(),
        panel_border=p9.element_blank(),
        axis_line=p9.element_line(size=0.4),
        panel_grid_minor=p9.element_blank(),
        panel_grid_major_x=major,
        panel_grid_major_y=major if grid == "both" else p9.element_blank(),
        text=p9.element_text(size=7),
        axis_text=p9.element_text(size=6),
        strip_text=p9.element_text(size=7),
        legend_text=p9.element_text(size=6),
    )


def label_arms(results: pd.DataFrame) -> pd.DataFrame:
    """Add family, base and data set display names."""
    names = results["arm"].drop_duplicates()
    family = {a: BASELINES.get(a, a.rsplit("_", 1)[0]) for a in names}
    base = {
        a: "baseline"
        if a in BASELINES
        else {
            "pkg": "package defaults",
            "tuned": "tuned settings",
            "searched": "searched settings",
            "d063": "prior work (d063)",
        }[a.rsplit("_", 1)[1]]
        for a in names
    }
    unknown = set(family.values()) - set(FAMILY_COLOURS)
    if unknown:
        raise ValueError(f"no colour for {sorted(unknown)}")
    return results.assign(
        family=pd.Categorical(results["arm"].map(family), list(FAMILY_COLOURS)),
        base=pd.Categorical(results["arm"].map(base), list(BASE_SHAPES)),
        panel=pd.Categorical(results["dataset"].map(DATASETS), list(DATASETS.values())),
    )


def plane(results: pd.DataFrame, x: str, y: str, x_label: str, y_label: str, height_mm: float) -> p9.ggplot:
    """One panel per data set: seeds small, their mean large."""
    wide = (
        results[results["metric"].isin([x, y])]
        .pivot_table(
            index=["panel", "family", "base", "train_seed"],
            columns="metric",
            values="value",
            observed=True,
            dropna=False,
        )
        .dropna(subset=[x, y])
        .reset_index()
    )
    mean = wide.groupby(["panel", "family", "base"], observed=True)[[x, y]].mean().reset_index()
    return (
        p9.ggplot(wide, p9.aes(x, y, color="family", shape="base"))
        + p9.geom_point(size=0.6, alpha=0.5)
        + p9.geom_point(mean, size=2.0, fill="none", stroke=0.7)
        + p9.facet_wrap("panel", ncol=3, scales="free")
        + p9.scale_color_manual(FAMILY_COLOURS)
        + p9.scale_shape_manual(BASE_SHAPES)
        + p9.labs(x=x_label, y=y_label, color="protein model", shape="settings")
        + theme(height_mm)
    )


def forest(verdicts: dict) -> p9.ggplot:
    """Averaged paired difference from the package default; band is the floor."""
    rows = [
        {"arm": arm, "metric": metric, **{k: c.get(k) for k in ("difference", "floor", "status")}}
        for part in verdicts.values()
        for arm, by_metric in part.items()
        for metric, c in by_metric.items()
        if arm != "totalvi_pkg" and c["status"] != "incomplete"
    ]
    frame = pd.DataFrame(rows)
    titles = {
        "scib_batch": "scIB batch",
        "scib_bio": "scIB biology",
        "mixing": "capture mixing",
        "removal": "removal",
        "positive_score": "Positive Score",
    }
    frame = frame.assign(
        panel=pd.Categorical(frame["metric"].map(titles), list(titles.values())),
        status=pd.Categorical(frame["status"], ["better", "same", "worse"]),
    )
    return (
        p9.ggplot(frame, p9.aes("difference", "arm"))
        + p9.geom_errorbarh(p9.aes(xmin="-floor", xmax="floor"), height=0.5, color="#999999", size=0.4)
        + p9.geom_vline(xintercept=0, size=0.3, linetype="dashed")
        + p9.geom_point(p9.aes(color="status"), size=1.6)
        + p9.facet_wrap("panel", ncol=5, scales="free_x")
        + p9.scale_color_manual({"better": "#0072B2", "same": "#000000", "worse": "#D55E00"}, drop=False)
        + p9.labs(x="difference from totalvi_pkg (grey bar: plus or minus the floor)", y="")
        + theme(85, grid="x")
        # Narrow panels: upright tick labels do not run into each other.
        + p9.theme(axis_text_x=p9.element_text(rotation=90, size=5.5))
    )


def save(plot: p9.ggplot, name: str) -> None:
    """Write PNG and PDF."""
    for suffix in ("png", "pdf"):
        plot.save(OUT / f"{name}.{suffix}", dpi=DPI, verbose=False)


def main():
    """Draw the four figures from the saved results."""
    OUT.mkdir(parents=True, exist_ok=True)
    results = label_arms(pd.read_csv(HERE / "results.tsv", sep="\t"))
    results["train_seed"] = results["train_seed"].fillna(0)
    save(
        plane(results, "scib_batch", "scib_bio", "scIB batch correction", "scIB biology conservation", 200),
        "pareto_latent",
    )
    save(
        plane(results, "removal", "positive_score", "removal from negative cells", "Positive Score", 220),
        "pareto_denoise",
    )

    mixing = results[results["metric"] == "mixing"]
    save(
        p9.ggplot(mixing, p9.aes("value", "arm", color="family", shape="base"))
        + p9.geom_point(size=1.2, alpha=0.7)
        + p9.facet_wrap("panel", ncol=5)
        + p9.scale_color_manual(FAMILY_COLOURS)
        + p9.scale_shape_manual(BASE_SHAPES)
        + p9.scale_x_continuous(breaks=[0, 0.5, 1])  # more breaks collide between panels
        + p9.labs(x="other-capture neighbours, observed / expected", y="", color="protein model", shape="settings")
        + theme(80, grid="x"),
        "capture_mixing",
    )

    verdicts = {t: json.loads((HERE / f"verdicts/{t}/verdict.json").read_text())["arms"] for t in ("latent", "denoise")}
    save(forest(verdicts), "decision_forest")


if __name__ == "__main__":
    main()
