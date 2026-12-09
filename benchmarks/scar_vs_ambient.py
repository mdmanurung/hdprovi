"""ambient_isotype against scAR on the real data sets (descriptive, native counts).

Purpose: show per data set how the two ambient-aware denoisers score on the benchmark's
    denoising and guard metrics. scAR ran with its own defaults and per-batch profiles;
    ambient_isotype with the package settings and the pooled profile (decision B5).
    The simulation is left out: its four data sets share one label here.
Run:     <scvi-test env>/bin/python benchmarks/scar_vs_ambient.py
Inputs:  benchmarks/results.tsv; <work>/scores/holdout.tsv (rescored held-out table)
Outputs: docs/reviews/2026-12-08-default-benchmark/scar_vs_ambient.tsv
         docs/reviews/2026-12-08-default-benchmark/figures/scar_vs_ambient.{png,pdf}
"""

from pathlib import Path

import pandas as pd
import plotnine as p9

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "mrtotalvi_bench/bench_default_20261208"
REVIEW = HERE.parent / "docs/reviews/2026-12-08-default-benchmark"
ARMS = {"ambient_isotype_pkg": "ambient_isotype", "scar": "scAR"}
METRICS = {
    "removal": "removal",
    "positive_score": "Positive Score",
    "lineage_auroc": "lineage AUROC",
    "n_dead": "proteins zeroed",
    "n_flat": "proteins flat",
}
SETS = {
    "mule": "Mule",
    "pdc101": "PDC101",
    "tenx": "10x 3'",
    "pbmc5p": "10x 5'",
    "malt": "10x MALT",
    "pbmc3p31": "10x 3' v3.1",
    "holdout": "held-out",
}

# Scores -----------------------------------------------------------------------
scores = pd.concat(
    [
        pd.read_csv(HERE / "results.tsv", sep="\t").query("dataset != 'holdout'"),
        pd.read_csv(WORK / "scores/holdout.tsv", sep="\t"),
    ]
)
scores = scores[
    scores["arm"].isin(list(ARMS)) & scores["metric"].isin(list(METRICS)) & scores["dataset"].isin(list(SETS))
]
scores = scores.drop_duplicates(["arm", "dataset", "train_seed", "metric"], keep="last")
table = scores.groupby(["metric", "dataset", "arm"], as_index=False).agg(
    mean=("value", "mean"), seeds=("value", "size")
)
table.to_csv(REVIEW / "scar_vs_ambient.tsv", sep="\t", index=False, float_format="%.4f")

# Figure -----------------------------------------------------------------------
dataset_levels = list(SETS.values())[::-1]
for frame in (scores, table):
    frame["arm"] = pd.Categorical(frame["arm"].map(ARMS), categories=list(ARMS.values()))
    frame["dataset"] = pd.Categorical(frame["dataset"].map(SETS), categories=dataset_levels)
    frame["metric"] = pd.Categorical(frame["metric"].map(METRICS), categories=list(METRICS.values()))
dodge = p9.position_dodge(width=0.6)
figure = (
    p9.ggplot(scores, p9.aes("dataset", "value", color="arm"))
    + p9.geom_point(position=dodge, size=0.7, alpha=0.4)
    + p9.geom_point(p9.aes(y="mean"), data=table, position=dodge, size=2, shape="D")
    + p9.coord_flip()
    + p9.facet_wrap("metric", ncol=3, scales="free_x")
    + p9.scale_color_manual(values=["#D55E00", "#0072B2"], name="")
    + p9.labs(x="", y="score (diamond = mean of 5 seeds)")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        strip_background=p9.element_blank(),
        panel_grid_major_x=p9.element_line(color="#D9D9D9", size=0.3),
        legend_position="right",
        figure_size=(183 / 25.4, 110 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    figure.save(REVIEW / f"figures/scar_vs_ambient.{suffix}", dpi=300, verbose=False)
