"""Held-out set: ambient_isotype against the default, same seeds (owner-requested, decision H1).

Purpose: show the paired differences of the 5 held-out fits of ambient_isotype (package settings)
    and the default, after the 9 Dec 2026 rescoring of the held-out table.
Run:     <scvi-test env>/bin/python benchmarks/holdout_ambient.py
Inputs:  <work>/scores/holdout.tsv
Outputs: docs/reviews/2026-12-08-default-benchmark/holdout_ambient.tsv
         docs/reviews/2026-12-08-default-benchmark/figures/holdout_ambient.{png,pdf}
"""

from pathlib import Path

import pandas as pd
import plotnine as p9

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "mrtotalvi_bench/bench_default_20261208"
REVIEW = HERE.parent / "docs/reviews/2026-12-08-default-benchmark"
METRICS = {
    "removal": "removal",
    "positive_score": "Positive Score",
    "scib_bio": "scIB biology",
    "scib_batch": "scIB batch",
    "mixing": "capture mixing",
    "lineage_auroc": "lineage AUROC",
    "n_dead": "proteins zeroed",
    "n_flat": "proteins flat",
}

# Paired differences -----------------------------------------------------------
scores = pd.read_csv(WORK / "scores/holdout.tsv", sep="\t")
wide = (
    scores[scores["metric"].isin(list(METRICS)) & scores["arm"].isin(["totalvi_pkg", "ambient_isotype_pkg"])]
    .pivot_table(index=["metric", "train_seed"], columns="arm", values="value")
    .reset_index()
)
wide["difference"] = wide["ambient_isotype_pkg"] - wide["totalvi_pkg"]
summary = wide.groupby("metric", as_index=False).agg(
    default=("totalvi_pkg", "mean"),
    ambient_isotype=("ambient_isotype_pkg", "mean"),
    difference=("difference", "mean"),
    sd=("difference", "std"),
)
summary.to_csv(REVIEW / "holdout_ambient.tsv", sep="\t", index=False, float_format="%.4f")

# Figure -----------------------------------------------------------------------
labels = list(METRICS.values())
wide["metric"] = pd.Categorical(wide["metric"].map(METRICS), categories=labels)
summary["metric"] = pd.Categorical(summary["metric"].map(METRICS), categories=labels)
figure = (
    p9.ggplot(wide, p9.aes("1", "difference"))
    + p9.geom_hline(yintercept=0, color="#666666", size=0.3)
    + p9.geom_jitter(width=0.15, height=0, size=0.9, alpha=0.6, color="#0072B2", random_state=1)
    + p9.geom_point(data=summary, size=2.5, shape="D", color="#D55E00")
    + p9.coord_flip()
    + p9.facet_wrap("metric", ncol=2, scales="free_x")
    + p9.labs(x="", y="ambient_isotype minus default, same seed (diamond = mean of 5)")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        axis_text_y=p9.element_blank(),
        axis_ticks_major_y=p9.element_blank(),
        strip_background=p9.element_blank(),
        panel_grid_major_x=p9.element_line(color="#D9D9D9", size=0.3),
        figure_size=(120 / 25.4, 100 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    figure.save(REVIEW / f"figures/holdout_ambient.{suffix}", dpi=300, verbose=False)
