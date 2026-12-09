"""Marker-pair scatters, and fore_scale against ambient_isotype (descriptive, post hoc).

Purpose: show whether denoisers remove impossible double positives and keep real ones;
    show per data set how fore_scale and ambient_isotype differ from the default.
    Scatters: Mule, the 20,000 stained cells of marker_dotplots.py, first seed per method,
    log1p of counts (raw or denoised). 4,000 cells are drawn; the percentage in a panel
    (cells with at least 1 count of both proteins) uses all 20,000.
Run:     <scvi-test env>/bin/python benchmarks/coexpression.py
Inputs:  Mule h5ad of frozen.yaml; <work>/fits/<arm>/mule/<seed>/native.parquet;
         benchmarks/results.tsv (all run ids, as decide.py reads it)
Outputs: docs/reviews/2026-12-08-default-benchmark/figures/coexpression.{png,pdf}
         docs/reviews/2026-12-08-default-benchmark/figures/fore_vs_ambient.{png,pdf}
         docs/reviews/2026-12-08-default-benchmark/fore_vs_ambient.tsv
         docs/reviews/2026-12-08-default-benchmark/figures/droplets_readout.{png,pdf}
         docs/reviews/2026-12-08-default-benchmark/droplets_readout.tsv
"""

from pathlib import Path

import anndata as ad
import metrics as m
import numpy as np
import pandas as pd
import plotnine as p9

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
REVIEW = HERE.parent / "docs/reviews/2026-12-08-default-benchmark"
DATA = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
SEED = 20261107  # cell subsample, as the dot plots
N_CELLS, N_DRAWN = 20000, 4000
PAIRS = [  # (x, y); the last pair is real co-expression and should survive
    ("CD3", "CD19"),
    ("CD3", "CD14"),
    ("CD4", "CD8"),
    ("CD19", "CD14"),
    ("CD19", "CD20"),
]
ARMS = {  # "<arm>:gate" is raw counts x foreground probability (readouts.py)
    "raw": "raw counts",
    "totalvi_pkg": "default",
    "ambient_isotype_pkg": "ambient_\nisotype",
    "fore_scale_pkg": "fore_scale",
    "totalvi_pkg:gate": "default\ngated",
    "ambient_isotype_pkg:gate": "ambient_\nisotype\ngated",
    "scpda_original": "scPDA\n(original)",
    "decontpro_original": "DecontPro\n(original)",
    "scar": "scAR",
    "totalvi_scvitools": "totalVI\n1.5.2",
}
LINEAGES = {
    "CD4 T": "#0072B2",
    "CD8 T": "#56B4E9",
    "other T": "#009E73",
    "B": "#D55E00",
    "NK": "#CC79A7",
    "classical mono": "#E69F00",
    "non-classical mono": "#000000",
}

# Cells ------------------------------------------------------------------------
adata = ad.read_h5ad(DATA)
raw = adata.obsm["protein"].astype(float)
stained = adata.obs_names[adata.obs["sample"] != "unstained"]
rng = np.random.default_rng(SEED)
cells = stained[np.sort(rng.choice(len(stained), N_CELLS, replace=False))]
lineage = adata.obs.loc[cells, "celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other")
cells = cells[lineage.isin(list(LINEAGES)).to_numpy()]
lineage = lineage.loc[cells]
drawn = np.sort(rng.choice(len(cells), N_DRAWN, replace=False))


def matrix(arm: str) -> pd.DataFrame:
    """Counts of one method on the chosen cells, first seed, short protein names."""
    if arm == "raw":
        values = raw
    else:
        name, _, gate = arm.partition(":")
        folder = WORK / ("readouts" if gate else "fits") / name / "mule"
        values = pd.read_parquet(sorted(folder.glob("s*"))[0] / ("prior_gate.parquet" if gate else "native.parquet"))
    return values.loc[cells].rename(columns=lambda c: c.split("_")[0])


# Marker pairs -----------------------------------------------------------------
points, labels = [], []
for arm, title in ARMS.items():
    values = matrix(arm)
    for a, b in PAIRS:
        pair = f"{a} (x)\n{b} (y)"
        x, y = values[a].to_numpy(float), values[b].to_numpy(float)
        points.append(
            pd.DataFrame(
                {
                    "method": title,
                    "pair": pair,
                    "x": np.log1p(x[drawn]),
                    "y": np.log1p(y[drawn]),
                    "lineage": lineage.to_numpy()[drawn],
                }
            )
        )
        labels.append({"method": title, "pair": pair, "text": f"{100 * np.mean((x >= 1) & (y >= 1)):.1f}%"})
points, labels = pd.concat(points, ignore_index=True), pd.DataFrame(labels)
order = {"method": list(ARMS.values()), "pair": [f"{a} (x)\n{b} (y)" for a, b in PAIRS]}
for frame in (points, labels):
    for column, levels in order.items():
        frame[column] = pd.Categorical(frame[column], categories=levels)
points["lineage"] = pd.Categorical(points["lineage"], categories=list(LINEAGES))
scatter = (
    p9.ggplot(points, p9.aes("x", "y"))
    + p9.geom_point(p9.aes(color="lineage"), size=0.15, stroke=0, alpha=0.6, raster=True)
    + p9.geom_text(p9.aes(label="text"), data=labels, x=np.inf, y=np.inf, ha="right", va="top", size=5)
    + p9.facet_grid("pair", "method", scales="free")
    + p9.scale_color_manual(values=LINEAGES, name="lineage")
    + p9.guides(color=p9.guide_legend(override_aes={"size": 2, "alpha": 1}))
    + p9.labs(x="log1p counts of the first protein", y="log1p counts of the second protein")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        axis_text=p9.element_text(size=5),
        strip_background=p9.element_blank(),
        strip_text=p9.element_text(size=5.5),
        legend_position="right",
        figure_size=(270 / 25.4, 150 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    scatter.save(REVIEW / f"figures/coexpression.{suffix}", dpi=300, verbose=False)

# fore_scale against ambient_isotype -------------------------------------------
METRICS = {
    "removal": "removal",
    "positive_score": "Positive Score",
    "scib_bio": "scIB biology",
    "scib_batch": "scIB batch",
    "n_dead": "proteins zeroed",
    "n_flat": "proteins flat",
}
SETS = {
    "sim": "simulation",
    "mule": "Mule",
    "pdc101": "PDC101",
    "tenx": "10x 3'",
    "pbmc5p": "10x 5'",
    "malt": "10x MALT",
    "pbmc3p31": "10x 3' v3.1",
}
CANDIDATES = {"ambient_isotype_pkg": "ambient_isotype", "fore_scale_pkg": "fore_scale"}
scores = pd.read_csv(REVIEW.parents[2] / "benchmarks/results.tsv", sep="\t")
scores = scores[scores["metric"].isin(list(METRICS))]
scores = scores[scores["arm"].isin(["totalvi_pkg", *CANDIDATES])]
scores = scores.assign(dataset=scores["dataset"].str.replace(r"^sim_.*", "sim", regex=True))
scores = scores[scores["dataset"].isin(list(SETS))]
scores = scores.drop_duplicates(["arm", "dataset", "train_seed", "metric"], keep="last")
# one value per arm, data set, seed and metric (the four simulations are averaged)
per_seed = scores.groupby(["arm", "dataset", "train_seed", "metric"], as_index=False)["value"].mean()
reference = per_seed[per_seed["arm"] == "totalvi_pkg"].drop(columns="arm")
paired = per_seed[per_seed["arm"] != "totalvi_pkg"].merge(
    reference, on=["dataset", "train_seed", "metric"], suffixes=("", "_default"), validate="m:1"
)
paired["difference"] = paired["value"] - paired["value_default"]
table = paired.groupby(["arm", "dataset", "metric"], as_index=False).agg(
    value=("value", "mean"),
    default=("value_default", "mean"),
    difference=("difference", "mean"),
    seeds=("value", "size"),
)
table.to_csv(REVIEW / "fore_vs_ambient.tsv", sep="\t", index=False, float_format="%.4f")

plot = paired.assign(
    arm=paired["arm"].map(CANDIDATES),
    dataset=pd.Categorical(paired["dataset"].map(SETS), categories=list(SETS.values())[::-1]),
    metric=pd.Categorical(paired["metric"].map(METRICS), categories=list(METRICS.values())),
)
dodge = p9.position_dodge(width=0.6)
means = plot.groupby(["arm", "dataset", "metric"], as_index=False, observed=True)["difference"].mean()
forest = (
    p9.ggplot(plot, p9.aes("dataset", "difference", color="arm"))
    + p9.geom_hline(yintercept=0, color="#666666", size=0.3)
    + p9.geom_point(position=dodge, size=0.7, alpha=0.4)
    + p9.geom_point(data=means, position=dodge, size=2, shape="D")
    + p9.coord_flip()
    + p9.facet_wrap("metric", ncol=3, scales="free_x")
    + p9.scale_color_manual(values=["#0072B2", "#D55E00"], name="")
    + p9.labs(y="difference from the current default (same data set and seed)", x="")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        strip_background=p9.element_blank(),
        panel_grid_major_x=p9.element_line(color="#D9D9D9", size=0.3),
        legend_position="right",
        figure_size=(183 / 25.4, 110 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    forest.save(REVIEW / f"figures/fore_vs_ambient.{suffix}", dpi=300, verbose=False)

# Spread of signal inside the reference lineage, Mule ---------------------------
POSITIVE = {"CD4": "CD4 T", "CD8": "CD8 T", "CD19": "B", "CD20": "B", "CD161": "other T", "CD28": "CD4 T"}
POSITIVE |= {"CD56": "NK", "CD64": "classical mono", "CD11b": "classical mono", "CD14": "classical mono"}
print(table.pivot_table(index=["metric", "dataset"], columns="arm", values="difference").round(3).to_string())
print(table[table["metric"].str.startswith("n_")].to_string())
for arm in ARMS:
    if arm == "raw":
        continue
    values, base = matrix(arm), matrix("raw")
    rho = [values.loc[lineage == g, p].rank().corr(base.loc[lineage == g, p].rank()) for p, g in POSITIVE.items()]
    print("rank correlation with raw inside the reference lineage", arm, np.nanmedian(rho).round(2))

# Droplets and readout: removal against Positive Score -------------------------
POINTS = {  # arm: (label, uses empty droplets, output)
    "totalvi_pkg": ("default", "no droplets", "native"),
    "fore_scale_pkg": ("fore_scale", "no droplets", "native"),
    "ambient_isotype_pkg": ("ambient_isotype", "needs droplets", "native"),
    "scpda_original": ("scPDA", "no droplets", "native"),
    "decontpro_original": ("DecontPro", "no droplets", "native"),
    "scar": ("scAR", "needs droplets", "native"),
}
every = pd.read_csv(REVIEW.parents[2] / "benchmarks/results.tsv", sep="\t")
every = every[every["dataset"].isin(["mule", "pdc101"]) & every["metric"].isin(["removal", "positive_score"])]
every = every.drop_duplicates(["arm", "dataset", "train_seed", "metric"], keep="last")
native = every.groupby(["arm", "dataset", "metric"])["value"].mean().unstack().reset_index()
gate = pd.read_csv(REVIEW.parents[2] / "benchmarks/readout_scores.tsv", sep="\t")
gate = gate.groupby(["arm", "dataset"], as_index=False)[["removal", "positive_score"]].mean()
gate = gate[gate["arm"].isin(["totalvi_pkg", "fore_scale_pkg", "ambient_isotype_pkg"])]
both = pd.concat([native[native["arm"].isin(list(POINTS))].assign(output="native"), gate.assign(output="gated")])
both["method"] = both["arm"].map(lambda a: POINTS[a][0])
both["droplets"] = both["arm"].map(lambda a: POINTS[a][1])
both["dataset"] = both["dataset"].map(SETS)
both.to_csv(REVIEW / "droplets_readout.tsv", sep="\t", index=False, float_format="%.4f")
print(both.sort_values(["dataset", "method"]).to_string(index=False))
readout = (
    p9.ggplot(both, p9.aes("removal", "positive_score", color="method", shape="output", fill="method"))
    + p9.geom_point(p9.aes(alpha="droplets"), size=2.6)
    + p9.facet_wrap("dataset")
    + p9.scale_shape_manual(values={"native": "o", "gated": "^"}, name="output")
    + p9.scale_alpha_manual(values={"needs droplets": 1.0, "no droplets": 0.45}, name="input")
    + p9.scale_color_brewer(type="qual", palette="Dark2", name="method")
    + p9.scale_fill_brewer(type="qual", palette="Dark2", name="method")
    + p9.labs(x="background removed (1 = all)", y="Positive Score (1 = all positives kept)")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        strip_background=p9.element_blank(),
        panel_grid_major=p9.element_line(color="#D9D9D9", size=0.3),
        legend_position="right",
        figure_size=(183 / 25.4, 80 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    readout.save(REVIEW / f"figures/droplets_readout.{suffix}", dpi=300, verbose=False)
