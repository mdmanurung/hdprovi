"""ADT marker dot and violin plots of the benchmark's denoisers on Mule (descriptive, one seed).

Purpose: show which lineages carry each protein marker after each method.
    Conventions inherited from tuso_dsb_20261202/ws/G_latent_umap/G13_marker_dotplots.py:
    20,000 stained cells (seed 20261107), within-cell CLR (muon, axis=1; dsb values as
    they are), markers = top 2 proteins per lineage by Wilcoxon on the raw CLR matrix,
    colour = lineage mean rescaled 0-1 per marker inside one method, size = share of the
    lineage's cells above the cut halfway between the median of the marker's own lineage
    and the median of the others, set on the same method.
    Violins show the same values per cell: the marker's reference lineage against all
    other cells, raw next to each denoiser (dsb left out: other scale).
Run:     <scvi-test env>/bin/python benchmarks/marker_dotplots.py
Inputs:  Mule h5ad of frozen.yaml; <work>/fits/<arm>/mule/<first seed>/native.parquet
Outputs: docs/reviews/2026-12-08-default-benchmark/figures/marker_dotplots.{png,pdf}
         docs/reviews/2026-12-08-default-benchmark/marker_dotplots.tsv
         docs/reviews/2026-12-08-default-benchmark/figures/marker_violins.{png,pdf}
"""

from pathlib import Path

import anndata as ad
import metrics as m
import muon as mu
import numpy as np
import pandas as pd
import plotnine as p9
import scanpy as sc

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
REVIEW = HERE.parent / "docs/reviews/2026-12-08-default-benchmark"
DATA = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
SEED = 20261107  # cell subsample, as the UMAPs
N_CELLS = 20000
N_TOP = 2  # reference markers per lineage
LINEAGES = ["CD4 T", "CD8 T", "other T", "B", "NK", "classical mono", "non-classical mono"]
ARMS = {  # folder -> panel title; raw comes from the data
    "raw": "raw counts",
    "dsb": "dsb",
    "totalvi_pkg": "HDProVI default (totalvi)",
    "fore_scale_pkg": "fore_scale",
    "ambient_isotype_pkg": "ambient_isotype",
    "totalvi_scvitools": "totalVI 1.5.2",
    "scar": "scAR",
    "scpda_original": "scPDA (original)",
    "decontpro_original": "DecontPro (original)",
}


def clr(x: np.ndarray) -> np.ndarray:
    """Within-cell centred log ratio, as muon does it."""
    data = ad.AnnData(np.clip(x, 0, None).astype(np.float64))
    mu.prot.pp.clr(data, axis=1)
    return np.asarray(data.X, dtype=np.float32)


# Cells and matrices -----------------------------------------------------------
adata = ad.read_h5ad(DATA)
raw = adata.obsm["protein"].astype(float)
stained = adata.obs_names[adata.obs["sample"] != "unstained"]
cells = stained[np.sort(np.random.default_rng(SEED).choice(len(stained), N_CELLS, replace=False))]
lineage = adata.obs.loc[cells, "celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other")
use = lineage.isin(LINEAGES).to_numpy()
proteins = [p for p in raw.columns if p not in m.ISOTYPES["mule"]]
names = [p.split("_")[0] for p in proteins]

matrices = {}
for arm in ARMS:
    if arm == "raw":
        values = raw
    else:
        seed = sorted((WORK / "fits" / arm / "mule").glob("s*"))[0]
        values = pd.read_parquet(seed / "native.parquet")
    x = values.loc[cells, proteins].to_numpy(np.float32)
    matrices[arm] = (x if arm == "dsb" else clr(x))[use]
group = pd.Categorical(lineage[use], categories=LINEAGES)

# Reference markers on raw CLR -------------------------------------------------
reference = ad.AnnData(matrices["raw"], obs=pd.DataFrame({"g": group}), var=pd.DataFrame(index=names))
sc.tl.rank_genes_groups(reference, "g", method="wilcoxon")
markers = []
for g in LINEAGES:
    markers += [name for name in reference.uns["rank_genes_groups"]["names"][g][:N_TOP] if name not in markers]

# Dot values -------------------------------------------------------------------
own = {marker: g for g in reversed(LINEAGES) for marker in reference.uns["rank_genes_groups"]["names"][g][:N_TOP]}
rows = []
for arm, title in ARMS.items():
    frame = pd.DataFrame(matrices[arm], columns=names)[markers]
    mean = frame.groupby(group, observed=False).mean()
    scaled = (mean - mean.min()) / (mean.max() - mean.min()).replace(0, np.nan)
    for marker in markers:
        inside = group == own[marker]
        cut = (np.median(frame[marker][inside]) + np.median(frame[marker][~inside])) / 2
        share = (frame[marker] > cut).groupby(group, observed=False).mean()
        rows += [
            {"method": title, "lineage": g, "marker": marker, "colour": scaled.loc[g, marker], "share": share[g]}
            for g in LINEAGES
        ]
table = pd.DataFrame(rows)
table.to_csv(REVIEW / "marker_dotplots.tsv", sep="\t", index=False, float_format="%.4f")

# Figure -----------------------------------------------------------------------
plot = table.assign(
    method=pd.Categorical(table["method"], categories=list(ARMS.values())),
    marker=pd.Categorical(table["marker"], categories=markers),
    lineage=pd.Categorical(table["lineage"], categories=LINEAGES[::-1]),
)
figure = (
    p9.ggplot(plot, p9.aes("marker", "lineage", size="share", colour="colour"))
    + p9.geom_point()
    + p9.facet_wrap("method", ncol=2)
    + p9.scale_size_area(max_size=4, limits=(0, 1), name="share above cut")
    + p9.scale_colour_cmap("viridis", limits=(0, 1), name="scaled mean")
    + p9.labs(x="", y="")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        axis_text_x=p9.element_text(rotation=90, size=5.5),
        strip_background=p9.element_blank(),
        legend_position="right",
        figure_size=(183 / 25.4, 230 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    figure.save(REVIEW / f"figures/marker_dotplots.{suffix}", dpi=300, verbose=False)

# Violins: raw against each denoiser -------------------------------------------
SIDES = ["reference lineage", "all other cells"]
titles = [title for arm, title in ARMS.items() if arm != "dsb"]
cells_long = pd.concat(
    [
        pd.DataFrame(
            {
                "method": title.replace(" (", "\n("),
                "marker": f"{marker}\n({own[marker].replace(' mono', '')})",
                "side": np.where(group == own[marker], *SIDES),
                "value": matrices[arm][:, names.index(marker)],
            }
        )
        for arm, title in ARMS.items()
        if arm != "dsb"
        for marker in markers
    ],
    ignore_index=True,
)
cells_long = cells_long.assign(
    method=pd.Categorical(cells_long["method"], categories=[t.replace(" (", "\n(") for t in titles]),
    marker=pd.Categorical(cells_long["marker"], categories=cells_long["marker"].unique()),
    side=pd.Categorical(cells_long["side"], categories=SIDES),
)
violins = (
    p9.ggplot(cells_long, p9.aes("side", "value", fill="side"))
    + p9.geom_violin(scale="width", size=0.2)
    + p9.stat_summary(fun_y=np.median, geom="point", size=0.6)
    + p9.facet_grid("marker", "method", scales="free_y")
    + p9.scale_fill_manual(values=["#D55E00", "#BBBBBB"], name="cells")
    + p9.labs(x="", y="CLR value")
    + p9.theme_classic(base_size=7)
    + p9.theme(
        axis_text_x=p9.element_blank(),
        axis_ticks_major_x=p9.element_blank(),
        axis_text_y=p9.element_text(size=5),
        strip_background=p9.element_blank(),
        strip_text_x=p9.element_text(size=5.5),
        strip_text_y=p9.element_text(size=5.5, rotation=0),
        panel_grid_major_y=p9.element_line(color="#D9D9D9", size=0.3),
        legend_position="right",
        figure_size=(183 / 25.4, 240 / 25.4),
    )
)
for suffix in ("png", "pdf"):
    violins.save(REVIEW / f"figures/marker_violins.{suffix}", dpi=300, verbose=False)
