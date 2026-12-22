"""Sample embedding of one fitted HDProVI model in two dimensions (descriptive).

Purpose: show where the 20 stained donors of Mule sit relative to each other in the classical
    MDS of the GloScope divergence between their cells in z (get_sample_embedding).
    The fit is the ambient_isotype fit of seed 20261107 (benchmark run default-20261208-c).
Run:     PYTHONPATH=<mrtotalvi_pkg>/db18ad6/src <scvi-test env>/bin/python benchmarks/sample_embedding.py
         (the fit was made with that package state, which still reads its saved options)
Inputs:  Mule h5ad of frozen.yaml; <work>/fits/ambient_isotype_pkg/mule/s20261107/model
Outputs: docs/reviews/2026-12-08-default-benchmark/sample_embedding.tsv
         docs/reviews/2026-12-08-default-benchmark/figures/sample_embedding.{png,pdf}
"""

import sys
from pathlib import Path

import anndata as ad
import hdprovi._ambient
import numpy as np
import pandas as pd
import plotnine as p9
import scvi

import hdprovi

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
REVIEW = HERE.parent / "docs/reviews/2026-12-08-default-benchmark"
DATA = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
MODEL = WORK / "fits/ambient_isotype_pkg/mule/s20261107/model"
SEED = 20261107
K_NEIGHBOURS = 50  # GloScope k-NN estimator, the one with exact R parity
UNSTAINED = "unstained"  # control sample without antibody staining, left out of the embedding
MONOCYTE_LABELS = ["Classical monocytes", "Non-classical monocytes"]  # celltypist labels

# Model and embedding ----------------------------------------------------------
# the saved ambient profile was pickled under the package's earlier module name
sys.modules["mrtotalvi"] = hdprovi
sys.modules["mrtotalvi._ambient"] = hdprovi._ambient
scvi.settings.seed = SEED
adata = ad.read_h5ad(DATA)
model = hdprovi.HDProVI.load(str(MODEL), adata=adata, accelerator="cpu")
divergence = model.get_sample_divergence(density_estimator="knn", k=K_NEIGHBOURS, random_state=SEED)
# drop the unstained control: pairwise divergences do not depend on the other samples
stained = [name for name in divergence["sample_x"].values if name != UNSTAINED]
divergence = divergence.sel(sample_x=stained, sample_y=stained)
embedding = model.get_sample_embedding(divergence=divergence)
eigenvalues = embedding.attrs["eigenvalues"]
# share of the whole configuration: divide by the sum of ALL positive eigenvalues, not by the two kept ones
_d, _n = divergence.values, divergence.shape[0]
_c = np.eye(_n) - np.ones((_n, _n)) / _n
_b = -0.5 * _c @ (_d**2) @ _c
_all = np.linalg.eigvalsh((_b + _b.T) / 2)
share = eigenvalues[:2] / _all[_all > 0].sum()

# Donor groups: sequencing batch, and the share of monocytes among a donor's cells
cells = adata.obs.loc[adata.obs["sample"].isin(stained)]
is_monocyte = cells["celltypist"].isin(MONOCYTE_LABELS)
donors = pd.DataFrame(
    {
        "batch": cells.groupby("sample", observed=True)["batch"].first(),
        "n_cells": cells["sample"].value_counts(),
        "monocyte_fraction": is_monocyte.groupby(cells["sample"], observed=True).mean(),
    }
)
embedding = embedding.join(donors, validate="1:1").reset_index()
embedding.to_csv(REVIEW / "sample_embedding.tsv", sep="\t", index=False, float_format="%.4f")

# Figure -----------------------------------------------------------------------
label_layer = p9.geom_text(  # adjustText moves labels apart so close donors stay readable
    p9.aes(label="sample"),
    size=6,
    color="black",
    nudge_y=0.05 * (embedding["MDS2"].max() - embedding["MDS2"].min()),
    adjust_text={
        "expand": (2.2, 3.0),
        "force_text": (0.5, 0.8),
        "force_static": (0.8, 1.2),
        "arrowprops": {"arrowstyle": "-", "color": "#7f7f7f", "lw": 0.3},
    },
)
axis_labels = p9.labs(x=f"MDS1 ({share[0]:.0%})", y=f"MDS2 ({share[1]:.0%})")
panel_theme = p9.theme_classic(base_size=7) + p9.theme(legend_position="bottom")
padding = [p9.scale_x_continuous(expand=(0.12, 0)), p9.scale_y_continuous(expand=(0.12, 0))]
by_batch = (
    p9.ggplot(embedding, p9.aes("MDS1", "MDS2", color="batch"))
    + p9.geom_point(size=2.5, alpha=0.85)
    + label_layer
    + p9.scale_color_manual(values=["#D55E00", "#0072B2"], name="batch")
    + p9.coord_equal()
    + padding
    + axis_labels
    + p9.ggtitle("Sequencing batch")
    + panel_theme
)
by_monocytes = (
    p9.ggplot(embedding, p9.aes("MDS1", "MDS2", color="monocyte_fraction"))
    + p9.geom_point(size=2.5, alpha=0.9)
    + label_layer
    + p9.scale_color_cmap(cmap_name="viridis", name="monocyte fraction", labels=lambda v: [f"{x:.0%}" for x in v])
    + p9.coord_equal()
    + padding
    + axis_labels
    + p9.ggtitle("Monocyte share of cells")
    + panel_theme
)
figure = (by_batch | by_monocytes) + p9.theme(figure_size=(183 / 25.4, 95 / 25.4))
for suffix in ("png", "pdf"):
    figure.save(REVIEW / f"figures/sample_embedding.{suffix}", dpi=300, verbose=False)
