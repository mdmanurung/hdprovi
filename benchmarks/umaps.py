"""UMAPs of u and z on Mule for the main candidates (descriptive, one seed).

Purpose: show the latent spaces coloured by cell lineage, run and donor.
    Neighbours and UMAP run on the GPU with rapids-singlecell.
Run:     sbatch benchmarks/umaps.sbatch
         (z step per package clone, then the plot step)
Inputs:  <work>/fits/<arm>/mule/s20261107/{model/,latent_u.parquet}
         Mule h5ad of frozen.yaml
Outputs: <work>/umap/<arm>_z.parquet
         docs/reviews/2026-12-08-default-benchmark/figures/umap_{lineage,run,donor}.png
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
OUT = HERE.parent / "docs/reviews/2026-12-08-default-benchmark/figures"
DATA = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
SEED = 20261107  # model seed shown, cell subsample and UMAP seed
N_CELLS = 20000  # stained cells, as the earlier maps
ARMS = {  # arm -> row label; scvi-tools totalVI has one latent only
    "totalvi_scvitools": "original totalVI\n(scvi-tools)",
    "totalvi_pkg": "current default\n(totalvi)",
    "fore_scale_pkg": "one signal factor\nper protein",
    "ambient_isotype_pkg": "ambient_isotype\n(empty droplets)",
}


def compute_z(arm: str) -> None:
    """Save z of one saved HDProVI model, with the package clone on PYTHONPATH."""
    import hdprovi

    adata = ad.read_h5ad(DATA)
    fit = WORK / "fits" / arm / "mule" / f"s{SEED}"
    model = hdprovi.HDProVI.load(str(fit / "model"), adata=adata.copy())
    z = model.get_latent_representation(give_z=True)
    frame = pd.DataFrame(z, index=adata.obs_names, columns=[f"z{i}" for i in range(z.shape[1])])
    (WORK / "umap").mkdir(exist_ok=True)
    frame.to_parquet(WORK / "umap" / f"{arm}_z.parquet")


def plot() -> None:
    """One figure per colouring: rows are models, columns are u and z."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import metrics as m
    import rapids_singlecell as rsc

    obs = ad.read_h5ad(DATA, backed="r").obs
    stained = obs.index[obs["sample"] != "unstained"]
    cells = stained[np.sort(np.random.default_rng(SEED).choice(len(stained), N_CELLS, replace=False))]
    labels = pd.DataFrame(
        {
            "lineage": obs.loc[cells, "celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other"),
            "run": obs.loc[cells, "batch"].astype(str),
            "donor": obs.loc[cells, "sample"].astype(str),
        }
    )
    coords = {}
    for arm in ARMS:
        paths = {"u": WORK / "fits" / arm / "mule" / f"s{SEED}" / "latent_u.parquet"}
        if arm != "totalvi_scvitools":
            paths["z"] = WORK / "umap" / f"{arm}_z.parquet"
        for latent, path in paths.items():
            a = ad.AnnData(pd.read_parquet(path).loc[cells].to_numpy(np.float32))
            rsc.get.anndata_to_GPU(a)
            rsc.pp.neighbors(a, use_rep="X", random_state=SEED)
            rsc.tl.umap(a, random_state=SEED)
            coords[arm, latent] = a.obsm["X_umap"]

    donors = sorted(labels["donor"].unique())
    palettes = {
        "lineage": {
            "CD4 T": "#0072B2",
            "CD8 T": "#56B4E9",
            "other T": "#009E73",
            "B": "#E69F00",
            "NK": "#CC79A7",
            "classical mono": "#D55E00",
            "non-classical mono": "#8C2D04",
            "other": "#BBBBBB",
        },
        "run": dict(zip(sorted(labels["run"].unique()), ["#0072B2", "#D55E00"], strict=True)),
        "donor": {d: matplotlib.colors.to_hex(plt.get_cmap("tab20")(i)) for i, d in enumerate(donors)},
    }
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    order = np.random.default_rng(SEED).permutation(len(cells))  # no group drawn on top
    OUT.mkdir(parents=True, exist_ok=True)
    for colour, palette in palettes.items():
        fig, axes = plt.subplots(len(ARMS), 2, figsize=(183 / 25.4, 240 / 25.4), layout="constrained")
        shades = labels[colour].map(palette).to_numpy()[order]
        for i, (arm, name) in enumerate(ARMS.items()):
            for j, latent in enumerate(("u", "z")):
                ax = axes[i, j]
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[["top", "right"]].set_visible(False)
                if i == 0:
                    ax.set_title(latent, fontsize=9, fontweight="bold")
                if (arm, latent) in coords:
                    xy = coords[arm, latent][order]
                    ax.scatter(xy[:, 0], xy[:, 1], c=shades, s=0.35, linewidths=0, rasterized=True)
                else:
                    ax.text(0.5, 0.5, "no z: one latent only", ha="center", va="center", transform=ax.transAxes)
                    ax.spines[["left", "bottom"]].set_visible(False)
            axes[i, 0].set_ylabel(name, fontsize=7)
        handles = [plt.Line2D([], [], marker="o", ls="", ms=3.5, color=c, label=k) for k, c in palette.items()]
        fig.legend(handles=handles, loc="outside right center", frameon=False, fontsize=6)
        fig.savefig(OUT / f"umap_{colour}.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    plot() if sys.argv[1] == "plot" else compute_z(sys.argv[1])
