"""Do samples of one run mix in z? Mule, current default (totalvi_pkg), descriptive.

Purpose: measure sample mixing inside each run and lineage, in u and z, and
    calibrate it with a split-sample control: each donor's cells are split into
    two random halves that the model treats as two samples.
Run:     sbatch benchmarks/z_mixing.sbatch                    (5 seeds: fit, score)
         <scvi-test env>/bin/python benchmarks/z_mixing.py plot
Inputs:  Mule h5ad of frozen.yaml
         <work>/fits/totalvi_pkg/mule/s<seed>/{model/,latent_u.parquet}
Outputs: <work>/z_mixing/s<seed>/{half.parquet,u.parquet,z.parquet}
             split fit: half labels and latents
         <work>/z_mixing/scores_s<seed>.tsv           one row per score
         docs/reviews/2026-12-08-default-benchmark/z_mixing.tsv
         docs/reviews/2026-12-08-default-benchmark/figures/z_mixing.png

Score: metrics.capture_mixing_within_donor, observed over expected share of
neighbours from another sample, with neighbours searched inside one lineage.
1 is fully mixed, 0 fully separated.

Reading, fixed before any score was computed:
  halves   two halves of one donor. z within 0.05 of 1 on every lineage means the
           sample residual does not make up differences between equal populations.
           Below that, z separation between donors cannot be read as biology.
  donors   different donors of one run. Below 1 in z and above in u means z keeps
           a donor difference that u removes. It does not say whether the
           difference is biology or donor-level staining.
  shuffled donor labels permuted inside run and lineage; must read near 1.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
OUT = WORK / "z_mixing"
REVIEW = HERE.parent / "docs/reviews/2026-12-08-default-benchmark"
DATA = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
SEEDS = [20261107, 20261108, 20261109, 20261110, 20261111]  # frozen.yaml seeds
LINEAGES = ["CD4 T", "CD8 T", "B", "NK", "classical mono"]  # the large groups of RNA_GROUPS


def run_seed(seed: int) -> None:
    """Fit the split-sample model, then score it and the saved ordinary model."""
    import anndata as ad
    import metrics as m
    import scvi
    import yaml

    import hdprovi

    frozen = yaml.safe_load((HERE / "frozen.yaml").read_text())
    adata = ad.read_h5ad(DATA)

    # Split-sample fit ---------------------------------------------------------
    # every donor becomes two samples of random cells; run labels stay
    half = np.random.default_rng(seed).integers(0, 2, adata.n_obs)
    donor = adata.obs["sample"].astype(str).to_numpy()
    split = adata.copy()
    split.obs["sample"] = pd.Categorical([f"{d}_{h}" for d, h in zip(donor, half, strict=True)])
    scvi.settings.seed = seed
    hdprovi.HDProVI.setup_anndata(split, **frozen["setup_anndata"])
    model = hdprovi.HDProVI(split, sample_key="sample", protein_noise_model="totalvi")
    model.train(**frozen["train_kwargs"])
    out = OUT / f"s{seed}"
    out.mkdir(parents=True)
    latents = {}
    for name, give_z in (("u", False), ("z", True)):
        values = model.get_latent_representation(give_z=give_z)
        latents["split", name] = pd.DataFrame(values, index=adata.obs_names).add_prefix(name)
        latents["split", name].to_parquet(out / f"{name}.parquet")
    pd.DataFrame({"half": half}, index=adata.obs_names).to_parquet(out / "half.parquet")

    # Ordinary fit of the same seed --------------------------------------------
    fit = WORK / "fits/totalvi_pkg/mule" / f"s{seed}"
    saved = hdprovi.HDProVI.load(str(fit / "model"), adata=adata.copy())
    latents["real", "u"] = pd.read_parquet(fit / "latent_u.parquet").loc[adata.obs_names]
    latents["real", "z"] = pd.DataFrame(saved.get_latent_representation(give_z=True), index=adata.obs_names)

    # Scores -------------------------------------------------------------------
    obs = adata.obs
    lineage = obs["celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other").to_numpy()
    run = obs["batch"].astype(str).to_numpy()
    stained = donor != "unstained"
    rows = []
    for group in LINEAGES:
        use = stained & (lineage == group)
        shuffled = (
            pd.Series(donor[use])
            .groupby(run[use])
            .transform(lambda s: np.random.default_rng(seed).permutation(s.to_numpy()))
        )
        for latent in ("u", "z"):
            real = latents["real", latent].to_numpy()[use]
            halves = latents["split", latent].to_numpy()[use]
            # arguments: latent, group kept fixed, label that should mix, cell type
            scores = {
                "donors": m.capture_mixing_within_donor(real, run[use], donor[use], lineage[use]),
                "halves": m.capture_mixing_within_donor(halves, donor[use], half[use], lineage[use]),
                "shuffled": m.capture_mixing_within_donor(real, run[use], shuffled.to_numpy(), lineage[use]),
            }
            rows += [
                {"seed": seed, "lineage": group, "latent": latent, "test": test, "mixing": v, "cells": int(use.sum())}
                for test, v in scores.items()
            ]
    pd.DataFrame(rows).to_csv(OUT / f"scores_s{seed}.tsv", sep="\t", index=False)


def plot() -> None:
    """One panel per test; lineages down the y axis; one point per seed."""
    import plotnine as p9

    scores = pd.concat([pd.read_csv(OUT / f"scores_s{s}.tsv", sep="\t") for s in SEEDS])
    scores.to_csv(REVIEW / "z_mixing.tsv", sep="\t", index=False, float_format="%.4f")
    titles = {
        "donors": "different donors, same run",
        "halves": "two random halves of one donor",
        "shuffled": "donor labels shuffled",
    }
    d = scores.assign(
        test=pd.Categorical(scores["test"].map(titles), categories=list(titles.values())),
        lineage=pd.Categorical(scores["lineage"], categories=LINEAGES[::-1]),
    )
    fig = (
        p9.ggplot(d, p9.aes("mixing", "lineage", colour="latent", shape="latent"))
        + p9.geom_vline(xintercept=1, linetype="dashed", size=0.3)
        + p9.geom_point(size=1.8, alpha=0.7)
        + p9.facet_wrap("test", nrow=1)
        + p9.scale_colour_manual({"u": "#0072B2", "z": "#D55E00"})
        + p9.scale_x_continuous(limits=(0, max(1.1, d["mixing"].max() + 0.02)))
        + p9.labs(x="mixing (observed / expected other-sample neighbours; 1 = mixed)", y="")
        + p9.theme_classic(base_size=7)
        + p9.theme(
            panel_grid_major_x=p9.element_line(color="#D9D9D9", size=0.3),
            strip_background=p9.element_blank(),
            legend_position="right",
        )
    )
    fig.save(REVIEW / "figures/z_mixing.png", width=183, height=65, units="mm", dpi=300, verbose=False)


if __name__ == "__main__":
    plot() if sys.argv[1] == "plot" else run_seed(int(sys.argv[1]))
