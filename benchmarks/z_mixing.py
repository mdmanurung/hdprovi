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

Reading, fixed before any score was read (narrowed after a two-agent review):
  Every rule uses the median of the 5 seeds, per lineage.
  halves   two halves of one donor, u and z each against 1 (not against each
           other: the score depends on how far apart donors sit). Within 0.05 of 1:
           this 15-neighbour score found no separation of equal populations above
           0.05. It is blind to shifts below about half a within-group SD (null SD
           of one seed 0.011 to 0.019). Lower: the model separates identical
           populations by that much; donor separation of a similar size is not
           interpreted.
  donors   different donors of one run. Below 1: donors are not interchangeable
           within the lineage. Biology, subset mix inside the coarse lineage and
           staining stay possible.
  z_base   z = fc(u) + shift (u has 10 dimensions, z 30). Only the gap between
           "z before the shift" = fc(u) and z is put down to the donor shift.
  shuffled checks the score only; it says nothing about the model.

Yardsticks (added before any score was read): the design intent is that z looks
like totalVI with the run as batch key, and u like totalVI with the donor as
batch key. On the donors test, "looks like" means within 0.05 (the frozen mixing
floor) of the yardstick on every lineage, as the median of the 5 seeds.
    <env>: sbatch benchmarks/z_mixing.sbatch reference
    inputs: <work>/fits/totalvi_scvitools/mule/s<seed>/latent_u.parquet (run key)
    outputs: <work>/z_mixing/s<seed>_donorkey/latent.parquet
             <work>/z_mixing/reference_s<seed>.tsv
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


def run_reference(seed: int) -> None:
    """Score totalVI with the run as batch key (saved) and with the donor (fitted)."""
    import anndata as ad
    import metrics as m
    import scvi
    import torch

    adata = ad.read_h5ad(DATA)
    scvi.settings.seed = seed
    by_donor = adata.copy()
    scvi.model.TOTALVI.setup_anndata(by_donor, protein_expression_obsm_key="protein", batch_key="sample")
    model = scvi.model.TOTALVI(by_donor)
    model.train()
    out = OUT / f"s{seed}_donorkey"
    out.mkdir(parents=True)
    donor_key = pd.DataFrame(model.get_latent_representation(), index=adata.obs_names).add_prefix("u")
    donor_key.to_parquet(out / "latent.parquet")
    run_key = pd.read_parquet(WORK / "fits/totalvi_scvitools/mule" / f"s{seed}" / "latent_u.parquet")

    obs = adata.obs
    donor = obs["sample"].astype(str).to_numpy()
    lineage = obs["celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other").to_numpy()
    run = obs["batch"].astype(str).to_numpy()
    # z before the donor shift: the saved model's linear map of its own u
    fit = WORK / "fits/totalvi_pkg/mule" / f"s{seed}"
    state = torch.load(fit / "model/model.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    u = pd.read_parquet(fit / "latent_u.parquet").loc[adata.obs_names]
    z_base = pd.DataFrame(
        u.to_numpy(np.float32) @ state["qz.fc.weight"].numpy().T + state["qz.fc.bias"].numpy(), index=adata.obs_names
    )
    latents = {
        "totalVI, donor key": donor_key,
        "totalVI, run key": run_key.loc[adata.obs_names],
        "z before the shift": z_base,
    }

    rows = []
    for group in LINEAGES:
        use = (donor != "unstained") & (lineage == group)
        for latent, frame in latents.items():
            v = m.capture_mixing_within_donor(frame.to_numpy()[use], run[use], donor[use], lineage[use])
            rows.append(
                {"seed": seed, "lineage": group, "latent": latent, "test": "donors", "mixing": v, "cells": use.sum()}
            )
    pd.DataFrame(rows).to_csv(OUT / f"reference_s{seed}.tsv", sep="\t", index=False)


def plot() -> None:
    """One panel per test; lineages down the y axis; one point per seed."""
    import plotnine as p9

    names = [f"{kind}_s{s}.tsv" for kind in ("scores", "reference") for s in SEEDS]
    scores = pd.concat([pd.read_csv(OUT / name, sep="\t") for name in names])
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
    keys = ["u", "totalVI, donor key", "z", "totalVI, run key", "z before the shift"]
    colours = dict(zip(keys, ["#0072B2", "#56B4E9", "#D55E00", "#E69F00", "#009E73"], strict=True))
    shapes = dict(zip(keys, ["o", "x", "^", "+", "s"], strict=True))
    d["latent"] = pd.Categorical(d["latent"], categories=keys)
    fig = (
        p9.ggplot(d, p9.aes("mixing", "lineage", colour="latent", shape="latent"))
        + p9.geom_vline(xintercept=1, linetype="dashed", size=0.3)
        + p9.geom_point(size=1.8, alpha=0.7)
        + p9.facet_wrap("test", nrow=1)
        + p9.scale_colour_manual(colours)
        + p9.scale_shape_manual(shapes)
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
    if sys.argv[1] == "plot":
        plot()
    elif sys.argv[1] == "reference":
        run_reference(int(sys.argv[2]))
    else:
        run_seed(int(sys.argv[1]))
