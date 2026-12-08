"""Finalist checks of z_u_prior_scale=-2 with the main benchmark's own scorer.

Purpose: the extra finalist checks of card.yaml (halves, scIB of u, removal and
    Positive Score), plus the guards of the main benchmark, for candidate f002.
Run:     confirm.py export                 (GPU: read-outs of the f002 fits)
         confirm.py halves <seed>          (GPU: split-donor fit with the candidate setting)
         confirm.py score <dataset>        (score.py on a mirror of the work folder)
Inputs:  <work>/tuso_z/candidates/f002/<set>_s<seed>/model/; <work>/fits/totalvi_pkg/; frozen.yaml
Outputs: <work>/tuso_z/confirm/fits/zprior2/<set>/s<seed>/{native,latent_u}.parquet, fit_info.json
         <work>/tuso_z/confirm/halves_s<seed>.tsv
         <work>/tuso_z/confirm/scores/<dataset>.tsv
"""

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# Parameters -------------------------------------------------------------------
BENCH = HERE.parents[2] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
ROOT = WORK / "tuso_z/confirm"
SETTING = {"protein_noise_model": "totalvi", "z_u_prior_scale": -2.0}
SETS = ["mule", "sim_realistic_s301", "sim_realistic_s302", "sim_stress_s301", "sim_stress_s302"]
FROZEN = yaml.safe_load((HERE.parent / "frozen.yaml").read_text())
SEEDS = FROZEN["training_seeds"]


def data_path(key: str) -> Path:
    """The h5ad of one data set of the main benchmark."""
    return BENCH / FROZEN["data"]["mule"]["path"] if key == "mule" else WORK / "data" / key / "adata.h5ad"


def export() -> None:
    """Write the main benchmark's fit folders for every f002 model."""
    import pickle

    import fit
    import scvi

    import hdprovi

    for key in SETS:
        adata = ad.read_h5ad(data_path(key))
        for seed in SEEDS:
            model = hdprovi.HDProVI.load(
                str(WORK / "tuso_z/candidates/f002" / f"{key}_s{seed}" / "model"), adata=adata.copy()
            )
            out = ROOT / "fits/zprior2" / key / f"s{seed}"
            out.mkdir(parents=True)
            scvi.settings.seed = seed
            native = model.get_protein_noise_decomposition(n_samples=fit.N_DRAWS)["native"]
            native.to_parquet(out / "native.parquet")
            u = model.get_latent_representation(give_z=False)
            latent = pd.DataFrame(u, index=adata.obs_names, columns=[f"u{i}" for i in range(u.shape[1])])
            latent.to_parquet(out / "latent_u.parquet")
            slope = None
            if key != "mule":
                truth = pickle.loads((WORK / "data" / key / "truth.pkl").read_bytes())
                slope = fit.z_donor_slope(model, truth)
            info = {"run_id": FROZEN["run_id"], "arm": "zprior2", "dataset": key, "seed": seed}
            info |= {"init_kwargs": SETTING, "z_donor_slope": slope, "n_cells": adata.n_obs}
            (out / "fit_info.json").write_text(json.dumps(info))


def halves(seed: int) -> None:
    """The split-donor control of z_mixing.py with the candidate setting."""
    import metrics as m
    import scvi

    import hdprovi

    adata = ad.read_h5ad(data_path("mule"))
    half = np.random.default_rng(seed).integers(0, 2, adata.n_obs)
    donor = adata.obs["sample"].astype(str).to_numpy()
    split = adata.copy()
    split.obs["sample"] = pd.Categorical([f"{d}_{h}" for d, h in zip(donor, half, strict=True)])
    scvi.settings.seed = seed
    hdprovi.HDProVI.setup_anndata(split, **FROZEN["setup_anndata"])
    model = hdprovi.HDProVI(split, sample_key="sample", **SETTING)
    model.train(**FROZEN["train_kwargs"])
    z = model.get_latent_representation(give_z=True)
    lineage = adata.obs["celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other").to_numpy()
    rows = []
    for group in ["CD4 T", "CD8 T", "B", "NK", "classical mono"]:
        use = (donor != "unstained") & (lineage == group)
        value = m.capture_mixing_within_donor(z[use], donor[use], half[use], lineage[use])
        rows.append({"seed": seed, "lineage": group, "mixing": value})
    ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / f"halves_s{seed}.tsv", sep="\t", index=False)


def score(dataset: str) -> None:
    """Run score.py unchanged on a mirror holding the base and the candidate."""
    import score as main_score

    (ROOT / "fits/totalvi_pkg").mkdir(parents=True, exist_ok=True)
    for link, target in [("data", WORK / "data"), (f"fits/totalvi_pkg/{dataset}", WORK / "fits/totalvi_pkg" / dataset)]:
        if not (ROOT / link).exists():
            (ROOT / link).symlink_to(target)
    frozen = FROZEN | {"prior_work_arms": ["zprior2"]}  # only so the scorer accepts the arm's name
    (ROOT / "frozen.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))
    main_score.WORK, main_score.FROZEN = ROOT, ROOT / "frozen.yaml"
    sys.argv = ["score.py", dataset]
    main_score.main()


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "export":
        export()
    elif step == "halves":
        halves(int(sys.argv[2]))
    else:
        score(sys.argv[2])
