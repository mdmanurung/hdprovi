"""fit.py

Purpose: fit one arm of benchmarks/frozen.yaml (a candidate, totalvi_scvitools or scvi) on one data set with one training seed.
Run:     sbatch benchmarks/fit.sbatch ARM DATASET SEED              (GPU)
         bash benchmarks/fit.sbatch ARM DATASET SEED --smoke        (2 epochs into <work>/smoke/; real sets keep one whole
                                                                     sample per batch)
         fit.sbatch puts the package clone of the arm on PYTHONPATH; this script raises if another hdprovi is imported.
Inputs:  benchmarks/frozen.yaml                 arms, bases, data paths and sha256
         <work>/data/<sim or holdout>/          adata.h5ad, ambient_pooled.pkl, truth.pkl (sim only)   [make_sim_data.py; holdout]
         <bench>/<frozen data path>             h5ad of the real development sets
         <bench>/.../ambient/*_pooled.pkl       pooled ambient profiles of the real development sets
Outputs: <work>/fits/<ARM>/<DATASET>/s<SEED>/
           native.parquet     cells x proteins, count scale (not for scvi)
           latent_u.parquet   cells x latent dimensions
           history.tsv        per-epoch training history
           model/             saved model
           fit_info.json      settings and fit summaries; written last, so its presence marks a finished fit
"""

import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scvi
import torch
import yaml
from metrics import ISOTYPES
from scvi import REGISTRY_KEYS

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
PKG = HERE.parents[1] / "mrtotalvi_pkg"
FROZEN = yaml.safe_load((HERE / "frozen.yaml").read_text())
_P25 = BENCH / "public_citeseq_20261125/data/ambient"
AMBIENT = {  # pooled profiles of the real development sets; their sha256 is in frozen.yaml
    "mule": _P25 / "dsb_pooled.pkl",
    "pdc101": BENCH / "pdc101_confirm_20261130/data/ambient/pdc101_pooled.pkl",
    **{k: _P25 / f"{k}_pooled.pkl" for k in ("malt", "pbmc3p31", "pbmc5p", "tenx")},
}
BASELINES = ("totalvi_scvitools", "scvi")
N_DRAWS = FROZEN["readout"]["n_samples"]
SMOKE_EPOCHS = 2


def sha256(path):
    """sha256 of a file."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def config_sha(init_kwargs, train_kwargs):
    """sha256 of the sorted JSON of the model and train() arguments."""
    text = json.dumps({"init": init_kwargs, "train": train_kwargs}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def base_settings(arm):
    """Model and train() arguments that the arm's base adds to its noise model.

    pkg and tuned come from frozen.yaml, searched from benchmarks/searched.json, and
    the tuning settings t00.. of the search stage from <work>/tuso/configs.json.
    """
    noise_arm, base = arm.rsplit("_", 1)
    if base in ("pkg", "tuned"):
        return {"init": FROZEN["bases"][base], "train": {}}
    if base == "searched":
        return json.loads((HERE / "searched.json").read_text())[noise_arm]
    if arm in FROZEN["prior_work_arms"]:
        return FROZEN["prior_work_arms"][arm]
    return json.loads((WORK / "tuso/configs.json").read_text())[arm]


def candidate_kwargs(arm, key, ambient_sha):
    """Return (clone name, model arguments in JSON form) of a candidate on a data set."""
    noise_arm, base = arm.rsplit("_", 1)
    spec = FROZEN["noise_arms"][noise_arm]
    init = dict(spec["kwargs"]) | base_settings(arm)["init"]
    if "ambient_profile" in spec:
        init["ambient_profile"] = {"pooled_sha256": ambient_sha}
    if spec.get("isotype_names"):
        init["isotype_names"] = ISOTYPES["sim" if key.startswith("sim_") else key]
    clone = FROZEN["package_sha"] + (f"_{spec['package']}" if "package" in spec else "")
    return clone, init


def z_donor_slope(model, truth):
    """Slope of fitted on planted log2 share of the RNA donor program, within condition, averaged (ideal 1; ADR-0012).

    Every cell of the program cell type is used (no held-out cells, no subsample).
    """
    obs = model.adata.obs
    cells = np.flatnonzero((obs["cell_type"] == truth["donor_program_cell_type"]).to_numpy())
    donors = list(truth["donor_levels"].index)
    # z of every cell under every donor: (cell, donor, latent)
    reps = model.get_local_sample_representation(indices=cells, use_mean=True)
    reps = reps.sel(sample=donors).to_numpy()
    # each cell keeps its own capture, in the codes the model was trained on
    batch = model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)[cells]
    batch = torch.as_tensor(np.asarray(batch), dtype=torch.long, device=model.device)
    genes = [model.adata.var_names.get_loc(g) for g in truth["donor_program_genes"]]
    decoder = model.module.eval().decoder
    fitted = []
    with torch.no_grad():
        for d in range(len(donors)):
            z = torch.as_tensor(reps[:, d, :], dtype=torch.float32, device=model.device)
            # the RNA lines of the decoder: share of each gene in the library
            px = decoder.px_decoder(z, batch)
            logits = decoder.px_scale_decoder(torch.cat([px, z], dim=-1), batch)
            scale = decoder.px_scale_activation(logits)
            fitted.append(float(scale[:, genes].sum(dim=-1).mean()))
    share = truth["donor_program_share"].loc[obs.index[cells]]
    planted = share.groupby(obs["donor"].iloc[cells], observed=True).mean()
    effect = truth["donor_levels"][["condition"]].assign(
        planted=np.log2(planted.reindex(donors).to_numpy()), fitted=np.log2(fitted)
    )
    slopes = [np.polyfit(g["planted"], g["fitted"], 1)[0] for _, g in effect.groupby("condition")]
    return float(np.mean(slopes))


def main():
    """Load, fit, write."""
    arm, key, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    smoke = "--smoke" in sys.argv[4:]
    is_sim = key.startswith("sim_")
    # Tuning fits live apart, so score.py never sees them.
    root = "smoke" if smoke else "tune" if key.startswith("sim_tune_") else "fits"
    out = WORK / root / arm / key / f"s{seed}"
    if out.exists():
        raise FileExistsError(f"{out} exists; a fit folder is never overwritten")

    # Data ---------------------------------------------------------------------
    if is_sim or key == "holdout":
        data_path = WORK / "data" / key / "adata.h5ad"
        ambient_path = WORK / "data" / key / "ambient_pooled.pkl"
    else:
        data_path = BENCH / FROZEN["data"][key]["path"]
        ambient_path = AMBIENT[key]
    data_sha, ambient_sha = sha256(data_path), sha256(ambient_path)
    if key in AMBIENT:
        frozen = (FROZEN["data"][key]["sha256"], FROZEN["data"][key]["ambient_sha256"])
        if (data_sha, ambient_sha) != frozen:
            raise ValueError(f"{key}: data or ambient file differs from frozen.yaml")
    adata = ad.read_h5ad(data_path)
    train = dict(FROZEN["train_kwargs"])
    if arm not in BASELINES:
        train |= base_settings(arm)["train"]
    if smoke:
        train["max_epochs"] = SMOKE_EPOCHS
        if not is_sim:  # whole samples: the first one of each batch
            keep = adata.obs.drop_duplicates("batch")["sample"]
            adata = adata[adata.obs["sample"].isin(keep)].copy()
            print(f"smoke: kept {adata.n_obs} cells of samples {sorted(set(keep))}")

    # Model --------------------------------------------------------------------
    scvi.settings.seed = seed
    start = time.time()
    patch_sha = None
    if arm in BASELINES:
        init = {}
        package_sha = f"scvi-tools {scvi.__version__}"
        package_file = scvi.__file__
        if arm == "scvi":
            scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
            model = scvi.model.SCVI(adata)
        else:
            scvi.model.TOTALVI.setup_anndata(adata, protein_expression_obsm_key="protein", batch_key="batch")
            model = scvi.model.TOTALVI(adata)
    else:
        import hdprovi._ambient

        import hdprovi

        clone, init = candidate_kwargs(arm, key, ambient_sha)
        package_sha, package_file = FROZEN["package_sha"], hdprovi.__file__
        if Path(package_file).resolve().parents[1] != PKG / clone / "src":
            raise ValueError(f"{arm} needs clone {clone}; got {package_file}")
        patch = subprocess.check_output(["git", "-C", PKG / clone, "diff", "HEAD", "--", "src"])
        patch_sha = hashlib.sha256(patch).hexdigest() if patch else None
        model_kwargs = dict(init)
        if "ambient_profile" in init:
            # the pickles of the real sets were written under the package's old name
            sys.modules["mrtotalvi"] = hdprovi
            sys.modules["mrtotalvi._ambient"] = hdprovi._ambient
            model_kwargs["ambient_profile"] = pickle.loads(ambient_path.read_bytes())
        hdprovi.HDProVI.setup_anndata(adata, **FROZEN["setup_anndata"])
        model = hdprovi.HDProVI(adata, sample_key="sample", **model_kwargs)

    # Fit ----------------------------------------------------------------------
    out.mkdir(parents=True)
    model.train(**train)
    minutes = (time.time() - start) / 60

    # Readouts -----------------------------------------------------------------
    history = pd.concat(model.history, axis=1)
    history.columns = list(model.history)
    history.to_csv(out / "history.tsv", sep="\t")
    model.save(out / "model")

    scvi.settings.seed = seed
    if arm == "totalvi_scvitools":
        # one gene keeps the unused RNA output small
        _, native = model.get_normalized_expression(
            n_samples=N_DRAWS,
            include_protein_background=False,
            return_mean=True,
            gene_list=[adata.var_names[0]],
        )
        native.to_parquet(out / "native.parquet")
    elif arm != "scvi":
        native = model.get_protein_noise_decomposition(n_samples=N_DRAWS)["native"]
        native.to_parquet(out / "native.parquet")

    if arm in BASELINES:
        u = model.get_latent_representation()
    else:
        u = model.get_latent_representation(give_z=False)
    columns = [f"u{i}" for i in range(u.shape[1])]
    latent = pd.DataFrame(u, index=adata.obs_names, columns=columns)
    latent.to_parquet(out / "latent_u.parquet")

    slope, residual_share = None, None
    if arm not in BASELINES:
        # ADR-0013 metric, logged by the module: mean ||eps||^2 / mean ||z||^2, last epoch
        residual_share = float(history["residual_share_validation"].dropna().iloc[-1])
        if is_sim:
            truth = pickle.loads((WORK / "data" / key / "truth.pkl").read_bytes())
            slope = z_donor_slope(model, truth)

    info = {
        "run_id": FROZEN["run_id"],
        "arm": arm,
        "dataset": key,
        "seed": seed,
        "package_sha": package_sha,
        "config_sha": config_sha(init, train),
        "patch_sha256": patch_sha,
        "init_kwargs": init,
        "train_kwargs": train,
        "epochs": len(history["elbo_train"].dropna()),
        "final_kl_weight": float(history["kl_weight"].dropna().iloc[-1]),
        "minutes": minutes,
        "n_cells": adata.n_obs,
        "z_donor_slope": slope,
        "residual_share": residual_share,
        "package_file": package_file,
        "data_sha256": data_sha,
        "ambient_sha256": ambient_sha if "ambient_profile" in init else None,
        "torch": torch.__version__,
        "scvi_tools": scvi.__version__,
        "device": str(model.device),
        "smoke": smoke,
    }
    (out / "fit_info.json").write_text(json.dumps(info, indent=1))
    print(f"done {out}")


if __name__ == "__main__":
    main()
