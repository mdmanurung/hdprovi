"""run_baselines.py

Purpose: make the missing scAR and dsb matrices of benchmarks/frozen.yaml (baselines) with the arm-library runners of
         bench_p3_20261201 (one fit or one dsb call per batch, package defaults), and put them in the fits layout.
Run:     PYTHONPATH=<mrtotalvi_pkg/db18ad6>/src <.venv>/bin/python benchmarks/run_baselines.py inputs DATASET   (CPU)
         <.venv>/bin/python benchmarks/run_baselines.py dsb DATASET                                            (CPU)
         <.venv>/bin/python benchmarks/run_baselines.py scar DATASET SEED [--smoke]                            (GPU)
         sbatch run_baselines_cpu.sbatch DATASET (inputs, then dsb); sbatch run_baselines_gpu.sbatch DATASET SEED (scAR)
         DATASET: a sim_* key or holdout; scar also takes mule and pdc101 (their old configs). --smoke: CPU, 2 epochs.
Inputs:  <work>/data/<sim>/adata.h5ad, empties.pkl                  [make_sim_data.py]
         <work>/data/holdout/adata.h5ad, ambient_per_batch.pkl      [prepare_holdout.py cells, ambient]
         <work>/holdout_gse328561/                                  raw matrices, read with prepare_holdout.py
         <bench>/bench_p3_20261201/armlib/run_scar_v4.py, run_dsb_v2.R
         <bench>/bench_p3_20261201/P3.2-{mule-unstained,pdc101}/configs_v3/*.json   scAR configs of seeds 20261107-09
Outputs: <work>/baseline_inputs/<dataset>/
           config.json        arm-library config
           profiles.tsv       batch, protein, profile: ambient composition per batch (scAR)
           proteins.txt, <batch>_{cells,empty}.mtx, <batch>_cells.txt      dsb inputs
           droplets.tsv       cells and empty droplets per batch
         <work>/baseline_runs/                    the runners' own output folders
         <work>/fits/{scar,dsb}/<dataset>/s<seed>/native.parquet, fit_info.json    (dsb: s0, it has no seed)
"""

import json
import os
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from fit import BENCH, FROZEN, WORK, config_sha, sha256
from metrics import ISOTYPES

# Parameters -------------------------------------------------------------------
ARMLIB = BENCH / "bench_p3_20261201/armlib"
ENVS = "/exports/archive/hg-funcgenom-research/mdmanurung/conda/envs"
SCAR_PYTHON = f"{ENVS}/codex/bin/python"  # scar 0.7.0
RSCRIPT = f"{ENVS}/R4_51/bin/Rscript"  # dsb 2.0.1
REAL_CONFIGS = {  # dataset -> (config, variant) that the finished scAR seeds used
    "mule": (BENCH / "bench_p3_20261201/P3.2-mule-unstained/configs_v3/mule_unstained.json", "base_unstained"),
    "pdc101": (BENCH / "bench_p3_20261201/P3.2-pdc101/configs_v3/pdc101.json", "base"),
}
PROT_RANGE = (1.5, 3.0)  # dsb vignette gate on log10 ADT library, as for the 10x sets
RNA_MAX = 2.5  # dsb vignette gate on log10 RNA library
PACKAGE = {
    "scar": "scar==0.7.0",
    "dsb": "dsb==2.0.1",
    "scpda_original": "scPDA==0.6.0",
    "decontpro_original": "decontX==1.8.0",
}
SETTINGS = {  # what is hashed into config_sha; everything else is a package default
    "scar": {"per_batch": True, "feature_type": "ADT"},
    "dsb": {"per_batch": True, "denoise_counts": True, "use_isotype_control": True},
    "scpda_original": {"per_batch": True},
    "decontpro_original": {"per_batch": True, "cell_types": "ADT clusters"},
}


def dataset_h5ad(dataset):
    """h5ad of a data set; real development sets must match their frozen sha256."""
    if dataset.startswith("sim_") or dataset == "holdout":
        return WORK / "data" / dataset / "adata.h5ad"
    path = BENCH / FROZEN["data"][dataset]["path"]
    if sha256(path) != FROZEN["data"][dataset]["sha256"]:
        raise ValueError(f"{path} differs from frozen.yaml")
    return path


def place(arm, dataset, seed, source, minutes, extra, root=WORK / "fits"):
    """Put one native matrix in the fits layout, if its cell and protein names are those of the data set."""
    out = root / arm / dataset / f"s{seed}"
    label = f"{arm}/{dataset}/s{seed}"
    if out.exists():
        print(f"exists    {label}")
        return
    h5ad = dataset_h5ad(dataset)
    adata = ad.read_h5ad(h5ad)
    if source.suffix == ".parquet":
        native = pd.read_parquet(source)
    else:
        native = pd.read_csv(source, sep="\t", index_col="cell", dtype={"cell": str})

    # Names ---------------------------------------------------------------------
    wrong = []
    for axis, have, want in (
        ("cells", native.index, adata.obs_names),
        ("proteins", native.columns, adata.obsm["protein"].columns),
    ):
        missing, unknown = want.difference(have), have.difference(want)
        if len(missing) or len(unknown) or have.has_duplicates:
            wrong.append(f"{axis}: {len(missing)} missing, {len(unknown)} unknown, e.g. {[*missing, *unknown][:3]}")
    if not wrong and not np.isfinite(native.to_numpy()).all():
        wrong.append("NaN or infinite values")
    if wrong:
        print(f"mismatch  {label} ({source}): {'; '.join(wrong)}")
        return

    # Write ---------------------------------------------------------------------
    out.mkdir(parents=True)
    if source.suffix == ".parquet":
        (out / "native.parquet").symlink_to(source)
    else:
        native.to_parquet(out / "native.parquet")
    info = {
        "run_id": FROZEN["run_id"],
        "arm": arm,
        "dataset": dataset,
        "seed": seed,
        "package_sha": PACKAGE[arm],
        "config_sha": config_sha(SETTINGS[arm], {}),
        "patch_sha256": None,
        "init_kwargs": SETTINGS[arm],
        "train_kwargs": {},
        "epochs": None,
        "final_kl_weight": None,
        "minutes": minutes,
        "n_cells": adata.n_obs,
        "z_donor_slope": None,
        "residual_share": None,
        "data_sha256": sha256(h5ad),
        "source": str(source),
        "source_sha256": sha256(source),
    } | extra
    (out / "fit_info.json").write_text(json.dumps(info, indent=1))
    print(f"placed    {label}")


def sim_batches(dataset, adata, proteins):
    """Yield (batch, ADT of the empty droplets, ambient profile, rule) of a simulation data set."""
    from hdprovi.preprocessing import estimate_adt_ambient

    empties = pd.read_pickle(WORK / "data" / dataset / "empties.pkl")
    raw = empties["raw_counts"].tocsr()
    barcodes = pd.Index(empties["raw_barcodes"])
    features = pd.Index(empties["feature_names"])
    for batch in sorted(adata.obs["batch"].unique()):
        cells = adata.obs_names[adata.obs["batch"] == batch]
        rows = np.flatnonzero(empties["droplet_batch"] == batch)
        # scAR: ambient composition of this batch, at the estimator's defaults
        ambient = estimate_adt_ambient(raw[rows], barcodes[rows], cells, list(features), adt_features=proteins)
        # dsb: simulated non-cell droplets are empty by construction; the vignette gate keeps almost none of them
        empty = rows[~barcodes[rows].isin(cells)]
        yield batch, raw[empty][:, features.get_indexer(proteins)], ambient, "every non-cell droplet"


def holdout_batches(adata, proteins):
    """Same for the holdout: profiles of prepare_holdout.py, antibodies matched as there, dsb vignette gate."""
    from prepare_holdout import CAPTURES, antibody_columns, antibody_table, read_10x

    profiles = pd.read_pickle(WORK / "data/holdout/ambient_per_batch.pkl")
    table = antibody_table()
    rule = f"not a cell, log10 ADT in {PROT_RANGE}, log10 RNA < {RNA_MAX}"
    for batch in sorted(adata.obs["batch"].unique()):
        path = CAPTURES[batch].with_name(CAPTURES[batch].name.replace("_filtered_", "_raw_"))
        counts, barcodes, features = read_10x(path)
        adt = counts[:, antibody_columns(features, table)[proteins].to_numpy()]
        genes = np.flatnonzero(features["feature_type"] == "Gene Expression")
        adt_log = np.log10(np.asarray(adt.sum(axis=1)).ravel() + 1)
        rna_log = np.log10(np.asarray(counts[:, genes].sum(axis=1)).ravel() + 1)
        empty = ~pd.Index(batch + "_" + barcodes).isin(adata.obs_names)
        empty &= (adt_log >= PROT_RANGE[0]) & (adt_log <= PROT_RANGE[1]) & (rna_log < RNA_MAX)
        yield batch, adt[np.flatnonzero(empty)], profiles[batch], rule


def make_inputs(dataset):
    """Per-batch ambient profiles, dsb matrices and the arm-library config of a sim set or the holdout."""
    out = WORK / "baseline_inputs" / dataset
    out.mkdir(parents=True)  # inputs are never overwritten
    h5ad = dataset_h5ad(dataset)
    adata = ad.read_h5ad(h5ad)
    protein = adata.obsm["protein"]
    proteins = list(protein.columns)
    isotypes = ISOTYPES["sim" if dataset.startswith("sim_") else dataset]
    if not set(isotypes) <= set(proteins):
        raise ValueError(f"isotype names missing from the data: {sorted(set(isotypes) - set(proteins))}")
    (out / "proteins.txt").write_text("\n".join(proteins) + "\n")

    if dataset == "holdout":
        batches = holdout_batches(adata, proteins)
    else:
        batches = sim_batches(dataset, adata, proteins)
    profiles, summary = [], []
    for batch, empty, ambient, rule in batches:
        cells = adata.obs_names[adata.obs["batch"] == batch]
        profiles.append(pd.DataFrame({"batch": batch, "protein": ambient.feature_names, "profile": ambient.profile}))
        scipy.io.mmwrite(out / f"{batch}_empty.mtx", sp.csr_matrix(empty.T))
        scipy.io.mmwrite(out / f"{batch}_cells.mtx", sp.csr_matrix(protein.loc[cells].to_numpy().T))
        (out / f"{batch}_cells.txt").write_text("\n".join(cells) + "\n")
        summary.append({"batch": batch, "n_cells": len(cells), "n_empty": empty.shape[0], "empty_rule": rule})
        print(summary[-1], flush=True)

    pd.concat(profiles).to_csv(out / "profiles.tsv", sep="\t", index=False)
    pd.DataFrame(summary).to_csv(out / "droplets.tsv", sep="\t", index=False)
    config = {
        "set": dataset,
        "batch_key": "batch",
        "batches": [row["batch"] for row in summary],
        "proteins": proteins,
        "isotypes": isotypes,
        "variants": {
            "base": {
                "h5ad": str(h5ad),
                "dsb_cells_mtx": str(out / "{batch}_cells.mtx"),
                "dsb_cells_txt": str(out / "{batch}_cells.txt"),
            }
        },
        "ambient": {"profiles_tsv": str(out / "profiles.tsv")},
        "dsb": {"empty_mtx": str(out / "{batch}_empty.mtx"), "proteins_txt": str(out / "proteins.txt")},
    }
    (out / "config.json").write_text(json.dumps(config, indent=1))


def main():
    """One mode, one data set."""
    mode, dataset = sys.argv[1], sys.argv[2]
    if mode == "inputs":
        make_inputs(dataset)
        return
    smoke = "--smoke" in sys.argv
    seed = int(sys.argv[3]) if mode == "scar" else 0
    work = WORK / "smoke" if smoke else WORK
    root = work if smoke else WORK / "fits"
    if (root / mode / dataset / f"s{seed}").exists():
        raise FileExistsError(f"{root / mode / dataset / f's{seed}'} exists")
    config, variant = REAL_CONFIGS.get(dataset, (WORK / "baseline_inputs" / dataset / "config.json", "base"))
    runs = work / "baseline_runs"
    if mode == "scar":
        command = [SCAR_PYTHON, ARMLIB / "run_scar_v4.py", "--seed", str(seed)]
        command += ["--cpu", "--max-epochs", "2"] if smoke else []
        folder = f"scar__per_batch__s{seed}"
    elif mode == "dsb":
        command = [RSCRIPT, ARMLIB / "run_dsb_v2.R", "--mode", "iso"]
        folder = "dsb_iso__per_batch__s0"
    else:
        raise ValueError(f"unknown mode {mode!r}")
    command += ["--config", config, "--variant", variant, "--out", runs]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    subprocess.run(command, check=True, env=env)

    run = runs / json.loads(config.read_text())["set"] / variant / folder
    done = json.loads((run / "fit_info.json").read_text())
    extra = {k: done[k] for k in ("profiles_tsv", "profiles_tsv_sha256", "declared_isotypes") if k in done}
    extra |= {"runner_config": done["config"], "runner_sha256": done["runner_sha256"], "smoke": smoke}
    if mode == "dsb":
        extra["droplets"] = pd.read_csv(config.parent / "droplets.tsv", sep="\t").to_dict("records")
    scored = "native.parquet" if mode == "scar" else "native.tsv.gz"
    place(mode, dataset, seed, run / scored, done["runtime_s"] / 60, extra, root=root)
    # a mismatch only prints; the job must not end as COMPLETED without a matrix
    if not (root / mode / dataset / f"s{seed}" / "fit_info.json").exists():
        raise ValueError(f"{mode} {dataset} s{seed} was not placed; see the mismatch line above")


if __name__ == "__main__":
    main()
