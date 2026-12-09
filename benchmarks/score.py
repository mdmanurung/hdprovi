"""Score every fit of one data set, as benchmarks/frozen.yaml says.

Purpose: one long table per data set with latent, denoising, guard and fit values.
    Formulas are in benchmarks/metrics.py and scib-metrics; only cell masks differ.
Run: sbatch --job-name=score_<dataset> benchmarks/score.sbatch <dataset>
     (.venv/bin/python benchmarks/score.py <dataset>)
Inputs: (B = mrtotalvi_bench, W = B/bench_default_20261208)
    benchmarks/frozen.yaml
    W/data/<dataset>/adata.h5ad      simulation and holdout cells
    W/data/<sim dataset>/truth.pkl   planted native rates
    B/<frozen path>                  the six real development sets
    W/fits/<arm>/<dataset>/s<seed>/  fit_info.json, native.parquet, latent_u.parquet
    benchmarks/verdict_development.json  needed to score holdout  [decide.py]
Outputs:
    W/scores/<dataset>.tsv           one row per run, metric and data set

Cell masks (frozen.yaml):
    removal         mule: unstained cells, every non-isotype protein; sim: cells with
                    planted native rate 0; others: marker-contrast negative cells
    positive_score  sim: planted native rate > 0; others: marker-contrast positives
    negative_score, lineage_auroc  marker-contrast cells (sim: planted rate; AUROC
                    only for proteins with MIN_GROUP cells on both sides)
    guards          every fitted cell
    latent          mule: stained cells; pdc101: sorted cells; others: all
frozen.yaml names no masks for the simulation; the rate rule above is set here.
"""

import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import metrics as m
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
from scib_metrics.nearest_neighbors import NeighborsResults

# Parameters -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "benchmarks/frozen.yaml"
BENCH = Path("/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench")
WORK = BENCH / "bench_default_20261208"
N_SCIB = 20000  # cells for scib (frozen.yaml)
SCIB_SEED = 20261107  # subsample and PCA seed (frozen.yaml)
N_PCS = 50  # "Unintegrated" PCA of log-normalised RNA


def unintegrated_pca(adata: ad.AnnData, cells: pd.Index) -> ad.AnnData:
    """Log-normalised copy of `cells` with their PCA in obsm["X_pca"]."""
    sub = adata[cells].copy()
    sc.pp.normalize_total(sub)
    sc.pp.log1p(sub)
    sc.pp.pca(sub, n_comps=N_PCS, random_state=SCIB_SEED)
    return sub


def read_fit_matrix(path: Path, cells: pd.Index, proteins: list | None = None) -> pd.DataFrame:
    """A fit's parquet matrix, aligned by cell (and protein) name."""
    table = pd.read_parquet(path)
    if proteins is not None:
        missing = sorted(set(proteins) - set(table.columns))
        if missing:
            raise ValueError(f"{path} lacks {len(missing)} proteins, first: {missing[:5]}")
        table = table[proteins]
    # A repeated cell name would add rows to every mean without an error.
    if table.index.has_duplicates:
        raise ValueError(f"{path} repeats cell names")
    table = table.loc[cells]
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError(f"{path} has NaN or infinite values")
    return table


def scib_rows(sub: ad.AnnData, keys: list, batch_key: str, label_key: str, bio: bool, batch: bool) -> pd.DataFrame:
    """One scib-metrics run: embeddings x (items and aggregates)."""
    bm = Benchmarker(
        sub,
        batch_key=batch_key,
        label_key=label_key,
        embedding_obsm_keys=keys,
        pre_integrated_embedding_obsm_key="X_pca",
        bio_conservation_metrics=BioConservation() if bio else None,
        batch_correction_metrics=BatchCorrection() if batch else None,
        n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
    )
    bm.prepare()
    # scib-metrics 0.6.2 slices its neighbour arrays, and umap's numba code (kBET,
    # graph connectivity) rejects a non-contiguous slice. Copy; values are unchanged.
    for emb in bm._emb_adatas.values():
        for key in [k for k in emb.uns if k.endswith("_neighbor_res")]:
            found = emb.uns[key]
            emb.uns[key] = NeighborsResults(
                indices=np.ascontiguousarray(found.indices), distances=np.ascontiguousarray(found.distances)
            )
    bm.benchmark()
    result = bm.get_results(min_max_scale=False, clean_names=False).drop(index="Metric Type").astype(float)
    # The aggregate is a mean that skips NaN, so a failed item must stop the run.
    if result.isna().any(axis=None):
        raise ValueError(f"scib returned NaN for {list(result.columns[result.isna().any()])}")
    return result.drop(columns="Total", errors="ignore")


def main():
    """Fits of one data set in, one score table out."""
    # Refusals -----------------------------------------------------------------
    # The held-out set stays unread until the development verdict is on disk.
    dataset = sys.argv[1]
    frozen = yaml.safe_load(FROZEN.read_text())
    is_sim = dataset.startswith("sim_")
    if not (is_sim or dataset in frozen["data"]):
        raise ValueError(f"unknown dataset {dataset!r}")
    if dataset == "holdout" and not (ROOT / "benchmarks/verdict_development.json").exists():
        sys.exit("holdout is not scored before benchmarks/verdict_development.json exists")
    out = WORK / "scores" / f"{dataset}.tsv"
    if out.exists():
        raise FileExistsError(out)

    # Data ---------------------------------------------------------------------
    # Real development sets are read at their frozen path and hash.
    if is_sim or dataset == "holdout":
        data_path = WORK / "data" / dataset / "adata.h5ad"
    else:
        data_path = BENCH / frozen["data"][dataset]["path"]
        with data_path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != frozen["data"][dataset]["sha256"]:
                raise ValueError(f"{data_path} does not match the frozen sha256")
    adata = ad.read_h5ad(data_path)
    obs = adata.obs
    raw = adata.obsm["protein"]
    isotypes = m.ISOTYPES["sim" if is_sim else dataset]
    if not set(isotypes) <= set(raw.columns):
        raise ValueError(f"isotype names missing from the data: {sorted(set(isotypes) - set(raw.columns))}")
    proteins = [p for p in raw.columns if p not in isotypes]

    # Cell masks ---------------------------------------------------------------
    # Latent cells and labels, then the (cell, protein) masks of the denoising metrics.
    latent_cells = adata.obs_names
    label_key = "celltypist"
    # Targets planted with no signal anywhere: zeroing them is correct, so the guards skip them.
    truly_absent = []
    if is_sim:
        label_key = "cell_type"
        truth = pd.read_pickle(WORK / "data" / dataset / "truth.pkl")
        truly_absent = truth["absent_targets"]
        native_truth = truth["native"].loc[adata.obs_names, proteins]
        positive, negative = native_truth > 0, native_truth == 0
        both = (positive.sum() >= m.MIN_GROUP) & (negative.sum() >= m.MIN_GROUP)
        auc_positive, auc_negative = positive.loc[:, both], negative.loc[:, both]
        removal_mask = negative
    else:
        if dataset == "pdc101":
            label_key = "lineage"
            group, contrasts = obs["lineage"], m.SORTED_CONTRASTS
            latent_cells = adata.obs_names[obs["lineage"].notna()]
        else:
            group, contrasts = obs["celltypist"].astype(str).map(m.RNA_GROUPS), m.RNA_CONTRASTS
        if dataset == "mule":
            unstained = obs["sample"] == "unstained"
            group = group.where(~unstained)
            latent_cells = adata.obs_names[~unstained]
        positive, negative = m.marker_masks(proteins, group, contrasts)
        auc_positive, auc_negative = positive, negative
        removal_mask = negative
        if dataset == "mule":
            removal_mask = pd.DataFrame(dict.fromkeys(proteins, unstained), index=adata.obs_names)

    # Fits ---------------------------------------------------------------------
    # One folder per arm and seed; a folder without fit_info.json is unfinished.
    folders = sorted(p for p in (WORK / "fits").glob(f"*/{dataset}/*") if p.is_dir())
    unfinished = [str(p) for p in folders if not (p / "fit_info.json").exists()]
    if unfinished:
        print("skipped, no fit_info.json:", *unfinished, sep="\n  ")
    candidates = [f"{n}_{b}" for n in frozen["noise_arms"] for b in frozen["bases"]]
    arms = candidates + [a for a in frozen["baselines"] if a != "raw"] + list(frozen["prior_work_arms"])
    fits = []
    for folder in (p for p in folders if (p / "fit_info.json").exists()):
        info = json.loads((folder / "fit_info.json").read_text())
        arm = folder.parents[1].name
        if arm not in arms or (info["arm"], info["dataset"], f"s{info['seed']}") != (arm, dataset, folder.name):
            raise ValueError(f"{folder}: unknown arm, or fit_info.json disagrees with the folder")
        fits.append((folder, info))
    if not fits:
        raise ValueError(f"no finished fit under {WORK / 'fits'} for {dataset}")
    # A fit that was never submitted leaves no folder, so count every arm.
    found = pd.Series([info["arm"] for _, info in fits]).value_counts().reindex(arms, fill_value=0)
    print(f"finished fits per arm ({len(frozen['training_seeds'])} seeds planned, dsb 1):", found.to_string(), sep="\n")

    scorer = (ROOT / "benchmarks/metrics.py").read_bytes() + Path(__file__).read_bytes()
    scorer_sha = hashlib.sha256(scorer).hexdigest()[:12]
    raw_info = {"run_id": frozen["run_id"], "arm": "raw"}
    rows = []

    def add(info: dict, task: str, metric: str, value, unit: str, n_cells: int) -> None:
        rows.append(
            {
                "run_id": info["run_id"],
                "task": task,
                "dataset": dataset,
                "arm": info["arm"],
                "config_sha": info.get("config_sha"),
                "package_sha": info.get("package_sha"),
                "train_seed": info.get("seed"),
                "data_seed": int(dataset.rsplit("_s", 1)[1]) if is_sim else None,
                "metric": metric,
                "value": value,
                "unit": unit,
                "n_cells": n_cells,
                "scorer_sha": scorer_sha,
            }
        )

    # Denoising and guards -----------------------------------------------------
    # Raw counts are one more arm. dsb values are not counts: AUROC only.
    for folder, info in [(None, raw_info), *fits]:
        arm = info["arm"]
        if arm == "scvi":
            continue
        if arm == "raw":
            native = raw[proteins]
        else:
            native = read_fit_matrix(folder / "native.parquet", adata.obs_names, proteins)
        n_auroc = int((auc_positive | auc_negative).any(axis=1).sum())
        add(info, "guard", "lineage_auroc", m.lineage_auroc(native, auc_positive, auc_negative), "auroc", n_auroc)
        if arm == "dsb":
            continue
        n_removal = int(removal_mask.any(axis=1).sum())
        add(info, "denoise", "removal", m.removal(raw, native, removal_mask), "fraction", n_removal)
        n_positive = int(positive.any(axis=1).sum())
        add(info, "denoise", "positive_score", m.detection_rate(native, positive), "fraction", n_positive)
        n_negative = int(negative.any(axis=1).sum())
        add(info, "denoise", "negative_score", m.detection_rate(native, negative), "fraction", n_negative)
        if is_sim:
            rmse = m.native_log1p_rmse(native, native_truth)
            add(info, "denoise", "native_log1p_rmse", rmse, "log1p counts", adata.n_obs)
        present = native.drop(columns=truly_absent)
        add(info, "guard", "n_dead", len(m.dead_proteins(present, isotypes)), "proteins", adata.n_obs)
        add(info, "guard", "n_flat", len(m.flat_proteins(raw, present, isotypes)), "proteins", adata.n_obs)

    # Fit record ---------------------------------------------------------------
    # Copied from fit_info.json. A candidate without a simulation slope gets NaN,
    # which decide.py counts as collapsed; real sets get no slope row.
    units = {"epochs": "epochs", "final_kl_weight": "weight", "minutes": "minutes"}
    for _, info in fits:
        if info["arm"] == "dsb":
            continue
        for metric, unit in units.items():
            if info.get(metric) is not None:
                add(info, "fit", metric, info[metric], unit, info["n_cells"])
        if is_sim and (info["arm"] in candidates or info.get("z_donor_slope") is not None):
            add(info, "guard", "z_donor_slope", info.get("z_donor_slope"), "slope", info["n_cells"])
        if info.get("residual_share") is not None:
            add(info, "guard", "residual_share", info["residual_share"], "fraction", info["n_cells"])

    # Latent embeddings --------------------------------------------------------
    # Same cells for every embedding; raw is the PCA of log-normalised RNA.
    chosen = latent_cells
    if len(chosen) > N_SCIB:
        picked = np.random.default_rng(SCIB_SEED).choice(len(chosen), N_SCIB, replace=False)
        chosen = chosen[np.sort(picked)]
    sub = unintegrated_pca(adata, chosen)
    sub.obs[label_key] = sub.obs[label_key].astype(str)
    sub.obsm["Unintegrated"] = sub.obsm["X_pca"]
    embeddings = {"Unintegrated": raw_info}
    latents = {}
    for folder, info in fits:
        if info["arm"] in ("scar", "dsb", "scpda_original", "decontpro_original"):  # no latent
            continue
        key = f"{info['arm']}|s{info['seed']}"
        latents[key] = read_fit_matrix(folder / "latent_u.parquet", latent_cells)
        sub.obsm[key] = latents[key].loc[sub.obs_names].to_numpy()
        embeddings[key] = info

    # Mixing within donor ------------------------------------------------------
    # Simulation and holdout only, on every latent cell, capped at 1.
    if is_sim or dataset == "holdout":
        pcs = unintegrated_pca(adata, latent_cells).obsm["X_pca"]
        cells = obs.loc[latent_cells]
        donor, batch, label = (cells[k].astype(str).to_numpy() for k in ("donor", "batch", label_key))
        spaces = {"Unintegrated": pcs, **{k: v.to_numpy() for k, v in latents.items()}}
        for key, space in spaces.items():
            value = np.minimum(m.capture_mixing_within_donor(space, donor, batch, label), 1.0)
            add(embeddings[key], "latent", "mixing", value, "ratio", len(latent_cells))

    # scib ---------------------------------------------------------------------
    # One batch: bio metrics only, with the constant batch column.
    has_batch = sub.obs["batch"].nunique() > 1
    result = scib_rows(sub, list(embeddings), "batch", label_key, bio=True, batch=has_batch)
    aggregates = {"Bio conservation": "scib_bio", "Batch correction": "scib_batch"}
    for key, info in embeddings.items():
        for column, value in result.loc[key].items():
            add(info, "latent", aggregates.get(column, f"scib_item_{column}"), value, "score", sub.n_obs)
    # Mule has a second, descriptive batch score with the sample as batch.
    if dataset == "mule":
        by_sample = scib_rows(sub, list(embeddings), "sample", label_key, bio=False, batch=True)
        for key, info in embeddings.items():
            value = by_sample.loc[key, "Batch correction"]
            add(info, "latent", "scib_batch_sample", value, "score", sub.n_obs)

    # Write --------------------------------------------------------------------
    # One file per data set, never overwritten.
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).astype({"train_seed": "Int64", "data_seed": "Int64"})
    table.to_csv(out, sep="\t", index=False, na_rep="", mode="x")
    print({p: version(p) for p in ("scib-metrics", "scanpy", "anndata", "numpy", "pandas", "scikit-learn")})


if __name__ == "__main__":
    main()
