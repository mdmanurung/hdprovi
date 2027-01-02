"""Phase 2 benchmark runner, scorer, and figure renderer for Main Fig. 3 & ED Figs. 3, 6."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hdprovi_figs")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from common.datasets import load_dataset
from common.metrics import (
    RNA_CONTRASTS,
    RNA_GROUPS,
    capture_mixing_within_donor,
    clr_transform,
    dead_proteins,
    marker_masks,
    removal,
    resolve_protein_col,
    within_lineage_pos_rho,
    z_donor_program_slope,
)
from common.runners import (
    has_cached_fit,
    load_cached_matrix,
    run_dsb_arm,
    run_hdprovi_arm,
    run_mrvi_arm,
    run_scar_arm,
    run_scvi_arm,
    run_totalvi_arm,
    time_dsb,
    time_scar,
)
from common.style import (
    DOUBLE_COL_IN,
    OUT_TABLES,
    PALETTE,
    REPO_ROOT,
    SEEDS,
    add_panel_label,
    apply_nature_style,
    save_pub_figure,
)
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

PHASE2_DATASETS = ["sim_realistic", "sim_stress", "mule", "pdc101", "gse328561_holdout"]
N_SCIB = 20000
SCIB_SEED = 20261107

LATENT_ARMS = [
    ("HDProVI (ambient_isotype)", "hdprovi_ambient_isotype"),
    ("HDProVI (totalvi)", "hdprovi_totalvi"),
    ("totalVI", "totalvi_scvitools"),
    ("MrVI", "mrvi"),
    ("scVI", "scvi"),
]


def _build_fit_jobs() -> list[tuple[str, str, int, dict]]:
    jobs: list[tuple[str, str, int, dict]] = []
    for ds in PHASE2_DATASETS:
        for seed in SEEDS:
            jobs.append(("mrvi", ds, seed, {}))
            jobs.append(("scvi", ds, seed, {}))
    # gse328561_holdout multimodal arms (other 4 datasets cached in Phase 1)
    for seed in SEEDS:
        for arm in ("hdprovi_ambient_isotype", "hdprovi_totalvi", "totalvi_scvitools", "scar"):
            jobs.append((arm, "gse328561_holdout", seed, {}))
    jobs.append(("dsb", "gse328561_holdout", 0, {}))
    # ED Fig. 3 ablations (3 seeds on sim_realistic and mule)
    for ds in ("sim_realistic", "mule"):
        for seed in SEEDS[:3]:
            jobs.append(("hdprovi_uprior_normal", ds, seed, {"init_overrides": {"u_prior": "standard"}}))
            jobs.append(("hdprovi_pdrop_0.0", ds, seed, {"init_overrides": {"protein_dropout_rate": 0.0}}))
            jobs.append(("hdprovi_pdrop_0.25", ds, seed, {"init_overrides": {"protein_dropout_rate": 0.25}}))
    return jobs


def cmd_fit(gpu: int, shard: int, n_shards: int = 2) -> None:
    """Run sharded model fits for Figure 3 and Extended Data Figure 3."""
    jobs = _build_fit_jobs()
    my_jobs = [j for idx, j in enumerate(jobs) if idx % n_shards == shard]
    print(f"[fig3 fit] GPU={gpu} shard={shard}/{n_shards}: {len(my_jobs)} jobs (total {len(jobs)})", flush=True)
    for arm, ds, seed, extra_kw in my_jobs:
        if arm == "mrvi":
            run_mrvi_arm(ds, seed, gpu=gpu)
        elif arm == "scvi":
            run_scvi_arm(ds, seed, gpu=gpu)
        elif arm == "totalvi_scvitools":
            run_totalvi_arm(ds, seed, gpu=gpu)
        elif arm == "scar":
            run_scar_arm(ds, seed, gpu=gpu)
        elif arm == "dsb":
            run_dsb_arm(ds)
        else:
            run_hdprovi_arm(arm, ds, seed, gpu=gpu, **extra_kw)


def cmd_scaling(gpu: int) -> None:
    """Time and profile every arm at 5k to 100k cells; the two-stage rows run denoiser then MrVI in sequence."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    import hdprovi

    adata_full, ambient, isotypes, _ = load_dataset("mule")
    adata_full = adata_full[(adata_full.obs["sample"].astype(str) != "unstained").to_numpy()].copy()
    proteins = list(adata_full.obsm["protein"].columns)
    pooled = np.asarray(ambient.profile, dtype=np.float64)
    pooled = (pooled.mean(axis=0) if pooled.ndim == 2 else pooled).ravel()
    pooled = np.clip(pooled, 1e-12, None) / np.clip(pooled, 1e-12, None).sum()
    rng = np.random.default_rng(SEEDS[0])
    sizes = [5000, 15000, 30000, adata_full.n_obs, 100000]
    work = REPO_ROOT / "experiments" / "figures" / "output" / "cache" / "scaling_tmp"
    seed = SEEDS[0]
    max_epochs = 150  # same budget as the benchmark fits
    rows: list[dict] = []

    def log_row(n_cells, arm, elapsed, peak_mib, resampled, note=""):
        row = {"n_cells": n_cells, "arm": arm, "elapsed_sec": elapsed, "peak_vram_mib": peak_mib, "resampled": resampled, "note": note}
        rows.append(row)
        print(f"  [scaling] n={n_cells} {arm}: {elapsed:.1f}s, {peak_mib:.1f} MiB", flush=True)

    for n_cells in sizes:
        resampled = n_cells > adata_full.n_obs
        idx = rng.choice(adata_full.n_obs, size=n_cells, replace=resampled)
        sub = adata_full[idx].copy()
        sub.obs_names = [f"c_{i}" for i in range(n_cells)]
        sub.obsm["protein"] = sub.obsm["protein"].copy()
        sub.obsm["protein"].index = sub.obs_names
        sub.uns.pop("_scvi_uuid", None)
        mib = 1024.0**2

        a_h = sub.copy()
        scvi.settings.seed = seed
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        hdprovi.HDProVI.setup_anndata(a_h, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
        m_h = hdprovi.HDProVI(a_h, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=ambient, isotype_names=isotypes)
        m_h.train(max_epochs=max_epochs, n_epochs_kl_warmup=100, accelerator="gpu", devices=1, batch_size=256, early_stopping=False, device_cache=True, enable_progress_bar=False)
        log_row(n_cells, "HDProVI (device_cache=True)", time.perf_counter() - t0, torch.cuda.max_memory_allocated() / mib, resampled, "matched 150 epochs, early_stopping=False")
        del m_h, a_h

        a_h_nocache = sub.copy()
        scvi.settings.seed = seed
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        hdprovi.HDProVI.setup_anndata(a_h_nocache, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
        m_h_nc = hdprovi.HDProVI(a_h_nocache, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=ambient, isotype_names=isotypes)
        m_h_nc.train(max_epochs=max_epochs, n_epochs_kl_warmup=100, accelerator="gpu", devices=1, batch_size=256, early_stopping=False, device_cache=False, enable_progress_bar=False)
        log_row(n_cells, "HDProVI (device_cache=False)", time.perf_counter() - t0, torch.cuda.max_memory_allocated() / mib, resampled, "matched 150 epochs, early_stopping=False, host-streamed")
        del m_h_nc, a_h_nocache

        a_t = sub.copy()
        scvi.settings.seed = seed
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        scvi.model.TOTALVI.setup_anndata(a_t, protein_expression_obsm_key="protein", batch_key="batch")
        m_t = scvi.model.TOTALVI(a_t)
        m_t.train(max_epochs=max_epochs, n_epochs_kl_warmup=100, accelerator="gpu", devices=1, batch_size=256, early_stopping=False, enable_progress_bar=False)
        log_row(n_cells, "totalVI", time.perf_counter() - t0, torch.cuda.max_memory_allocated() / mib, resampled, "matched 150 epochs, early_stopping=False")
        del m_t, a_t

        a_m = sub.copy()
        scvi.settings.seed = seed
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        scvi.external.MRVI.setup_anndata(a_m, sample_key="sample", batch_key="batch")
        m_m = scvi.external.MRVI(a_m)
        m_m.train(max_epochs=max_epochs, plan_kwargs={"n_epochs_kl_warmup": 100}, accelerator="gpu", devices=1, batch_size=256, early_stopping=False, enable_progress_bar=False)
        mrvi_t, mrvi_mib = time.perf_counter() - t0, torch.cuda.max_memory_allocated() / mib
        log_row(n_cells, "MrVI", mrvi_t, mrvi_mib, resampled, "matched 150 epochs, early_stopping=False")
        del m_m, a_m

        # Stage 1 of the two-stage pipelines, run for real on the same cells
        prot_df = sub.obsm["protein"].astype(float)
        scar_t = time_scar(prot_df, pooled, work, seed=seed, gpu=gpu)
        log_row(n_cells, "scAR + MrVI", mrvi_t + scar_t["elapsed_sec"], max(mrvi_mib, scar_t["peak_vram_mib"]), resampled, "scAR timed in its own process, pooled ambient profile, 200 epochs")
        emp = rng.poisson(lam=pooled * 60.0, size=(20000, len(proteins))).astype(float)  # stand-in empties: only the timing is used
        dsb_t = time_dsb(prot_df, emp, isotypes, work)
        log_row(n_cells, "dsb + MrVI", mrvi_t + dsb_t, mrvi_mib, resampled, "dsb timed on 20,000 simulated empty droplets (CPU); VRAM is MrVI only")
        pd.DataFrame(rows).to_csv(OUT_TABLES / "fig3_scaling.tsv", sep="\t", index=False)
        print(f"  [scaling] n={n_cells} done (flushed {len(rows)} rows)", flush=True)

    pd.DataFrame(rows).to_csv(OUT_TABLES / "fig3_scaling.tsv", sep="\t", index=False)
    postfit_tsv = Path(os.environ.get("HDPROVI_DATA_DIR", REPO_ROOT / "data")) / "postfit_timings.tsv"
    if postfit_tsv.exists():
        pd.read_csv(postfit_tsv, sep="\t").to_csv(OUT_TABLES / "ed6_postfit_speedup.tsv", sep="\t", index=False)
    print("Saved scaling tables to", OUT_TABLES, flush=True)


def _two_stage_embedding(u_mrvi: np.ndarray, prot_mat: np.ndarray, batch: np.ndarray, *, is_log: bool) -> np.ndarray:
    """MrVI ``u`` plus the top protein PCs, with capture-batch location and scale removed before the PCA.

    Each protein is centred and divided by its standard deviation within every batch, so batch shifts in
    ADT gain do not enter the PCs (centring alone left dsb + MrVI at capture mixing 0.25 on sim_stress,
    per-batch scaling gives 0.97). The PCs keep their own variances (no whitening) and together carry
    half of the embedding variance.
    """
    u_std = (u_mrvi - u_mrvi.mean(axis=0)) / np.clip(u_mrvi.std(axis=0), 1e-6, None)
    x_p = prot_mat if is_log else np.log1p(np.clip(prot_mat, 0.0, None))
    by_batch = pd.DataFrame(x_p).groupby(np.asarray(batch))
    x_p = (x_p - by_batch.transform("mean").to_numpy()) / np.clip(by_batch.transform("std").to_numpy(), 1e-6, None)
    pcs = PCA(n_components=min(10, x_p.shape[1]), random_state=0).fit_transform(x_p)
    scale = np.sqrt(np.var(u_std, axis=0).sum() / max(np.var(pcs, axis=0).sum(), 1e-8))
    return np.hstack([u_std, pcs * scale])


def _scib_scores(adata_sub: ad.AnnData, emb_dict: dict[str, np.ndarray], batch_key: str, label_key: str) -> pd.DataFrame:
    import jax
    from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
    from scib_metrics.nearest_neighbors import NeighborsResults

    sub = adata_sub.copy()
    for k, v in emb_dict.items():
        sub.obsm[k] = np.asarray(v, dtype=np.float32)
    has_batch = sub.obs[batch_key].nunique() > 1
    bm = Benchmarker(
        sub,
        batch_key=batch_key,
        label_key=label_key,
        embedding_obsm_keys=list(emb_dict.keys()),
        pre_integrated_embedding_obsm_key="X_pca",
        bio_conservation_metrics=BioConservation(),
        batch_correction_metrics=BatchCorrection() if has_batch else None,
        n_jobs=4,
    )
    bm.prepare()
    for emb in bm._emb_adatas.values():
        for key in [k for k in emb.uns if k.endswith("_neighbor_res")]:
            found = emb.uns[key]
            emb.uns[key] = NeighborsResults(
                indices=np.ascontiguousarray(found.indices),
                distances=np.ascontiguousarray(found.distances),
            )
    bm.benchmark()
    res = bm.get_results(min_max_scale=False, clean_names=False).drop(index="Metric Type").astype(float)
    # Compiled code is never freed otherwise; it hits vm.max_map_count and LLVM reports "Cannot allocate memory"
    jax.clear_caches()
    return res


def _knn_purity(emb: np.ndarray, labels: np.ndarray, k: int = 15) -> float:
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(emb))).fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)[:, 1:]
    return float(np.mean(labels[idx] == labels[:, None]))


def cmd_score() -> None:
    """Score latent integration, protein subset purity, stability, and ablations."""
    latent_rows: list[dict] = []
    subset_rows: list[dict] = []
    stability_rows: list[dict] = []
    ed3_rows: list[dict] = []

    for ds in PHASE2_DATASETS:
        adata, _, isotypes, _ = load_dataset(ds, data_seed=301)
        if ds == "mule":
            keep = adata.obs["sample"].astype(str) != "unstained"
            label_key = "celltypist"
        elif ds == "pdc101":
            keep = adata.obs["lineage"].notna()
            label_key = "lineage"
        elif ds.startswith("sim_"):
            keep = np.ones(adata.n_obs, dtype=bool)
            label_key = "cell_type"
        else:
            keep = np.ones(adata.n_obs, dtype=bool)
            label_key = "celltypist"

        ad_k = adata[keep].copy()
        if "batch" not in ad_k.obs:
            ad_k.obs["batch"] = ds
        if ad_k.obs["batch"].nunique() < 2:
            ad_k.obs["batch"] = "b0"
        ad_k.obs["batch"] = ad_k.obs["batch"].astype(str).astype("category")
        ad_k.obs[label_key] = ad_k.obs[label_key].astype(str).astype("category")

        rng = np.random.default_rng(SCIB_SEED)
        if ad_k.n_obs > N_SCIB:
            sub_idx = np.sort(rng.choice(ad_k.n_obs, size=N_SCIB, replace=False))
            ad_sub = ad_k[sub_idx].copy()
        else:
            ad_sub = ad_k.copy()
        sub_names = ad_sub.obs_names
        norm_sub = ad_sub.copy()
        sc.pp.normalize_total(norm_sub, target_sum=1e4)
        sc.pp.log1p(norm_sub)
        sc.pp.pca(norm_sub, n_comps=min(50, norm_sub.n_vars - 1), random_state=SCIB_SEED)
        ad_sub.obsm["X_pca"] = norm_sub.obsm["X_pca"]

        dsb_mat = load_cached_matrix("dsb", ds, 0, "dsb").loc[sub_names].to_numpy(float) if has_cached_fit("dsb", ds, 0) else None

        for seed in SEEDS:
            emb_dict: dict[str, np.ndarray] = {}
            for lbl, arm_id in LATENT_ARMS:
                if has_cached_fit(arm_id, ds, seed, require_latent=True):
                    emb_dict[lbl] = load_cached_matrix(arm_id, ds, seed, "latent_u").loc[sub_names].to_numpy(float)
            if "MrVI" in emb_dict:
                if dsb_mat is not None:
                    emb_dict["dsb + MrVI"] = _two_stage_embedding(emb_dict["MrVI"], dsb_mat, ad_sub.obs["batch"].astype(str).to_numpy(), is_log=True)
                if has_cached_fit("scar", ds, seed):
                    scar_mat = load_cached_matrix("scar", ds, seed, "native").loc[sub_names].to_numpy(float)
                    emb_dict["scAR + MrVI"] = _two_stage_embedding(emb_dict["MrVI"], scar_mat, ad_sub.obs["batch"].astype(str).to_numpy(), is_log=False)

            if not emb_dict:
                continue
            scib_df = _scib_scores(ad_sub, emb_dict, batch_key="batch", label_key=label_key)
            has_multi_donor = ad_sub.obs["donor"].nunique() > 1 if "donor" in ad_sub.obs else (ad_sub.obs["sample"].nunique() > 1)
            donor_col = "donor" if "donor" in ad_sub.obs else "sample"
            for arm_lbl, vec in emb_dict.items():
                mix = (
                    capture_mixing_within_donor(
                        vec,
                        ad_sub.obs[donor_col].astype(str).to_numpy(),
                        ad_sub.obs["batch"].astype(str).to_numpy(),
                        ad_sub.obs[label_key].astype(str).to_numpy(),
                    )
                    if (ds.startswith("sim_") or ds == "gse328561_holdout") and has_multi_donor
                    else np.nan
                )
                row_s = scib_df.loc[arm_lbl]
                latent_rows.append(
                    {
                        "dataset": ds,
                        "arm": arm_lbl,
                        "seed": seed,
                        "scib_bio": float(row_s["Bio conservation"]),
                        "scib_batch": float(row_s["Batch correction"]) if "Batch correction" in row_s.index else np.nan,
                        "capture_mixing": float(mix),
                    }
                )

    # Protein-defined subset resolution & cross-seed stability on Mulè
    ad_m, _, iso_m, _ = load_dataset("mule")
    stained = ad_m.obs["sample"].astype(str) != "unstained"
    ad_ms = ad_m[stained].copy()
    dsb_m = load_cached_matrix("dsb", "mule", 0, "dsb").loc[ad_ms.obs_names]
    # Subset labels come from raw CLR counts, which no arm under test owns
    lab_m = clr_transform(ad_ms.obsm["protein"].astype(float))
    grp_m = ad_ms.obs["celltypist"].astype(str).map(RNA_GROUPS).fillna("other").to_numpy()

    c45ra = resolve_protein_col(lab_m.columns, "CD45RA")
    c45ro = resolve_protein_col(lab_m.columns, "CD45RO")
    c56 = resolve_protein_col(lab_m.columns, "CD56")
    c16 = resolve_protein_col(lab_m.columns, "CD16")
    c57 = resolve_protein_col(lab_m.columns, "CD57")

    subset_masks: list[tuple[str, np.ndarray, np.ndarray]] = []
    if c45ra and c45ro:
        t_m = np.isin(grp_m, ["CD4 T", "CD8 T"])
        ra_hi = lab_m[c45ra].to_numpy() > lab_m[c45ro].to_numpy() + 0.5
        ro_hi = lab_m[c45ro].to_numpy() > lab_m[c45ra].to_numpy() + 0.5
        m_t = t_m & (ra_hi | ro_hi)
        subset_masks.append(("CD45RA vs CD45RO (T)", m_t, np.where(ra_hi[m_t], 1, 0)))
    if c56 and c16:
        nk_m = grp_m == "NK"
        hi16 = lab_m[c16].to_numpy() >= np.quantile(lab_m.loc[nk_m, c16], 0.65)
        lo16 = lab_m[c16].to_numpy() <= np.quantile(lab_m.loc[nk_m, c16], 0.35)
        m_nk = nk_m & (hi16 | lo16)
        subset_masks.append(("CD56/CD16 NK", m_nk, np.where(hi16[m_nk], 1, 0)))
    if c57:
        cd8_m = grp_m == "CD8 T"
        hi57 = lab_m[c57].to_numpy() >= np.quantile(lab_m.loc[cd8_m, c57], 0.70)
        lo57 = lab_m[c57].to_numpy() <= np.quantile(lab_m.loc[cd8_m, c57], 0.30)
        m_57 = cd8_m & (hi57 | lo57)
        subset_masks.append(("CD57+/- (CD8 T)", m_57, np.where(hi57[m_57], 1, 0)))

    for seed in SEEDS:
        emb_m: dict[str, np.ndarray] = {}
        for lbl, arm_id in LATENT_ARMS:
            if has_cached_fit(arm_id, "mule", seed, require_latent=True):
                emb_m[lbl] = load_cached_matrix(arm_id, "mule", seed, "latent_u").loc[ad_ms.obs_names].to_numpy(float)
        if "MrVI" in emb_m:
            emb_m["dsb + MrVI"] = _two_stage_embedding(emb_m["MrVI"], dsb_m.to_numpy(float), ad_ms.obs["batch"].astype(str).to_numpy(), is_log=True)
            if has_cached_fit("scar", "mule", seed):
                scar_m = load_cached_matrix("scar", "mule", seed, "native").loc[ad_ms.obs_names].to_numpy(float)
                emb_m["scAR + MrVI"] = _two_stage_embedding(emb_m["MrVI"], scar_m, ad_ms.obs["batch"].astype(str).to_numpy(), is_log=False)
        for sub_name, mask_sub, y_sub in subset_masks:
            for arm_lbl, vec in emb_m.items():
                v_sub = vec[mask_sub]
                subset_rows.append(
                    {
                        "subset": sub_name,
                        "arm": arm_lbl,
                        "seed": seed,
                        "knn_purity": _knn_purity(v_sub, y_sub, k=15),
                        "silhouette": float(silhouette_score(v_sub, y_sub)),
                    }
                )

    # Cross-seed reproducibility on Mulè
    rng_st = np.random.default_rng(0)
    idx_2k = rng_st.choice(ad_ms.n_obs, size=min(2000, ad_ms.n_obs), replace=False)
    for lbl, arm_id in (("HDProVI (ambient_isotype)", "hdprovi_ambient_isotype"), ("totalVI", "totalvi_scvitools"), ("MrVI", "mrvi")):
        us = [load_cached_matrix(arm_id, "mule", s, "latent_u").loc[ad_ms.obs_names].to_numpy(float)[idx_2k] for s in SEEDS if has_cached_fit(arm_id, "mule", s, require_latent=True)]
        u_rhos = []
        for i in range(len(us)):
            for j in range(i + 1, len(us)):
                u_rhos.append(float(spearmanr(pdist(us[i]), pdist(us[j])).statistic))
        nat_rhos = []
        if arm_id != "mrvi":
            kind = "native_posterior" if arm_id.startswith("hdprovi_") else "native"
            mats = [load_cached_matrix(arm_id, "mule", s, kind).loc[ad_ms.obs_names].to_numpy(float).ravel() for s in SEEDS if has_cached_fit(arm_id, "mule", s)]
            for i in range(len(mats)):
                for j in range(i + 1, len(mats)):
                    nat_rhos.append(float(spearmanr(mats[i][::20], mats[j][::20]).statistic))
        stability_rows.append(
            {
                "arm": lbl,
                "u_dist_spearman_mean": float(np.mean(u_rhos)) if u_rhos else np.nan,
                "u_dist_spearman_sd": float(np.std(u_rhos, ddof=1)) if len(u_rhos) > 1 else np.nan,
                "native_spearman_mean": float(np.mean(nat_rhos)) if nat_rhos else np.nan,
                "native_spearman_sd": float(np.std(nat_rhos, ddof=1)) if len(nat_rhos) > 1 else np.nan,
            }
        )

    # ED Fig. 3 ablations on sim_realistic and mule
    ablation_specs = [
        ("u_prior='mog' (default)", "hdprovi_ambient_isotype"),
        ("u_prior='vamp'", "hdprovi_uprior_vamp"),
        ("u_prior='normal'", "hdprovi_uprior_normal"),
        ("p_drop=0.0", "hdprovi_pdrop_0.0"),
        ("p_drop=0.15 (default)", "hdprovi_ambient_isotype"),
        ("p_drop=0.25", "hdprovi_pdrop_0.25"),
    ]
    for ds in ("sim_realistic", "mule"):
        ad_d, _, iso_d, ex_d = load_dataset(ds, data_seed=301)
        raw_d = ad_d.obsm["protein"].astype(float)
        prot_d = [c for c in raw_d.columns if c not in iso_d]
        if ds == "mule":
            unst = (ad_d.obs["sample"].astype(str) == "unstained").to_numpy()
            grp_d = ad_d.obs["celltypist"].astype(str).map(RNA_GROUPS).where(~unst)
            pos_d, _ = marker_masks(prot_d, grp_d, RNA_CONTRASTS)
            rem_d = pd.DataFrame(dict.fromkeys(pos_d.columns, unst), index=ad_d.obs_names)
            skip_iso = iso_d
        else:
            nat_d = ex_d["truth"]["native"].loc[ad_d.obs_names, prot_d]
            pos_d, rem_d = nat_d > 0.0, nat_d == 0.0
            skip_iso = list(iso_d) + list(ex_d["truth"].get("absent_targets", []))
        for abl_lbl, arm_id in ablation_specs:
            for seed in SEEDS[:3]:
                if not has_cached_fit(arm_id, ds, seed):
                    continue
                mat = load_cached_matrix(arm_id, ds, seed, "native_posterior")[prot_d]
                ed3_rows.append(
                    {
                        "dataset": ds,
                        "ablation": abl_lbl,
                        "seed": seed,
                        "removal": removal(raw_d, mat, rem_d),
                        "pos_rank_rho": within_lineage_pos_rho(raw_d, mat, pos_d),
                        "n_dead": len(dead_proteins(mat, skip_iso)),
                    }
                )

    # Donor-program recovery: slope of pairwise donor distance in z against the planted donor-level gap
    z_rows: list[dict] = []
    ad_s, _, _, ex_s = load_dataset("sim_realistic", data_seed=301)
    for lbl, arm_id in (("HDProVI (ambient_isotype)", "hdprovi_ambient_isotype"), ("MrVI", "mrvi")):
        for seed in SEEDS:
            if has_cached_fit(arm_id, "sim_realistic", seed):
                z_mat = load_cached_matrix(arm_id, "sim_realistic", seed, "latent_z").loc[ad_s.obs_names].to_numpy(float)
                z_rows.append({"arm": lbl, "seed": seed, "z_donor_slope": z_donor_program_slope(z_mat, ad_s, ex_s["truth"])})
    pd.DataFrame(z_rows).to_csv(OUT_TABLES / "fig3_z_donor_slope.tsv", sep="\t", index=False)

    pd.DataFrame(latent_rows).to_csv(OUT_TABLES / "fig3_latent_metrics.tsv", sep="\t", index=False)
    subset_df = pd.DataFrame(subset_rows)
    subset_df.insert(0, "dataset", "mule")
    subset_df.to_csv(OUT_TABLES / "fig3_protein_subsets.tsv", sep="\t", index=False)
    pd.DataFrame(stability_rows).to_csv(OUT_TABLES / "fig3_seed_stability.tsv", sep="\t", index=False)
    pd.DataFrame(ed3_rows).to_csv(OUT_TABLES / "ed3_ablations.tsv", sep="\t", index=False)
    print("Scored all Phase 2 tables into", OUT_TABLES, flush=True)


def cmd_plot() -> None:
    """Render Figure 3 and Extended Data Figures 3 and 6."""
    apply_nature_style()
    lat = pd.read_csv(OUT_TABLES / "fig3_latent_metrics.tsv", sep="\t")
    sub = pd.read_csv(OUT_TABLES / "fig3_protein_subsets.tsv", sep="\t")
    stab = pd.read_csv(OUT_TABLES / "fig3_seed_stability.tsv", sep="\t")
    ed3 = pd.read_csv(OUT_TABLES / "ed3_ablations.tsv", sep="\t")

    # Main Fig. 3 (Panels a-d)
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.8))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.32)

    # Panel a: scIB bio vs batch on sim_stress & gse328561_holdout
    ax_a = fig.add_subplot(gs[0, 0])
    add_panel_label(ax_a, "a")
    lat_sub = lat[lat["dataset"].isin(["sim_stress", "gse328561_holdout"])].groupby(["dataset", "arm"], as_index=False)[["scib_bio", "scib_batch"]].mean()
    seen = set()
    for _, r in lat_sub.iterrows():
        col = PALETTE.get(r["arm"], "#666666")
        mk = "o" if r["dataset"] == "sim_stress" else "^"
        lbl = r["arm"] if r["arm"] not in seen else None
        seen.add(r["arm"])
        ax_a.scatter(r["scib_batch"], r["scib_bio"], c=col, marker=mk, s=36, edgecolor="white", lw=0.4, label=lbl, zorder=3)
    ax_a.set_xlabel("scIB batch correction")
    ax_a.set_ylabel("scIB bio conservation")
    ax_a.set_title("Bio vs. batch (sim_stress ○, GSE328561 △)")
    ax_a.legend(fontsize=5.0, loc="center", ncol=2)
    ax_a.grid(True)

    # Panel b: Protein-defined subset resolution (kNN purity on Mulè)
    ax_b = fig.add_subplot(gs[0, 1])
    add_panel_label(ax_b, "b")
    if len(sub):
        s_agg = sub.groupby(["subset", "arm"], as_index=False)["knn_purity"].mean()
        subsets = s_agg["subset"].unique().tolist()
        arms_b = [a for a in ["HDProVI (ambient_isotype)", "MrVI", "dsb + MrVI", "scAR + MrVI", "totalVI", "scVI"] if a in s_agg["arm"].unique()]
        x_b = np.arange(len(subsets))
        w_b = 0.82 / max(len(arms_b), 1)
        for j, arm_n in enumerate(arms_b):
            ys = [float(s_agg.loc[(s_agg["subset"] == sn) & (s_agg["arm"] == arm_n), "knn_purity"].mean()) * 100 for sn in subsets]
            ax_b.bar(x_b + (j - len(arms_b) / 2 + 0.5) * w_b, ys, width=w_b, color=PALETTE.get(arm_n, "#777777"), label=arm_n)
        ax_b.set_xticks(x_b)
        ax_b.set_xticklabels(subsets, fontsize=5.0)
        ax_b.set_ylim(50, 122)
        ax_b.set_yticks([50, 60, 70, 80, 90, 100])
        ax_b.set_ylabel("kNN purity in u (%)")
        ax_b.set_title("Protein-defined immune subsets (Mulè)")
        ax_b.legend(fontsize=4.4, ncol=3, loc="upper center")
        ax_b.grid(True, axis="y")

    # Panel c: Cross-seed reproducibility (Mulè, 5 seeds)
    ax_c = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_c, "c")
    if len(stab):
        x_c = np.arange(len(stab))
        ax_c.bar(x_c - 0.18, stab["u_dist_spearman_mean"], yerr=stab["u_dist_spearman_sd"], width=0.34, color="#0072B2", label="Latent u distance ρ", capsize=2)
        has_prot = stab["native_spearman_mean"].notna().to_numpy()
        ax_c.bar(x_c[has_prot] + 0.18, stab.loc[has_prot, "native_spearman_mean"], yerr=stab.loc[has_prot, "native_spearman_sd"], width=0.34, color="#009E73", label="Native protein ρ", capsize=2)
        for xi in x_c[~has_prot]:
            ax_c.text(xi + 0.22, 0.04, "n/a\n(RNA only)", ha="left", va="bottom", fontsize=5.0, color="#555555")
        ax_c.set_xticks(x_c)
        ax_c.set_xticklabels(stab["arm"], fontsize=5.0)
        ax_c.set_ylim(0, 1.3)
        ax_c.set_xlim(-0.55, x_c[-1] + 0.7)
        ax_c.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_c.set_ylabel("Pairwise 5-seed Spearman ρ")
        ax_c.set_title("Cross-seed reproducibility (Mulè)")
        ax_c.legend(fontsize=5.0, loc="upper center", ncol=2)
        ax_c.grid(True, axis="y")

    # Panel d: Training scaling curve (5k - 100k cells)
    ax_d = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_d, "d")
    sc_path = OUT_TABLES / "fig3_scaling.tsv"
    if sc_path.exists():
        sc_df = pd.read_csv(sc_path, sep="\t")
        for arm_n in sc_df["arm"].unique():
            ss = sc_df[sc_df["arm"] == arm_n].sort_values("n_cells")
            ls = "--" if "device_cache=False" in str(arm_n) else "-"
            ax_d.plot(ss["n_cells"] / 1000.0, ss["elapsed_sec"], marker="o", ms=3.5, ls=ls, color=PALETTE.get(arm_n, "#777777"), label=arm_n)
        ax_d.set_xlabel("Cells (thousands)")
        ax_d.set_ylabel("GPU training time (s)")
        ax_d.set_title("Matched 150-epoch scaling (no early stop)")
        ax_d.legend(fontsize=4.2)
        ax_d.grid(True)

    save_pub_figure(fig, "fig3")

    # ED Fig. 3 (u_prior & protein_dropout_rate ablations), both datasets
    fig3, axes3 = plt.subplots(2, 2, figsize=(DOUBLE_COL_IN * 0.85, 4.6), constrained_layout=True)
    for row_i, (ds_n, ds_ttl) in enumerate((("mule", "Mulè"), ("sim_realistic", "sim_realistic"))):
        sub_m = ed3[ed3["dataset"] == ds_n].groupby("ablation", as_index=False)[["removal", "pos_rank_rho"]].mean()
        y3 = np.arange(len(sub_m))
        for col_i, (val, col, lab) in enumerate((("removal", "#0072B2", "Background removal (%)"), ("pos_rank_rho", "#009E73", "Positive-lineage Spearman ρ"))):
            ax3 = axes3[row_i, col_i]
            add_panel_label(ax3, "abcd"[2 * row_i + col_i])
            ax3.barh(y3, sub_m[val] * (100 if val == "removal" else 1), color=col, height=0.58)
            ax3.set_yticks(y3)
            ax3.set_yticklabels(sub_m["ablation"], fontsize=5.0)
            ax3.set_xlabel(lab)
            ax3.set_title(f"{ds_ttl}: {'removal' if val == 'removal' else 'rank ρ'} (3 seeds)")
            ax3.grid(True, axis="x")
    save_pub_figure(fig3, "ed_fig3")

    # ED Fig. 6 (Peak VRAM scaling & post-fit BLAS speedup)
    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN * 0.85, 2.8), constrained_layout=True)
    add_panel_label(ax6a, "a")
    add_panel_label(ax6b, "b")
    if sc_path.exists():
        sc_df = pd.read_csv(sc_path, sep="\t")
        for arm_n in sc_df["arm"].unique():
            ss = sc_df[sc_df["arm"] == arm_n].sort_values("n_cells")
            ls = "--" if "device_cache=False" in str(arm_n) else "-"
            ax6a.plot(ss["n_cells"] / 1000.0, ss["peak_vram_mib"] / 1024.0, marker="s", ms=3.5, ls=ls, color=PALETTE.get(arm_n, "#777777"), label=arm_n)
        ax6a.set_xlabel("Cells (thousands)")
        ax6a.set_ylabel("Peak GPU memory (GiB)")
        ax6a.set_title("Memory scaling (5k–100k cells)")
        ax6a.legend(fontsize=4.2)
        ax6a.grid(True)
    pf_path = OUT_TABLES / "ed6_postfit_speedup.tsv"
    if pf_path.exists():
        pf = pd.read_csv(pf_path, sep="\t").groupby(["call", "arm"], as_index=False)["seconds"].mean()
        calls = pf["call"].unique().tolist()
        x6 = np.arange(len(calls))
        for j, a_n in enumerate(("base", "new")):
            ys = [float(pf.loc[(pf["call"] == c) & (pf["arm"] == a_n), "seconds"].mean()) for c in calls]
            ax6b.bar(x6 + (j - 0.5) * 0.36, ys, width=0.35, color="#999999" if a_n == "base" else "#0072B2", label=a_n)
        ax6b.set_xticks(x6)
        ax6b.set_xticklabels(calls, rotation=25, ha="right", fontsize=4.6)
        ax6b.set_ylabel("Wall-clock time (s)")
        ax6b.set_title("Post-fit single-thread BLAS speedup")
        ax6b.legend(fontsize=5.0)
        ax6b.grid(True, axis="y")
    save_pub_figure(fig6, "ed_fig6")
    print("Rendered fig3, ed_fig3, ed_fig6.{png,pdf}", flush=True)


def main() -> None:
    """CLI entry point for Figure 3 fitting, scaling, scoring, and plotting."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--gpu", type=int, default=0)
    p_fit.add_argument("--shard", type=int, default=0)
    p_fit.add_argument("--n-shards", type=int, default=2)
    p_sc = sub.add_parser("scaling")
    p_sc.add_argument("--gpu", type=int, default=0)
    sub.add_parser("score")
    sub.add_parser("plot")
    args = parser.parse_args()
    if args.cmd == "fit":
        cmd_fit(args.gpu, args.shard, args.n_shards)
    elif args.cmd == "scaling":
        cmd_scaling(args.gpu)
    elif args.cmd == "score":
        cmd_score()
    elif args.cmd == "plot":
        cmd_plot()


if __name__ == "__main__":
    main()
