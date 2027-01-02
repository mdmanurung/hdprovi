"""Phase 5: End-to-end 239-plex GSE194315 (PSO vs. Healthy) showcase + ED Fig. 2 update."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scvi
import torch
from sklearn.neighbors import KNeighborsClassifier

FIG_DIR = Path(__file__).resolve().parents[1]
if str(FIG_DIR) not in sys.path:
    sys.path.insert(0, str(FIG_DIR))

import hdprovi  # noqa: E402
from hdprovi.preprocessing import AmbientProfile  # noqa: E402

from common.datasets import ARCHIVE_BENCH, load_dataset  # noqa: E402
from common.metrics import (  # noqa: E402
    RNA_CONTRASTS,
    dead_proteins,
    flat_proteins,
    marker_masks,
    removal,
    within_lineage_pos_rho,
)
from common.style import (  # noqa: E402
    CFG,
    DOUBLE_COL_IN,
    OUT_TABLES,
    add_panel_label,
    apply_nature_style,
    save_pub_figure,
)

CACHE_DIR = ARCHIVE_BENCH / "cache_v2" / "fig6_gse194315"
SEEDS = list(CFG["manuscript"]["training_seeds"])

GSE_LINEAGE_MAP = {
    "CD4 Naive": "CD4 T",
    "CD4 TCM": "CD4 T",
    "CD4 TEM": "CD4 T",
    "CD4 CTL": "CD4 T",
    "Treg": "CD4 T",
    "CD8 Naive": "CD8 T",
    "CD8 TCM": "CD8 T",
    "CD8 TEM": "CD8 T",
    "B naive": "B",
    "B intermediate": "B",
    "B memory": "B",
    "Plasmablast": "B",
    "NK": "NK",
    "NK_CD56bright": "NK",
    "NK Proliferating": "NK",
    "CD14 Mono": "classical mono",
    "CD16 Mono": "non-classical mono",
}


def _donor_pool(adata) -> pd.Categorical:
    """One pool per donor: PBMC-05 if the donor has cells there, else the run holding most of its cells.

    The prepared ``donor_pool`` column compares only PBMC-03 with PBMC-04, so a donor seen only in PBMC-02
    (0 >= 0) lands in PBMC-03. Computed here, the prepared file stays untouched.
    """
    counts = pd.crosstab(adata.obs["sample"].astype(str), adata.obs["batch"].astype(str))
    pool = counts.idxmax(axis=1)
    pool[counts.get("PBMC-05", pd.Series(0, index=counts.index)) > 0] = "PBMC-05"
    return pd.Categorical(adata.obs["sample"].astype(str).map(pool))


def _set_gpu(gpu: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    torch.set_float32_matmul_precision("high")


def _slice_batch_ambient(amb_idx: AmbientProfile, key: str) -> AmbientProfile:
    pos = list(amb_idx.index).index(key)
    return AmbientProfile(
        feature_names=list(amb_idx.feature_names),
        profile=amb_idx.profile[pos : pos + 1].copy(),
        log1p_mean=amb_idx.log1p_mean[pos : pos + 1].copy(),
        log1p_sd=amb_idx.log1p_sd[pos : pos + 1].copy(),
        dsb_log_mean=amb_idx.dsb_log_mean[pos : pos + 1].copy(),
        dsb_log_sd=amb_idx.dsb_log_sd[pos : pos + 1].copy(),
        n_cell_free=int((amb_idx.n_empty_droplets or {}).get(key, 1000)),
        settings=dict(amb_idx.settings),
        droplet_counts=None if amb_idx.droplet_counts is None else amb_idx.droplet_counts[pos : pos + 1].copy(),
        index=(key,),
        index_key=amb_idx.index_key,
        n_empty_droplets={key: int((amb_idx.n_empty_droplets or {}).get(key, 1000))},
    )


def _fit_or_load_full(adata, ambient_per_batch, isotypes: list[str], seed: int):
    save_dir = CACHE_DIR / f"full_s{seed}"
    if (save_dir / "model.pt").exists():
        return hdprovi.HDProVI.load(save_dir, adata=adata)
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    ad_fit = adata.copy()
    hdprovi.HDProVI.setup_anndata(
        ad_fit, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = hdprovi.HDProVI(
        ad_fit,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient_per_batch,
        isotype_names=isotypes,
    )
    model.train(
        max_epochs=150,
        n_epochs_kl_warmup=80,
        accelerator="gpu",
        devices=1,
        batch_size=256,
        early_stopping=True,
        enable_progress_bar=False,
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save(save_dir, overwrite=True)
    return model


def _fit_or_load_ref_02_04(ad_ref, ref_amb, isotypes: list[str], seed: int):
    save_dir = CACHE_DIR / f"ref_02_04_s{seed}"
    if (save_dir / "model.pt").exists():
        return hdprovi.HDProVI.load(save_dir, adata=ad_ref)
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    ad_fit = ad_ref.copy()
    hdprovi.HDProVI.setup_anndata(
        ad_fit, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = hdprovi.HDProVI(
        ad_fit,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ref_amb,
        isotype_names=isotypes,
    )
    model.train(
        max_epochs=150,
        n_epochs_kl_warmup=80,
        accelerator="gpu",
        devices=1,
        batch_size=256,
        early_stopping=True,
        enable_progress_bar=False,
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save(save_dir, overwrite=True)
    return model


def cmd_run(gpu: int) -> None:
    _set_gpu(gpu)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    adata, amb_pooled, isotypes, extra = load_dataset("gse194315_spA")
    seed = SEEDS[0]
    adata.obs["donor_pool"] = _donor_pool(adata)

    # 1. Panel 6a: Per-lane empty-droplet QC & soup total-variation
    lane_qc = pd.read_csv(extra["lane_qc_path"], sep="\t")
    cells_per_lane = adata.obs["lane"].astype(str).value_counts().rename("n_cells_adata")
    lane_qc = (
        cells_per_lane.rename_axis("lane").reset_index().merge(lane_qc, on="lane", how="left", validate="1:1")
    )
    lane_qc["run"] = lane_qc["run"].fillna(lane_qc["lane"].str.rsplit("-", n=1).str[0])
    lane_qc["raw_adt_counted"] = lane_qc["srr"].notna()
    lane_qc = lane_qc.sort_values("lane").reset_index(drop=True)
    amb_lane = extra["ambient_per_lane"]
    amb_batch_idx = extra["ambient_per_batch_indexed"]
    pooled_vec = np.asarray(amb_pooled.profile, dtype=np.float64)

    tv_run, tv_pooled = [], []
    for r in lane_qc.itertuples(index=False):
        if not r.raw_adt_counted:  # PBMC-02-2 has no raw ADT reads, so no lane soup of its own
            tv_run.append(np.nan)
            tv_pooled.append(np.nan)
            continue
        p_l = amb_lane.rates.loc[r.lane].to_numpy(dtype=np.float64)
        p_r = amb_batch_idx.rates.loc[r.run].to_numpy(dtype=np.float64)
        tv_run.append(0.5 * float(np.abs(p_l - p_r).sum()))
        tv_pooled.append(0.5 * float(np.abs(p_l - pooled_vec).sum()))
    lane_qc["tv_to_run"] = tv_run
    lane_qc["tv_to_pooled"] = tv_pooled
    lane_qc.to_csv(OUT_TABLES / "fig6_lane_qc.tsv", sep="\t", index=False)

    top_idx = np.argsort(pooled_vec)[::-1][:15]
    top_df = amb_batch_idx.rates.iloc[:, top_idx].T.copy()
    top_df.insert(0, "protein", top_df.index)
    top_df["pooled_share"] = pooled_vec[top_idx]
    top_df.to_csv(OUT_TABLES / "fig6_lane_soup_top.tsv", sep="\t", index=False)

    # 2. Full 4-run fit + Panel 6b diagnostics & decontamination diff
    model = _fit_or_load_full(adata, extra["ambient_per_batch"], isotypes, seed=seed)
    if not (OUT_TABLES / "fig6_diagnostic_flags.tsv").exists():
        report = model.run_diagnostics(adata, cell_type_key="celltype", n_draws=10, batch_size=512)
        diff = model.get_decontamination_diff(
            adata, group_key=None, threshold=0.5, min_native_counts=3.0, min_fold_over_background=2.0, n_draws=10, batch_size=512
        )
        feat_df = diff["feature_diff"].reset_index().rename(columns={"index": "protein"})
        feat_df["raw_mean"] = feat_df["raw_sum"] / np.clip(feat_df["n_measured_cells"], 1, None)
        feat_df["native_mean"] = feat_df["native_sum"] / np.clip(feat_df["n_measured_cells"], 1, None)
        samp_df = diff["sample_summary"].reset_index()
        feat_df.to_csv(OUT_TABLES / "fig6_feature_diff.tsv", sep="\t", index=False)
        samp_df.to_csv(OUT_TABLES / "fig6_sample_diff.tsv", sep="\t", index=False)
        report.flags_frame().to_csv(OUT_TABLES / "fig6_diagnostic_flags.tsv", sep="\t", index=False)
        collapse = next(v for v in report.tables.values() if "native_fraction" in v.columns)
        sw = collapse[collapse["protein"].isin(report.switched_off_proteins)] if "protein" in collapse.columns else collapse.loc[report.switched_off_proteins]
        sw.merge(feat_df[["protein", "pct_diff", "ambient_pct", "nonspecific_pct", "n_cells_raw_pos", "n_cells_denoised_pos"]], on="protein", how="left", validate="1:1").to_csv(OUT_TABLES / "fig6_switched_off_proteins.tsv", sep="\t", index=False)

        # Isotype controls are dropped from the tables above; score them from the full decomposition
        dec_all = model.get_protein_noise_decomposition(adata, n_draws=10, batch_size=512, drop_isotypes=False)
        raw_iso = adata.obsm["protein"][isotypes].astype(float).mean()
        pd.DataFrame(
            {
                "protein": isotypes,
                "raw_mean": raw_iso[isotypes].to_numpy(),
                "native_mean": dec_all["native_posterior"][isotypes].mean().to_numpy(),
                "ambient_mean": dec_all["ambient"][isotypes].mean().to_numpy(),
                "nonspecific_mean": dec_all["nonspecific"][isotypes].mean().to_numpy(),
            }
        ).to_csv(OUT_TABLES / "fig6_isotype_diff.tsv", sep="\t", index=False)

        bio_prots = [c for c in adata.obsm["protein"].columns if c not in isotypes]
        nat = dec_all["native_posterior"][bio_prots]
        diag_summary = {
            "status": report.model_status,
            "model_status": report.model_status,
            "n_flags": int(len(report.flags)),
            "n_switched_off": int(len(report.switched_off_proteins)),
            "n_cells": int(adata.n_obs),
            "n_donors": int(adata.obs["sample"].nunique()),
            "n_bio_proteins": len(bio_prots),
            "n_isotypes": len(isotypes),
            "n_dead_proteins": int(len(dead_proteins(nat, isotypes))),
            "dead_protein_basis": "native_posterior, 10 draws",
            "pct_basis": "median over donors of each donor's median per-cell percent of observed counts (not a per-protein median)",
            "median_ambient_pct": float(samp_df["median_ambient_pct"].median()) if "median_ambient_pct" in samp_df.columns else float("nan"),
            "median_nonspecific_pct": float(samp_df["median_nonspecific_pct"].median()) if "median_nonspecific_pct" in samp_df.columns else float("nan"),
        }
        (OUT_TABLES / "fig6_diagnostics_summary.json").write_text(json.dumps(diag_summary, indent=2))

    # 3. Panel 6c: Design audit, pool-stratified MDS/PERMANOVA, PSO vs Healthy DA
    ph_samples = sorted(adata.obs.loc[adata.obs["status"].isin(["PSO", "Healthy"]), "sample"].astype(str).unique())
    ph_cell_idx = np.flatnonzero(adata.obs["sample"].astype(str).isin(ph_samples))
    if not (OUT_TABLES / "fig6_group_test.json").exists():
        des = hdprovi.check_design(
            adata, sample_key="sample", covariate_keys="status", batch_key="donor_pool", sample_subset=ph_samples
        )
        des.to_csv(OUT_TABLES / "fig6_design_audit.tsv", sep="\t", index=False)

        div_ph = model.get_sample_divergence(
            adata, indices=ph_cell_idx, latent="z", max_cells_per_sample=1500, batch_size=512, random_state=0
        )
        emb_ph = model.get_sample_embedding(divergence=div_ph)
        meta_s = adata.obs.drop_duplicates("sample").set_index("sample")
        emb_ph["status"] = meta_s.loc[emb_ph.index, "status"].astype(str)
        emb_ph["donor_pool"] = meta_s.loc[emb_ph.index, "donor_pool"].astype(str)
        emb_ph.to_csv(OUT_TABLES / "fig6_sample_embedding.tsv", sep="\t")

        snr = model.audit_sample_effects(adata=adata, indices=ph_cell_idx, random_state=0)
        perm = model.sample_group_test(
            "status",
            divergence=div_ph,
            adata=adata,
            strata_key="donor_pool",
            batch_key="donor_pool",
            random_state=0,
        )
        gt = {
            "n_pso": int((emb_ph["status"] == "PSO").sum()),
            "n_healthy": int((emb_ph["status"] == "Healthy").sum()),
            "permanova_r2": float(perm["permanova"]["R2"]),
            "permanova_p": float(perm["permanova"]["pvalue"]),
            "permdisp_p": float(perm["permdisp"]["pvalue"]),
            "between_sample_median": float(snr["between_sample_median"]),
            "within_sample_floor_median": float(snr["within_sample_floor_median"]),
            "signal_to_noise_ratio": float(snr["signal_to_noise_ratio"]),
        }
        (OUT_TABLES / "fig6_group_test.json").write_text(json.dumps(gt, indent=2))

        da = model.differential_abundance_test(
            "status",
            "celltype",
            adata=adata,
            sample_subset=ph_samples,
            covariates=["donor_pool"],
            method="qlf_nb",
            normalization="tmm",
        )
        da.to_csv(OUT_TABLES / "fig6_pso_vs_healthy_da.tsv", sep="\t", index=True, index_label="celltype")

    # 4. Panel 6d: Joint RNA + native surface-protein PSO vs Healthy DE & pseudobulk
    if not (OUT_TABLES / "fig6_pso_vs_healthy_de.tsv").exists():
        de_parts = []
        for ct in ("CD14 Mono", "CD4 TCM", "CD8 TEM", "NK", "B naive"):
            res = model.differential_expression(
                adata=adata,
                group_key="status",
                group1="PSO",
                group2="Healthy",
                cell_type_key="celltype",
                cell_type=ct,
                n_bootstrap=300,
                random_state=0,
            )
            for mod_name, key_name in (("RNA", "rna"), ("Protein", "protein")):
                df_m = res[key_name].copy()
                df_m.insert(0, "feature", df_m.index)
                df_m.insert(0, "modality", mod_name)
                df_m.insert(0, "celltype", ct)
                de_parts.append(df_m)
        pd.concat(de_parts, ignore_index=True).to_csv(OUT_TABLES / "fig6_pso_vs_healthy_de.tsv", sep="\t", index=False)

    if not (OUT_TABLES / "fig6_pseudobulk_summary.tsv").exists():
        pb = model.export_pseudobulk(adata, cell_type_key="celltype", min_cells=10, n_draws=10, batch_size=512)
        pb_rows = [
            {
                "celltype": k,
                "n_samples": int(v.n_obs),
                "n_genes": int(v.n_vars),
                "n_proteins": int(v.obsm["protein_native"].shape[1]),
            }
            for k, v in pb.items()
        ]
        pd.DataFrame(pb_rows).to_csv(OUT_TABLES / "fig6_pseudobulk_summary.tsv", sep="\t", index=False)

    # 5. Held-out PBMC-05 surgical query mapping
    if not (OUT_TABLES / "fig6_query_pbmc05_ood.tsv").exists():
        ad_ref = adata[adata.obs["batch"] != "PBMC-05"].copy()
        ad_ref.obs["sample"] = ad_ref.obs["sample"].astype(str).astype("category")
        ad_ref.obs["batch"] = ad_ref.obs["batch"].astype(str).astype("category")
        ref_amb = {r: extra["ambient_per_batch"][r] for r in ("PBMC-02", "PBMC-03", "PBMC-04")}
        ref_m = _fit_or_load_ref_02_04(ad_ref, ref_amb, isotypes, seed=seed)
        ref_sd = {k: v.detach().cpu().clone() for k, v in ref_m.module.state_dict().items()}
        n_ref = len(ref_m.sample_order)

        ad_q = adata[adata.obs["batch"] == "PBMC-05"].copy()
        ad_q.obs["sample"] = ad_q.obs["sample"].astype(str)
        ad_q.obs["batch"] = ad_q.obs["batch"].astype(str)
        q_samples = tuple(sorted(ad_q.obs["sample"].astype(str).unique()))
        p5 = _slice_batch_ambient(amb_batch_idx, "PBMC-05")
        n_q = len(q_samples)
        n_cf = int(p5.n_cell_free)
        amb_q = AmbientProfile(
            feature_names=list(p5.feature_names),
            profile=np.repeat(p5.profile, n_q, axis=0),
            log1p_mean=np.repeat(p5.log1p_mean, n_q, axis=0),
            log1p_sd=np.repeat(p5.log1p_sd, n_q, axis=0),
            dsb_log_mean=np.repeat(p5.dsb_log_mean, n_q, axis=0),
            dsb_log_sd=np.repeat(p5.dsb_log_sd, n_q, axis=0),
            n_cell_free=n_cf,
            settings=dict(p5.settings),
            droplet_counts=None if p5.droplet_counts is None else np.repeat(p5.droplet_counts, n_q, axis=0),
            index=q_samples,
            index_key="sample",
            n_empty_droplets={s: n_cf for s in q_samples},
        )
        prep_q = hdprovi.HDProVI.prepare_query_anndata(ad_q, ref_m)
        q_m = hdprovi.HDProVI.load_query_data(prep_q, ref_m, ambient_profile=amb_q)
        q_m.train(max_epochs=30, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
        ood_q = q_m.get_query_ood_diagnostics()

        u_ref = ref_m.get_latent_representation(ad_ref, give_z=False)
        u_q = q_m.get_latent_representation(give_z=False)
        knn = KNeighborsClassifier(n_neighbors=15).fit(u_ref, ad_ref.obs["celltype"].astype(str).to_numpy())
        pred_ct = knn.predict(u_q)
        acc = float((pred_ct == ad_q.obs["celltype"].astype(str).to_numpy()).mean())

        ood_out = pd.DataFrame(
            {
                "cell": ad_q.obs_names,
                "donor": ad_q.obs["sample"].astype(str).to_numpy(),
                "status": ad_q.obs["status"].astype(str).to_numpy(),
                "true_celltype": ad_q.obs["celltype"].astype(str).to_numpy(),
                "pred_celltype": pred_ct,
                "distance_ratio": ood_q["distance_ratio"].to_numpy(),
                "support_tier": ood_q["support_tier"].astype(str).to_numpy(),
            }
        )
        ood_out.to_csv(OUT_TABLES / "fig6_query_pbmc05_ood.tsv", sep="\t", index=False)

        q_sd = q_m.module.state_dict()
        max_drift = 0.0
        for k, ref_v in ref_sd.items():
            if k not in q_sd:
                continue
            q_v = q_sd[k].detach().cpu()
            if q_v.shape == ref_v.shape:
                diff_v = float((q_v - ref_v).abs().max().item())
            elif q_v.shape[0] > n_ref and ref_v.shape[0] == n_ref:
                diff_v = float((q_v[:n_ref] - ref_v).abs().max().item())
            else:
                continue
            max_drift = max(max_drift, diff_v)
        audit = {
            "n_tensors_compared": int(sum(1 for k in ref_sd if k in q_sd)),
            "n_ref_cells": int(ad_ref.n_obs),
            "n_query_cells": int(ad_q.n_obs),
            "n_query_donors": int(ad_q.obs["sample"].nunique()),
            "donor_overlap": int(len(set(ad_ref.obs["sample"].astype(str)) & set(ad_q.obs["sample"].astype(str)))),
            "knn_celltype_accuracy": acc,
            "max_ref_weight_drift": max_drift,
        }
        (OUT_TABLES / "fig6_query_freeze_audit.json").write_text(json.dumps(audit, indent=2))
    print("Saved all Phase 5 Fig. 6 tables to", OUT_TABLES, flush=True)


def cmd_ed2(gpu: int) -> None:
    """Fit & score ED Fig. 2 nonspecific_nonnegative + isotype_reg grid on 239-plex GSE194315."""
    _set_gpu(gpu)
    adata, _, isotypes, extra = load_dataset("gse194315_spA")
    raw_d = adata.obsm["protein"].astype(float)
    prot_d = [c for c in raw_d.columns if c not in isotypes]
    grp = adata.obs["celltype"].astype(str).map(GSE_LINEAGE_MAP)
    pos_d, neg_d = marker_masks(prot_d, grp, RNA_CONTRASTS)

    ed2_path = OUT_TABLES / "ed2_nonspecific_grid.tsv"
    existing = pd.read_csv(ed2_path, sep="\t") if ed2_path.exists() else pd.DataFrame()
    if len(existing):
        existing = existing[existing["dataset"] != "gse194315_spA"].copy()

    rows = []
    for reg in (0.0, 0.05, 0.2, 1.0):
        for seed in SEEDS[:3]:
            save_dir = CACHE_DIR / f"ed2_nonneg_reg{reg}_s{seed}"
            if (save_dir / "model.pt").exists():
                m = hdprovi.HDProVI.load(save_dir, adata=adata)
            else:
                scvi.settings.seed = seed
                torch.manual_seed(seed)
                ad_fit = adata.copy()
                hdprovi.HDProVI.setup_anndata(
                    ad_fit, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
                )
                from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

                tok = _LOADING_CHECKPOINT.set(True)
                try:
                    m = hdprovi.HDProVI(
                        ad_fit,
                        sample_key="sample",
                        protein_noise_model="ambient_isotype",
                        ambient_profile=extra["ambient_per_batch"],
                        isotype_names=isotypes,
                        nonspecific_nonnegative=True,
                        nonspecific_isotype_reg=float(reg),
                    )
                finally:
                    _LOADING_CHECKPOINT.reset(tok)
                m.train(
                    max_epochs=150,
                    n_epochs_kl_warmup=80,
                    accelerator="gpu",
                    devices=1,
                    batch_size=256,
                    early_stopping=True,
                    enable_progress_bar=False,
                )
                save_dir.mkdir(parents=True, exist_ok=True)
                m.save(save_dir, overwrite=True)
            mat = m.get_protein_noise_decomposition(adata, n_draws=10, batch_size=512)["native_posterior"][prot_d]
            rows.append(
                {
                    "dataset": "gse194315_spA",
                    "reg": float(reg),
                    "seed": int(seed),
                    "removal": removal(raw_d, mat, neg_d),
                    "pos_rank_rho": within_lineage_pos_rho(raw_d, mat, pos_d),
                    "n_flat": len(flat_proteins(raw_d, mat, isotypes)),
                    "n_dead": len(dead_proteins(mat, isotypes)),
                }
            )
            print(f"  [ed2/gse194315] reg={reg} seed={seed}: removal={rows[-1]['removal']:.3f}, rho={rows[-1]['pos_rank_rho']:.3f}", flush=True)

    out_df = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    out_df.to_csv(ed2_path, sep="\t", index=False)
    print("Updated ed2_nonspecific_grid.tsv with gse194315_spA", flush=True)


def cmd_plot() -> None:
    apply_nature_style()
    lane_qc = pd.read_csv(OUT_TABLES / "fig6_lane_qc.tsv", sep="\t")
    feat_df = pd.read_csv(OUT_TABLES / "fig6_feature_diff.tsv", sep="\t")
    emb_ph = pd.read_csv(OUT_TABLES / "fig6_sample_embedding.tsv", sep="\t", index_col=0)
    gt = json.loads((OUT_TABLES / "fig6_group_test.json").read_text())
    da = pd.read_csv(OUT_TABLES / "fig6_pso_vs_healthy_da.tsv", sep="\t")
    de = pd.read_csv(OUT_TABLES / "fig6_pso_vs_healthy_de.tsv", sep="\t")
    ood = pd.read_csv(OUT_TABLES / "fig6_query_pbmc05_ood.tsv", sep="\t")
    audit = json.loads((OUT_TABLES / "fig6_query_freeze_audit.json").read_text())
    diag = json.loads((OUT_TABLES / "fig6_diagnostics_summary.json").read_text())
    iso_df = pd.read_csv(OUT_TABLES / "fig6_isotype_diff.tsv", sep="\t")

    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL_IN, 5.6), constrained_layout=True)
    for idx_p, ax_p in enumerate(axes.flat):
        add_panel_label(ax_p, chr(ord("a") + idx_p))

    # 6a: Per-lane empty-droplet QC & soup TV
    ax_a = axes[0, 0]
    run_cols = {"PBMC-02": "#0072B2", "PBMC-03": "#009E73", "PBMC-04": "#E69F00", "PBMC-05": "#CC79A7"}
    x_a = np.arange(len(lane_qc))
    ax_a.bar(x_a, lane_qc["n_empty_droplets"].fillna(0) / 1000.0, color=[run_cols[r] for r in lane_qc["run"]], width=0.65)
    ax_a2 = ax_a.twinx()
    ax_a2.plot(x_a, lane_qc["tv_to_pooled"], color="#000000", marker="o", ms=2.5, lw=0.9)
    for xi in x_a[~lane_qc["raw_adt_counted"].to_numpy()]:
        ax_a.text(xi, 2, "no raw\nreads", rotation=90, ha="center", va="bottom", fontsize=4.0)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(lane_qc["lane"], rotation=45, ha="right", fontsize=4.2)
    ax_a.set_ylabel("Empty droplets (k)")
    ax_a2.set_ylabel("Soup TV distance")
    ax_a.set_title(f"16 lanes, {int(lane_qc['n_cells_adata'].sum()):,} cells;\n15 with raw reads", fontsize=5.8)
    ax_a.grid(True, axis="y")

    # 6b: Pre vs post decontamination across 234 biological proteins + 5 isotypes
    ax_b = axes[0, 1]
    ax_b.scatter(np.log1p(feat_df["raw_mean"]), np.log1p(feat_df["native_mean"]), s=9, c="#0072B2", alpha=0.75, label=f"{len(feat_df)} biological Ab")
    ax_b.scatter(np.log1p(iso_df["raw_mean"]), np.log1p(iso_df["native_mean"]), s=22, c="#D55E00", marker="^", label=f"{len(iso_df)} isotype controls")
    lim_b = float(max(np.log1p(feat_df["raw_mean"]).max(), np.log1p(feat_df["native_mean"]).max(), 1.0)) * 1.05
    ax_b.plot([0, lim_b], [0, lim_b], ls="--", lw=0.7, color="#666666")
    ax_b.set_xlabel("log1p(raw mean UMI)")
    ax_b.set_ylabel("log1p(native mean UMI)")
    ax_b.set_title(f"239-plex diagnostics: {diag['status']}\n{diag['n_flags']} flags, {diag['n_switched_off']} switched off, {diag['n_dead_proteins']} dead", fontsize=5.8)
    ax_b.legend(fontsize=4.6, loc="upper left")
    ax_b.grid(True)

    # 6c: Pool-stratified MDS embedding (PSO vs Healthy)
    ax_c = axes[0, 2]
    for st, col, mk in (("Healthy", "#009E73", "o"), ("PSO", "#D55E00", "s")):
        sub = emb_ph[emb_ph["status"] == st]
        ax_c.scatter(sub["MDS1"], sub["MDS2"], c=col, marker=mk, s=22, edgecolor="white", lw=0.4, label=f"{st} (n={len(sub)})")
    ax_c.set_xlabel("MDS 1")
    ax_c.set_ylabel("MDS 2")
    ax_c.set_title(f"PSO vs. Healthy\nPERMANOVA R²={gt['permanova_r2']:.3f}, p={gt['permanova_p']:.3f}", fontsize=5.8)
    ax_c.legend(fontsize=4.6, loc="best")
    ax_c.grid(True)

    # 6d: Donor-level differential abundance (top 8 cell types by p-value)
    ax_d = axes[1, 0]
    if len(da):
        da_top = da.sort_values("pvalue").head(8).iloc[::-1]
        y_da = np.arange(len(da_top))
        # the test reports statistic = first level minus second (alphabetical); flip it so that positive = PSO-enriched
        first = da_top["group_a"] if "group_a" in da_top.columns else da_top["level_a"]
        stat_pso = np.where(first.astype(str) == "PSO", da_top["statistic"], -da_top["statistic"])
        cols_da = ["#D55E00" if float(v) > 0 else "#0072B2" for v in stat_pso]
        ax_d.barh(y_da, stat_pso, color=cols_da, height=0.6)
        ax_d.axvline(0.0, color="#333333", lw=0.7)
        ax_d.set_yticks(y_da)
        ax_d.set_yticklabels(da_top["celltype"], fontsize=4.6)
        ax_d.set_xlabel("DA log2FC (PSO / Healthy; QLF-NB + TMM)")
        ax_d.set_title(f"Donor-level DA (adj. pool), top 8 of {len(da)}; min padj {da['padj'].min():.2f}", fontsize=5.8)
        ax_d.grid(True, axis="x")

    # 6e: Joint RNA + native surface-protein DE (PSO vs Healthy)
    ax_e = axes[1, 1]
    if len(de):
        for mod_n, col_m, mk_m in (("RNA", "#56B4E9", "o"), ("Protein", "#D55E00", "^")):
            sub_e = de[de["modality"] == mod_n]
            ax_e.scatter(sub_e["lfc_mean"], sub_e["prob_de"], s=8 if mod_n == "RNA" else 14, c=col_m, marker=mk_m, alpha=0.65, label=mod_n)
        ax_e.axhline(0.95, color="#666666", ls="--", lw=0.6)
        ax_e.set_xlabel("Posterior LFC (PSO / Healthy)")
        ax_e.set_ylabel("P(|LFC| > 0.5)")
        ax_e.set_title("Joint RNA & protein disease DE")
        ax_e.legend(fontsize=4.6, loc="lower right")
        ax_e.grid(True)

    # 6f: Held-out PBMC-05 surgical query mapping
    ax_f = axes[1, 2]
    tiers = ["in_support", "moderate_shift", "severe_ood"]
    tier_cols = {"in_support": "#009E73", "moderate_shift": "#E69F00", "severe_ood": "#D55E00"}
    pcts = [100.0 * float((ood["support_tier"] == t).mean()) for t in tiers]
    x_f = np.arange(len(tiers))
    ax_f.bar(x_f, pcts, color=[tier_cols[t] for t in tiers], width=0.52)
    for xi, yi in zip(x_f, pcts, strict=True):
        ax_f.text(xi, yi + 1.8, f"{yi:.1f}%", ha="center", va="bottom", fontsize=4.8)
    ax_f.set_xticks(x_f)
    ax_f.set_xticklabels(["in_support", "moderate", "severe_ood"], fontsize=4.6)
    ax_f.set_ylim(0, 110)
    ax_f.set_ylabel("PBMC-05 query cells (%)")
    ax_f.set_title(f"Held-out PBMC-05: kNN label acc {audit['knn_celltype_accuracy']:.1%}\nmax reference drift {audit['max_ref_weight_drift']:.1e}", fontsize=6)
    ax_f.grid(True, axis="y")

    save_pub_figure(fig, "fig6")
    print("Rendered fig6.{png,pdf}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "ed2"):
        p = sub.add_parser(name)
        p.add_argument("--gpu", type=int, default=0)
    sub.add_parser("plot")
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.gpu)
    elif args.cmd == "ed2":
        cmd_ed2(args.gpu)
    elif args.cmd == "plot":
        cmd_plot()


if __name__ == "__main__":
    main()
