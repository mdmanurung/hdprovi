"""Build standalone publication Supplemental Tables S1-S9 (strictly sequential by first citation) under manuscript/tables/."""

from __future__ import annotations

import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

REPO = Path("/exports/para-lipg-hpc/mdmanurung/hdprovi")
FIG_TABLES = REPO / "experiments" / "figures" / "output" / "tables"
DRVI_PREP = REPO / "experiments" / "2026-12-31-drvi-mofaflex-bench" / "data" / "prepared"
DRVI_RES = REPO / "experiments" / "2026-12-31-drvi-mofaflex-bench" / "results"
WTD_SRC = REPO / "experiments" / "2026-12-28-rna-denoising-program" / "tables" / "track2_gene_scaling_summary.tsv"
OUT = REPO / "manuscript" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_s1() -> pd.DataFrame:
    base = pd.read_csv(FIG_TABLES / "table_s1_datasets.tsv", sep="\t")
    accessions = {
        "sim_realistic": "Simulated (common/simulate.py, seed=301)",
        "sim_stress": "Simulated (common/simulate.py, seed=301)",
        "mule": "NIH Figshare: 10.35092/yhjc.c.4753772 (Kotliarov et al., 2020; Mulè et al., 2022)",
        "pdc101": "GEO: GSE229791 / PRJNA955827 (Caron et al., 2025)",
        "malt": "10x Genomics public dataset: malt_10k_protein_v3",
        "tenx_3p_v3": "10x Genomics public dataset: 5k_pbmc_protein_v3_nextgem",
        "pbmc5p": "10x Genomics public dataset: sc5p_v2_hs_PBMC_10k",
        "pbmc3p31": "10x Genomics public dataset: vdj_v1_hs_pbmc3",
        "gse328561_holdout": "GEO: GSE328561 (Iyer, De Armas & Pahwa, TARA cohort)",
        "gse194315_spA": "GEO: GSE194315 (Liu et al., 2022)",
        "arm1_sim": "Simulated (sim_programs.py, seed=2031)",
        "arm2_sln": "Zenodo: 10.5281/zenodo.12725699 (SLN111 + SLN208; Gayoso et al., 2021)",
        "arm5_bmmc": "GEO: GSE194122 (NeurIPS 2021 OpenProblems BMMC; Luecken et al., 2021)",
    }
    # Synchronized sequential S1-S9 figure cross-references (replacing legacy ed1-ed9 tags)
    fig_refs = {
        "sim_realistic": "fig2,fig3,fig4,S3,S4,S5,S8",
        "sim_stress": "fig2,fig3,S3,S4,S5",
        "mule": "fig2,fig3,fig4,fig5,fig7,S1,S2,S3,S4,S5,S6,S7,S8",
        "pdc101": "fig2,fig3,S3,S4",
        "malt": "fig2,fig5,S1,S2,S3",
        "tenx_3p_v3": "fig5,S1,S3",
        "pbmc5p": "fig5",
        "pbmc3p31": "fig5",
        "gse328561_holdout": "fig3,fig7",
        "gse194315_spA": "fig6,fig7,S2",
        "arm1_sim": "fig7,S9",
        "arm2_sln": "fig7,S9",
        "arm5_bmmc": "fig7",
    }

    extra_specs = [
        (
            "arm1_sim",
            DRVI_PREP / "arm1_sim" / "adata.h5ad",
            "Planted 8-program CITE-seq truth (4 lineage, continuous, condition, single-donor P7_d1, hidden lane artifact A_lane)",
        ),
        (
            "arm2_sln",
            DRVI_PREP / "arm2_sln" / "adata.h5ad",
            "Mouse spleen and lymph node CITE-seq for multimodal gene-program discovery and ultra-rare lineage ablations (25-82 cells)",
        ),
        (
            "arm5_bmmc",
            DRVI_PREP / "arm5_bmmc" / "adata.h5ad",
            "Multi-site human bone marrow CITE-seq (12 batches, 4 sites; 30,000 stratified cells) for cross-batch program benchmarking",
        ),
    ]
    extra_rows = []
    for ds_key, h5p, role in extra_specs:
        if ds_key in set(base["dataset"].astype(str)):
            continue
        adata = ad.read_h5ad(h5p)
        prot = adata.obsm["protein"] if "protein" in adata.obsm else None
        p_cols = list(prot.columns) if prot is not None else []
        n_iso = sum(1 for c in p_cols if "isotype" in str(c).lower() or "iso" in str(c).lower() or "ctrl" in str(c).lower())
        donor_col = "donor" if "donor" in adata.obs.columns else "sample"
        extra_rows.append(
            {
                "dataset": ds_key,
                "n_cells": int(adata.n_obs),
                "n_samples": int(adata.obs["sample"].nunique()) if "sample" in adata.obs.columns else 1,
                "n_donors": int(adata.obs[donor_col].nunique()) if donor_col in adata.obs.columns else 1,
                "h5ad_path": str(h5p.relative_to(REPO)),
                "ambient_path": "none (totalvi mode; no raw empty droplets)",
                "n_batches": int(adata.obs["batch"].nunique()) if "batch" in adata.obs.columns else 1,
                "n_hvgs": int(adata.n_vars),
                "n_proteins": int(len(p_cols)),
                "n_isotypes": int(n_iso),
                "h5ad_sha256": _sha256(h5p),
                "ambient_sha256": "n/a",
                "ground_truth_role": role,
                "figures": fig_refs[ds_key],
                "accession_or_source": accessions[ds_key],
            }
        )
    out = pd.concat([base, pd.DataFrame(extra_rows)], ignore_index=True)
    out["accession_or_source"] = out["dataset"].map(accessions).fillna(out.get("accession_or_source", ""))
    out["figures"] = out["dataset"].map(fig_refs).fillna(out["figures"])
    assert len(out) == 13, f"Expected 13 unique datasets, got {len(out)}"
    assert int(out["n_cells"].sum()) == 381475, f"Expected 381,475 unique cells, got {int(out['n_cells'].sum())}"
    out.to_csv(OUT / "table_s1_datasets.tsv", sep="\t", index=False)
    out.to_csv(FIG_TABLES / "table_s1_datasets.tsv", sep="\t", index=False)
    return out


def build_s2() -> pd.DataFrame:
    df = pd.read_csv(FIG_TABLES / "table_s2_benchmark_5seed.tsv", sep="\t")
    mask_sub = (df["suite"] == "Fig3_ProteinSubsets") & (df["dataset"].isna() | (df["dataset"].astype(str) == ""))
    df.loc[mask_sub, "dataset"] = "mule"
    df.loc[df["n_seeds"] <= 1, "sd_ddof1"] = np.nan
    df.to_csv(OUT / "table_s2_benchmark_5seed.tsv", sep="\t", index=False)
    df.to_csv(FIG_TABLES / "table_s2_benchmark_5seed.tsv", sep="\t", index=False)

    params = [
        ("protein_noise_model", "ambient_isotype", "Default", "Additive empty-droplet ambient + isotype nonspecific + native signal (Figs. 1-2)"),
        ("n_latent_u / n_latent / n_latent_sample", "10 / 30 / 16", "Default", "Two-level hierarchical cell-state (u) and sample-residual (z) dimensions (Fig. 3)"),
        ("u_prior", "mog (20 components)", "Default", "20-component mixture of Gaussians prior on u (Fig. S5)"),
        ("use_layer_norm / use_batch_norm", "both / none", "Locked", "Prevents minibatch donor leakage into shared cell-state u"),
        ("protein_dropout_rate", "0.15", "Locked", "25.0% tighter RNA-only vs CITE-seq u alignment (Fig. 5B; Fig. S5)"),
        ("fore_scale_min_margin", "0.3", "Locked", "Enforces f_cp >= 1.3 foreground separation above background (A+N)"),
        ("n_nuisance / nuisance_ortho_reg", "1 / 1e-2 (if >1)", "Default / Locked", "Per-cell isotype-anchored nonspecific factor (Fig. S2)"),
        ("background_mixing_reg", "1e-3", "Default", "Mild penalty nudging background mixing logits; skipped on unstained_key"),
        ("scale_global_priors_by_n_obs", "True", "Locked", "Keeps batch efficiency and protein hyperpriors O(1) across cohort sizes"),
        ("outlier_bg_prob", "0.01", "Default", "Symmetric 1% heavy-tailed NB outlier mixture preventing aggregate tail inversion"),
        ("max_epochs / n_epochs_kl_warmup / lr", "150 / 100 / 2e-3", "Default", "Linear KL warmup; early stopping gated until warmup completion"),
        ("device_cache", "True", "Default", "GPU-resident training tensor cache; set False for host streaming on small VRAM GPUs"),
        ("differential_abundance_test method / norm", "qlf_nb / tmm", "Default (v4.2.0)", "Covariate-adjusted QLF-NB GLM with pooled TMM library sizes (Fig. 4B, Tables S6-S7)"),
        ("differential_expression test", "is_de_eb (limma::treat)", "Default (v4.2.0)", "Composite-null EB moderated t-test (H0: |LFC| <= delta; Fig. 4D-E, Fig. S8)"),
        ("model_status diagnostics", "Two-tier WARN / FAIL", "Default (v4.2.0)", "WARN for <25% isolated switched-off markers; FAIL for global/latent/ambient/isotype/PPC failures"),
        ("decoder_mode='drvi' consensus", "min-energy count-damped KO", "Opt-in (v4.2.0)", "Exact chunked full-dataset matching + disjoint-seed complete-linkage consensus (Fig. 7, Fig. S9, Table S9)"),
    ]
    df_p = pd.DataFrame(params, columns=["parameter", "value", "status", "rationale_and_evidence"])
    df_p.to_csv(OUT / "table_s2b_v42_defaults_and_provenance.tsv", sep="\t", index=False)
    df_p.to_csv(FIG_TABLES / "table_s2b_v42_defaults_and_provenance.tsv", sep="\t", index=False)
    return df


def build_s3() -> pd.DataFrame:
    rows = [
        ("Joint RNA + ADT generative model", "Yes", "Yes", "No (RNA)", "No (ADT)", "No (ADT)", "Partial (CellBender)", "Partial (MOFA-FLEX/Mowgli)"),
        ("Sample-aware two-level hierarchy (u -> z)", "Yes", "No", "Yes", "No", "No", "No", "No"),
        ("Empty-droplet ambient anchoring", "Yes (per-lane/batch)", "No", "No", "Yes", "Yes", "Yes (CellBender/DecontPro)", "No"),
        ("Isotype-anchored nonspecific factor", "Yes", "No", "No", "Yes", "No", "No", "No"),
        ("Count-conditioned Gamma-Poisson posterior", "Yes (native_posterior)", "Prior-only", "No", "No", "Yes", "Yes (CellBender/scPDA)", "No"),
        ("Conformal per-protein count intervals", "Yes", "No", "No", "No", "No", "No", "No"),
        ("Post-fit sparse whole-transcriptome decoder", "Yes (frozen z, O(nnz))", "No", "No", "No", "No", "No", "No"),
        ("Native MuData partial-panel & RNA-only step-down", "Yes (M_sp mask)", "Per-batch", "No", "No", "No", "No", "Partial (MOFA-FLEX)"),
        ("Surgical query mapping + OOD support tiers", "Yes (ArchesMixin)", "Yes (scArches)", "Not assessed", "No", "No", "No", "No"),
        ("Donor-level QLF-NB + TMM DA & GloScope divergence", "Yes", "No", "Partial", "No", "No", "No", "No"),
        ("Exploratory counterfactual EB-t DE + raw pseudobulk export", "Yes", "No", "Partial (DE)", "No", "No", "No", "No"),
        ("Executable two-tier diagnostics (WARN/FAIL)", "Yes", "No", "No", "No", "No", "No", "No"),
        ("Opt-in multimodal split-additive gene programs (consensus)", "Yes (DRVI consensus)", "No", "No", "No", "No", "No", "Yes (primary task)"),
        ("Low GPU VRAM under host streaming", "Yes (device_cache=False)", "Yes", "Yes", "Yes (CPU)", "Yes", "Yes", "Varies"),
    ]
    cols = [
        "Capability",
        "HDProVI_v4.2.0",
        "totalVI",
        "MrVI",
        "dsb",
        "scAR",
        "CellBender_DecontPro_scPDA",
        "MOFA_FLEX_SPECTRA_cNMF_Mowgli",
    ]
    df = pd.DataFrame(rows, columns=cols)
    df["basis"] = "Package API, source code, and empirical benchmarks in Figures 2-7 and S1-S9"
    df.to_csv(OUT / "table_s3_capability_matrix.tsv", sep="\t", index=False)
    df.to_csv(FIG_TABLES / "table_s3_capability_matrix.tsv", sep="\t", index=False)
    return df


def build_s4_conformal() -> pd.DataFrame:
    src = OUT / "table_s4_conformal_calibration.tsv"
    if not src.exists():
        src = OUT / "table_s6_conformal_calibration.tsv"
    if not src.exists():
        src = FIG_TABLES / "table_s6_conformal_calibration.tsv"
    df = pd.read_csv(src, sep="\t")
    df.to_csv(OUT / "table_s4_conformal_calibration.tsv", sep="\t", index=False)
    df.to_csv(FIG_TABLES / "table_s4_conformal_calibration.tsv", sep="\t", index=False)
    return df


def build_s5_wtd() -> pd.DataFrame:
    df = pd.read_csv(WTD_SRC, sep="\t")
    raw_src = WTD_SRC.with_name("track2_gene_scaling.tsv")
    if raw_src.exists() and "seed" in df.columns:
        raw_df = pd.read_csv(raw_src, sep="\t")
        n_seeds = raw_df.groupby(["dataset", "arm"])["seed"].nunique()
        df["n_seeds"] = [int(n_seeds.get((r["dataset"], r["arm"]), 1)) for _, r in df.iterrows()]
        cols = [c for c in df.columns if c != "seed" and c != "n_seeds"]
        idx = cols.index("prot_weight") + 1 if "prot_weight" in cols else 3
        cols.insert(idx, "n_seeds")
        df = df[cols]
    df.to_csv(OUT / "table_s5_wtd_gene_scaling.tsv", sep="\t", index=False)
    df.to_csv(FIG_TABLES / "table_s5_wtd_gene_scaling.tsv", sep="\t", index=False)
    return df


def build_s6_mule() -> pd.DataFrame:
    parts = []
    # Verified Mulè PERMANOVA sensitivity (20-donor unblocked, 19-donor unblocked, 19-donor batch-stratified)
    perm_df = pd.DataFrame(
        [
            {
                "analysis": "permanova_20_donors_unblocked",
                "statistic_used": "F",
                "F": 2.4563122457601243,
                "wd_star": 2.4563122457601305,
                "R2": 0.12007600471923924,
                "pvalue": 0.002,
                "permdisp_F": 2.7738370254718867,
                "permdisp_pvalue": 0.13,
                "n_donors": 20,
                "design": "unblocked",
            },
            {
                "analysis": "permanova_19_donors_unblocked_excl_d209",
                "statistic_used": "Wd_star",
                "F": 2.502827087700108,
                "wd_star": 2.566712090443223,
                "R2": 0.12833150170718435,
                "pvalue": 0.005,
                "permdisp_F": 6.292155007618351,
                "permdisp_pvalue": 0.02,
                "n_donors": 19,
                "design": "unblocked",
            },
            {
                "analysis": "permanova_19_donors_batch_stratified_excl_d209",
                "statistic_used": "Wd_star",
                "F": 2.502827087700108,
                "wd_star": 2.566712090443223,
                "R2": 0.12833150170718435,
                "pvalue": 0.003,
                "permdisp_F": 6.292155007618351,
                "permdisp_pvalue": 0.02,
                "n_donors": 19,
                "design": "stratified_by_batch",
            },
        ]
    )
    perm_df.to_csv(FIG_TABLES / "fig4_permanova_sensitivity.tsv", sep="\t", index=False)
    parts.append(perm_df)

    for fname, tag in (
        ("fig4_aging_da.tsv", "aging_DA_continuous_age_qlf_nb_sex_batch"),
        ("fig4_aging_da_binary_qlf.tsv", "aging_DA_binary_age_group_qlf_nb_sex_batch"),
        ("fig4_sex_da_negctrl_qlf.tsv", "sex_DA_negctrl_qlf_nb_age_batch"),
        ("fig4_aging_da_v41_knn.tsv", "aging_DA_v41_legacy_knn_permutation"),
    ):
        p = FIG_TABLES / fname
        if p.exists():
            d = pd.read_csv(p, sep="\t")
            d.insert(0, "analysis", tag)
            parts.append(d)
    de = pd.read_csv(FIG_TABLES / "fig4_sex_de.tsv", sep="\t")
    col_f = "feature" if "feature" in de.columns else de.columns[0]
    sex_genes = {"XIST", "RPS4Y1", "DDX3Y", "UTY", "EIF1AY", "TTTY15", "KDM5D", "USP9Y", "RPS4X"}
    keep = de[col_f].isin(sex_genes) | de["is_de_eb"].astype(bool) | de["is_de_fdr"].astype(bool)
    de_sub = de.loc[keep].copy()
    de_sub.insert(0, "analysis", "sex_DE_CD4_T")
    parts.append(de_sub)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT / "table_s6_mule_cohort.tsv", sep="\t", index=False)
    out.to_csv(FIG_TABLES / "table_s6_mule_cohort.tsv", sep="\t", index=False)
    return out


def build_s7_imbalance() -> pd.DataFrame:
    src = OUT / "table_s7_qlf_nb_imbalance.tsv"
    if not src.exists():
        src = OUT / "table_s8_qlf_nb_imbalance.tsv"
    if not src.exists():
        src = FIG_TABLES / "table_s8_qlf_nb_imbalance.tsv"
    df = pd.read_csv(src, sep="\t")
    df.to_csv(OUT / "table_s7_qlf_nb_imbalance.tsv", sep="\t", index=False)
    df.to_csv(FIG_TABLES / "table_s7_qlf_nb_imbalance.tsv", sep="\t", index=False)
    return df


def build_s8_gse194315() -> pd.DataFrame:
    parts = []
    lqc = pd.read_csv(FIG_TABLES / "fig6_lane_qc.tsv", sep="\t")
    lqc.insert(0, "section", "lane_qc")
    parts.append(lqc)

    da = pd.read_csv(FIG_TABLES / "fig6_pso_vs_healthy_da.tsv", sep="\t")
    da.insert(0, "section", "pso_vs_healthy_da_qlf_nb_tmm")
    parts.append(da)

    if (FIG_TABLES / "fig6_pso_vs_healthy_da_v41_knn.tsv").exists():
        da_old = pd.read_csv(FIG_TABLES / "fig6_pso_vs_healthy_da_v41_knn.tsv", sep="\t")
        da_old.insert(0, "section", "pso_vs_healthy_da_v41_knn_legacy")
        parts.append(da_old)

    if (FIG_TABLES / "fig6_internal_positive_controls.tsv").exists():
        pc = pd.read_csv(FIG_TABLES / "fig6_internal_positive_controls.tsv", sep="\t")
        pc.insert(0, "section", "internal_positive_controls")
        parts.append(pc)

    de = pd.read_csv(FIG_TABLES / "fig6_pso_vs_healthy_de.tsv", sep="\t")
    top_de = de.sort_values("prob_de", ascending=False, kind="stable").head(250).copy()
    top_de.insert(0, "section", "pso_vs_healthy_de_top250")
    parts.append(top_de)

    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT / "table_s8_gse194315_clinical.tsv", sep="\t", index=False)
    out.to_csv(FIG_TABLES / "table_s8_gse194315_clinical.tsv", sep="\t", index=False)
    return out


def build_s9_drvi() -> pd.DataFrame:
    parts = []
    a1 = pd.read_csv(DRVI_RES / "cross_dataset_arm1.tsv", sep="\t")
    a1.insert(0, "section", "arm1_sim_planted_truth")
    parts.append(a1)

    rp = pd.read_csv(DRVI_RES / "cross_dataset_real_per_arm.tsv", sep="\t")
    rp.insert(0, "section", "real_5cohorts_and_paired_ambient_isotype_per_arm")
    parts.append(rp)

    rm = pd.read_csv(DRVI_RES / "cross_dataset_real_means.tsv", sep="\t")
    rm.insert(0, "section", "real_cohorts_macro_means")
    parts.append(rm)

    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT / "table_s9_drvi_gene_programs.tsv", sep="\t", index=False)
    out.to_csv(FIG_TABLES / "table_s9_drvi_gene_programs.tsv", sep="\t", index=False)
    return out


def main() -> None:
    s1 = build_s1()
    s2 = build_s2()
    s3 = build_s3()
    s4 = build_s4_conformal()
    s5 = build_s5_wtd()
    s6 = build_s6_mule()
    s7 = build_s7_imbalance()
    s8 = build_s8_gse194315()
    s9 = build_s9_drvi()

    # Clean up superseded pre-renumbering filenames under manuscript/tables/
    obsolete = [
        "table_s4_mule_cohort.tsv",
        "table_s5_gse194315_clinical.tsv",
        "table_s6_conformal_calibration.tsv",
        "table_s7_wtd_gene_scaling.tsv",
        "table_s8_qlf_nb_imbalance.tsv",
    ]
    for fn in obsolete:
        p = OUT / fn
        if p.exists():
            p.unlink()

    print(
        f"Built sequential Supplemental Tables S1-S9 in {OUT}:\n"
        f"  S1 datasets: {len(s1)} rows ({int(s1['n_cells'].sum()):,} unique cells)\n"
        f"  S2 5-seed benchmarks: {len(s2)} rows (+ S2b defaults)\n"
        f"  S3 capability matrix: {len(s3)} rows\n"
        f"  S4 conformal calibration (in-sample + 5-fold OOS CV): {len(s4)} rows\n"
        f"  S5 WTD gene scaling: {len(s5)} rows\n"
        f"  S6 Mulè cohort (DA + stratified PERMANOVA + sex DE): {len(s6)} rows\n"
        f"  S7 QLF-NB 10x imbalance null calibration: {len(s7)} rows\n"
        f"  S8 GSE194315 clinical (16-lane QC + DA + 12-row pos controls + DE): {len(s8)} rows\n"
        f"  S9 DRVI 6-dataset + paired ambient_isotype benchmark: {len(s9)} rows",
        flush=True,
    )


if __name__ == "__main__":
    main()
