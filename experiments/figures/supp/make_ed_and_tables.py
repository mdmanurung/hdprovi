"""Phase 6: Generate Supplementary Tables S1-S5 and run final deliverable audit."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parents[1]
if str(FIG_DIR) not in sys.path:
    sys.path.insert(0, str(FIG_DIR))

from common.datasets import PREPARED_DIR, load_dataset  # noqa: E402
from common.style import CFG, OUT_PDF, OUT_PNG, OUT_TABLES  # noqa: E402


def _sha256_file(path: Path) -> str:
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_table_s1() -> pd.DataFrame:
    """Table S1: Dataset manifest with live SHA-256 digests and dimensions."""
    rows = []
    for ds_key, meta in CFG["datasets"].items():
        adata, _, isotypes, extra = load_dataset(ds_key, data_seed=301)
        if ds_key.startswith("sim_"):
            scen = ds_key.replace("sim_", "")
            h5_p = PREPARED_DIR / f"sim_{scen}_s301" / "adata.h5ad"
            amb_p = PREPARED_DIR / f"sim_{scen}_s301" / "ambient_pooled.pkl"
        elif ds_key == "mule":
            h5_p = Path(extra["h5_path"])
            amb_p = h5_p.parent / "ambient_profile.json"
        else:
            ds_dir = Path(extra["prepared_dir"])
            h5_p = ds_dir / "adata.h5ad"
            amb_p = ds_dir / ("ambient_per_lane.pkl" if (ds_dir / "ambient_per_lane.pkl").exists() else "ambient_pooled.pkl")

        sample_col = "donor" if "donor" in adata.obs.columns else "sample"
        donor_ids = adata.obs[sample_col].astype(str)
        if ds_key == "mule":
            donor_ids = donor_ids[adata.obs["sample"].astype(str) != "unstained"]
        n_prots = int(adata.obsm["protein"].shape[1]) if "protein" in adata.obsm else 0
        n_batches = int(adata.obs["batch"].nunique()) if "batch" in adata.obs.columns else 1
        rows.append(
            {
                "dataset": ds_key,
                "n_cells": int(adata.n_obs),
                "n_samples": int(adata.obs["sample"].nunique()) if "sample" in adata.obs.columns else 1,
                "n_donors": int(donor_ids.nunique()),
                "h5ad_path": str(h5_p),
                "ambient_path": str(amb_p),
                "n_batches": n_batches,
                "n_hvgs": int(adata.n_vars),
                "n_proteins": n_prots,
                "n_isotypes": int(len(isotypes)),
                "h5ad_sha256": _sha256_file(h5_p),
                "ambient_sha256": _sha256_file(amb_p),
                "ground_truth_role": str(meta.get("truth_role", "")),
                "figures": ",".join(meta.get("figures", [])),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_TABLES / "table_s1_datasets.tsv", sep="\t", index=False)
    return df


def build_table_s2() -> pd.DataFrame:
    """Table S2: Unified 5-seed (ddof=1) benchmark metrics & paired delta vs HDProVI."""
    rows = []

    def _add_block(df: pd.DataFrame, suite: str, group_cols: list[str], metric_cols: list[str], arm_col: str = "arm") -> None:
        if df.empty:
            return
        ref_arm = "HDProVI (ambient_isotype)"
        for keys, grp in df.groupby(group_cols, dropna=False):
            key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,), strict=True))
            arm_val = str(key_dict.get(arm_col, ""))
            ds_cols = [c for c in group_cols if c != arm_col]
            for m in metric_cols:
                vals = grp[m].dropna().to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                delta_mean = np.nan
                n_seed_vals = grp.loc[grp[m].notna(), "seed"].nunique() if "seed" in grp.columns else len(vals)
                if arm_val and arm_val != ref_arm and "seed" in df.columns:
                    mask_ref = df[arm_col] == ref_arm
                    for dc in ds_cols:
                        mask_ref = mask_ref & (df[dc] == key_dict[dc])
                    ref_df = df.loc[mask_ref, ["seed", m]].dropna()
                    cur_df = grp[["seed", m]].dropna()
                    merged = cur_df.merge(ref_df, on="seed", suffixes=("_cur", "_ref"))
                    if n_seed_vals == 1 and len(ref_df):
                        # a deterministic arm has one fit: compare it with HDProVI's mean over every seed, not over the one matching seed
                        delta_mean = float(vals.mean() - ref_df[m].mean())
                    elif len(merged):
                        delta_mean = float((merged[f"{m}_cur"] - merged[f"{m}_ref"]).mean())
                rows.append(
                    {
                        "suite": suite,
                        **key_dict,
                        "metric": m,
                        "n_seeds": int(len(vals)),
                        "mean": float(np.mean(vals)),
                        "sd_ddof1": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                        "paired_delta_vs_hdprovi": delta_mean,
                    }
                )

    f2 = pd.read_csv(OUT_TABLES / "fig2_summary.tsv", sep="\t")
    _add_block(f2, "Fig2_Denoising", ["dataset", "arm"], ["removal", "positive_score", "lineage_auroc", "pos_rank_rho", "n_dead", "n_flat"])

    f2c = pd.read_csv(OUT_TABLES / "fig2_coexpression.tsv", sep="\t")
    _add_block(f2c, "Fig2_Coexpression", ["dataset", "pair", "role", "arm"], ["fdp_tpr95", "dp_ge1", "dp_ge3", "off_lineage_coexp_rho"])

    f3l = pd.read_csv(OUT_TABLES / "fig3_latent_metrics.tsv", sep="\t")
    _add_block(f3l, "Fig3_Latent", ["dataset", "arm"], ["scib_bio", "scib_batch", "capture_mixing"])

    f3s = pd.read_csv(OUT_TABLES / "fig3_protein_subsets.tsv", sep="\t")
    _add_block(f3s, "Fig3_ProteinSubsets", ["dataset", "subset", "arm"], ["knn_purity", "silhouette"])

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TABLES / "table_s2_benchmark_5seed.tsv", sep="\t", index=False)
    return df


def build_table_s3() -> pd.DataFrame:
    """Table S3: capability matrix for the methods benchmarked here, from each package's documented API."""
    capabilities = [
        ("Joint RNA + ADT generative model", "Yes", "Yes", "No (RNA only)", "No (ADT only)", "No (ADT only)"),
        ("Sample-aware latent (donor effect z)", "Yes", "No", "Yes", "No", "No"),
        ("Uses an empty-droplet ambient profile", "Yes (ambient, ambient_isotype)", "No", "No", "Yes", "Yes"),
        ("Runs without empty droplets or isotype controls", "Partial (totalvi mode)", "Yes", "Yes", "Partial (cell-derived background)", "No"),
        ("Isotype-anchored nonspecific term", "Yes", "No", "No", "Yes", "No"),
        ("Ambient burden per capture run", "Yes (one model)", "No", "No", "Per run (separate fits)", "Per run (separate fits)"),
        ("Posterior of native count given the observed count", "Yes", "Partial (prior-only readout)", "No", "No", "Yes"),
        ("Per-sample antibody panels (partial panels)", "Yes (MuData mask)", "Yes (per batch)", "No", "No", "No"),
        ("Counterfactual differential expression across donors", "Yes (single contrast)", "No", "Yes", "No", "No"),
        ("Multi-covariate GLM differential expression", "No (export pseudobulk)", "No", "Yes", "No", "No"),
        ("Sample divergence, MDS and PERMANOVA", "Yes", "No", "Partial", "No", "No"),
        ("Reference mapping of new data", "Yes (scArches-style)", "Yes (scArches)", "Not assessed", "No", "No"),
        ("Executable diagnostic report", "Yes", "No", "No", "No", "No"),
        ("Training memory stays small as cells grow", "Partial (GPU-resident cache)", "Yes", "Yes", "Yes (CPU)", "Yes"),
    ]
    cols = ["Capability", "HDProVI_v2", "totalVI", "MrVI", "dsb", "scAR"]
    df = pd.DataFrame(capabilities, columns=cols)
    df["basis"] = "package documentation and source; not re-tested here except the timing and memory rows (Fig. 3d, ED Fig. 6)"
    df.to_csv(OUT_TABLES / "table_s3_capability_matrix.tsv", sep="\t", index=False)
    return df


def build_table_s4() -> pd.DataFrame:
    """Table S4: Unified Mulè PBMC aging DA + sex DE results."""
    da = pd.read_csv(OUT_TABLES / "fig4_aging_da.tsv", sep="\t")
    da_out = da.copy()
    da_out.insert(0, "analysis", "aging_DA_old_vs_young")

    de = pd.read_csv(OUT_TABLES / "fig4_sex_de.tsv", sep="\t")
    sex_genes = {"XIST", "RPS4Y1", "DDX3Y", "UTY"}
    col_f = "feature" if "feature" in de.columns else "gene"
    keep = de[col_f].isin(sex_genes) | de["is_de_fdr"].astype(bool)
    de_sub = de.loc[keep].copy()
    de_sub.insert(0, "analysis", "sex_DE_CD4_T")
    out = pd.concat([da_out, de_sub], ignore_index=True)
    out.to_csv(OUT_TABLES / "table_s4_mule_cohort.tsv", sep="\t", index=False)
    return out


def build_table_s5() -> pd.DataFrame:
    """Table S5: Unified GSE194315 15-lane QC, PSO vs Healthy DA, and joint DE."""
    lqc = pd.read_csv(OUT_TABLES / "fig6_lane_qc.tsv", sep="\t")
    lqc.insert(0, "section", "lane_qc")

    da = pd.read_csv(OUT_TABLES / "fig6_pso_vs_healthy_da.tsv", sep="\t")
    da.insert(0, "section", "pso_vs_healthy_da")

    de = pd.read_csv(OUT_TABLES / "fig6_pso_vs_healthy_de.tsv", sep="\t")
    top_de = de.sort_values("prob_de", ascending=False, kind="stable").head(250).copy() if "prob_de" in de.columns else de.head(250).copy()
    top_de.insert(0, "section", "pso_vs_healthy_de_top250")

    out = pd.concat([lqc, da, top_de], ignore_index=True)
    out.to_csv(OUT_TABLES / "table_s5_gse194315_clinical.tsv", sep="\t", index=False)
    return out


def audit_deliverables() -> None:
    """Verify that all expected figure and supplementary table outputs exist."""
    expected_figs = [f"fig{i}" for i in range(1, 7)] + [f"ed_fig{i}" for i in range(1, 9)]
    missing = []
    for name in expected_figs:
        png = OUT_PNG / f"{name}.png"
        pdf = OUT_PDF / f"{name}.pdf"
        if not png.exists() or png.stat().st_size == 0:
            missing.append(str(png))
        if not pdf.exists() or pdf.stat().st_size == 0:
            missing.append(str(pdf))

    expected_tabs = [
        "table_s1_datasets.tsv",
        "table_s2_benchmark_5seed.tsv",
        "table_s3_capability_matrix.tsv",
        "table_s4_mule_cohort.tsv",
        "table_s5_gse194315_clinical.tsv",
    ]
    for tab in expected_tabs:
        p = OUT_TABLES / tab
        if not p.exists() or p.stat().st_size == 0:
            missing.append(str(p))

    if missing:
        raise FileNotFoundError(f"Missing deliverables: {missing}")
    print(f"AUDIT PASSED: all {len(expected_figs)} PNG/PDF figures and {len(expected_tabs)} Supplementary Tables verified.", flush=True)


def main() -> None:
    """CLI entry point for generating Supplementary Tables S1-S5 and auditing deliverables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        s1 = build_table_s1()
        s2 = build_table_s2()
        s3 = build_table_s3()
        s4 = build_table_s4()
        s5 = build_table_s5()
        print(f"Built S1({len(s1)}), S2({len(s2)}), S3({len(s3)}), S4({len(s4)}), S5({len(s5)})", flush=True)
    audit_deliverables()


if __name__ == "__main__":
    main()
