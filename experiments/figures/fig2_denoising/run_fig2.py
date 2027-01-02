"""Phase 1 benchmark runner, scorer, and figure renderer for Main Fig. 2 & ED Figs. 1, 2, 7."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hdprovi_figs")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA

from common.datasets import ARCHIVE_BENCH, load_dataset
from common.metrics import (
    RNA_CONTRASTS,
    RNA_GROUPS,
    SORTED_CONTRASTS,
    cd4_cd8_boundary_stratification,
    clr_transform,
    count_dual_positive_rate,
    dead_proteins,
    detection_rate,
    fdp_at_tpr95,
    flat_proteins,
    gated_dual_positive_rate,
    lineage_auroc,
    marker_masks,
    off_lineage_coexp_rho,
    removal,
    resolve_protein_col,
    within_lineage_pos_rho,
    within_lineage_truth_rho,
)
from common.runners import (
    fit_dir,
    has_cached_fit,
    load_cached_matrix,
    run_dsb_arm,
    run_hdprovi_arm,
    run_scar_arm,
    run_totalvi_arm,
)
from common.style import (
    CFG,
    DOUBLE_COL_IN,
    OUT_TABLES,
    PALETTE,
    SEEDS,
    add_panel_label,
    apply_nature_style,
    save_pub_figure,
)
from hdprovi.preprocessing import estimate_adt_ambient

CORE_DATASETS = ["sim_realistic", "sim_stress", "mule", "pdc101", "malt"]
CORE_ARMS = ["hdprovi_ambient_isotype", "hdprovi_ambient", "hdprovi_totalvi", "totalvi_scvitools"]
HELD_OUT_ISO = "RatIgG2bkIsotype_PROT"

ARM_LABELS = {
    "hdprovi_ambient_isotype": "HDProVI (ambient_isotype)",
    "hdprovi_ambient": "HDProVI (ambient)",
    "hdprovi_totalvi": "HDProVI (totalvi)",
    "hdprovi_totalvi_nodrop": "HDProVI (totalvi, p_drop=0)",
    "hdprovi_ambient_isotype_unanchored": "HDProVI (unanchored burden)",
    "totalvi_scvitools": "totalVI",
    "totalvi_subtracted": "totalVI (subtracted)",
    "scar": "scAR",
    "dsb": "dsb",
    "raw": "Raw / CLR",
}


def _build_fit_jobs() -> list[tuple[str, str, int, dict]]:
    jobs: list[tuple[str, str, int, dict]] = []
    for ds in CORE_DATASETS:
        for seed in SEEDS:
            for arm in CORE_ARMS:
                jobs.append((arm, ds, seed, {}))
    # ED7 ablation: totalvi without modality dropout on pdc101 and mule
    for ds in ("pdc101", "mule"):
        for seed in SEEDS:
            jobs.append(("hdprovi_totalvi_nodrop", ds, seed, {"init_overrides": {"protein_dropout_rate": 0.0}}))
    # Fig 2c: Blind held-out isotype on mule (5 seeds)
    for seed in SEEDS:
        jobs.append(("hdprovi_ambient_isotype_ho", "mule", seed, {"heldout_isotype": HELD_OUT_ISO}))
    # ED1: unanchored burden prior (droplet_counts=None) on mule (5 seeds)
    for seed in SEEDS:
        jobs.append(("hdprovi_ambient_isotype_unanchored", "mule", seed, {"unanchored_burden": True}))
    # ED2: nonspecific_nonnegative x nonspecific_isotype_reg grid on mule & malt (seeds 20261107..20261109)
    for ds in ("mule", "malt"):
        for reg in (0.0, 0.05, 0.2, 1.0):
            arm_name = f"hdprovi_nonneg_reg{reg}"
            for seed in SEEDS[:3]:
                jobs.append((arm_name, ds, seed, {"init_overrides": {"nonspecific_nonnegative": True, "nonspecific_isotype_reg": reg}}))
    return jobs


def cmd_fit(gpu: int, shard: int, n_shards: int = 2) -> None:
    jobs = _build_fit_jobs()
    my_jobs = [j for idx, j in enumerate(jobs) if idx % n_shards == shard]
    print(f"[fit] GPU={gpu} shard={shard}/{n_shards}: {len(my_jobs)} jobs (total {len(jobs)})", flush=True)
    for arm, ds, seed, extra_kw in my_jobs:
        if arm == "totalvi_scvitools":
            run_totalvi_arm(ds, seed, gpu=gpu)
        else:
            run_hdprovi_arm(arm, ds, seed, gpu=gpu, **extra_kw)


def cmd_baselines(gpu: int) -> None:
    for ds in CORE_DATASETS:
        run_dsb_arm(ds)
        for seed in SEEDS:
            run_scar_arm(ds, seed, gpu=gpu)


def _lineage_masks_for_dataset(ds: str, adata, proteins: list[str], extra: dict | None = None):
    if ds.startswith("sim_"):
        if extra is None:
            _, _, _, extra = load_dataset(ds, data_seed=301)
        native_df = extra["truth"]["native"].loc[adata.obs_names, proteins]
        pos_df = native_df > 0.0
        neg_df = native_df == 0.0
        return pos_df, neg_df, neg_df
    if ds == "pdc101":
        grp = adata.obs["lineage"].astype(str)
        pos_df, neg_df = marker_masks(proteins, grp, SORTED_CONTRASTS)
        return pos_df, neg_df, neg_df
    if ds == "mule":
        unstained = (adata.obs["sample"].astype(str) == "unstained").to_numpy()
        grp = adata.obs["celltypist"].astype(str).map(RNA_GROUPS).where(~unstained)
        pos_df, neg_df = marker_masks(proteins, grp, RNA_CONTRASTS)
        rem_df = pd.DataFrame({p: unstained for p in pos_df.columns}, index=adata.obs_names)
        return pos_df, neg_df, rem_df
    grp = adata.obs["celltypist"].astype(str).map(RNA_GROUPS)
    pos_df, neg_df = marker_masks(proteins, grp, RNA_CONTRASTS)
    return pos_df, neg_df, neg_df


def _sim_coexp_pair_specs(adata, proteins: list[str], extra: dict):
    nat_rate = np.asarray(extra["truth"]["native"], dtype=np.float64)
    col_names = list(adata.obsm["protein"].columns)
    p_idx = [col_names.index(p) for p in proteins]
    nr = nat_rate[:, p_idx]
    pos_mats = nr > 1.0
    excl_pairs = []
    coexp_pairs = []
    used: set[int] = set()  # each protein sits in at most one pair, so the pairs are independent
    for i in range(len(proteins)):
        if pos_mats[:, i].sum() < 150 or i in used:
            continue
        for j in range(i + 1, len(proteins)):
            if pos_mats[:, j].sum() < 150 or j in used:
                continue
            both = int((pos_mats[:, i] & pos_mats[:, j]).sum())
            if both == 0 and len(excl_pairs) < 4:
                used.update((i, j))
                excl_pairs.append((proteins[i], proteins[j], pos_mats[:, i], pos_mats[:, j], np.ones(len(nr), dtype=bool), "exclusive"))
            elif both >= 150 and len(coexp_pairs) < 2:
                used.update((i, j))
                coexp_pairs.append((proteins[i], proteins[j], pos_mats[:, i], pos_mats[:, j], pos_mats[:, i] & pos_mats[:, j], "positive_control"))
    return excl_pairs + coexp_pairs


def _score_empty_profile_sensitivity() -> list[dict]:
    rows: list[dict] = []
    raw_10x = ARCHIVE_BENCH / "raw_10x"
    prefixes = {
        "malt": "malt_10k_protein_v3",
        "tenx_3p_v3": "5k_pbmc_protein_v3_nextgem",
    }
    for ds, pref in prefixes.items():
        filt_h5 = raw_10x / f"{pref}_filtered_feature_bc_matrix.h5"
        raw_h5 = raw_10x / f"{pref}_raw_feature_bc_matrix.h5"
        if not (filt_h5.exists() and raw_h5.exists()):
            continue
        filtered = sc.read_10x_h5(filt_h5, gex_only=False)
        raw = sc.read_10x_h5(raw_h5, gex_only=False)
        filtered.var_names_make_unique()
        raw.var_names_make_unique()
        proteins = filtered.var_names[(filtered.var["feature_types"] == "Antibody Capture")].tolist()
        ref = estimate_adt_ambient(
            raw.X,
            raw_barcodes=raw.obs_names.to_numpy(),
            cell_barcodes=filtered.obs_names.to_numpy(),
            feature_names=raw.var_names.tolist(),
            adt_features=proteins,
            method="scar",
            max_adt_umi=None,
        )
        ref_p = np.asarray(ref.profile, dtype=np.float64).ravel()
        for method in ("scar", "umi_window"):
            for max_umi in (None, 10000, 3000, 1000):
                prof = estimate_adt_ambient(
                    raw.X,
                    raw_barcodes=raw.obs_names.to_numpy(),
                    cell_barcodes=filtered.obs_names.to_numpy(),
                    feature_names=raw.var_names.tolist(),
                    adt_features=proteins,
                    method=method,
                    max_adt_umi=max_umi,
                )
                p = np.asarray(prof.profile, dtype=np.float64).ravel()
                rows.append(
                    {
                        "dataset": ds,
                        "method": method,
                        "max_adt_umi": "none" if max_umi is None else int(max_umi),
                        "n_empty_droplets": int(prof.n_cell_free),
                        "pearson_vs_scar_ref": float(pearsonr(ref_p, p).statistic),
                        "spearman_vs_scar_ref": float(spearmanr(ref_p, p).statistic),
                        "l1_vs_scar_ref": float(np.abs(ref_p - p).sum()),
                    }
                )
    return rows


def _subtracted_totalvi(ds: str, seed: int, proteins: list[str]):
    """Background-subtracted totalVI readout, ``None`` when the fit was not made with it."""
    if not (fit_dir("totalvi_scvitools", ds, seed) / "native_subtracted.parquet").exists():
        return None
    return load_cached_matrix("totalvi_scvitools", ds, seed, "native_subtracted")[proteins]


def cmd_score() -> None:
    summary_rows = []
    coexp_rows = []
    heldout_rows = []
    ed1_burden_rows = []
    ed2_rows = []
    ladder_rows = []
    strat_rows = []
    gating_rows = []

    for ds in CORE_DATASETS:
        adata, _, isotypes, extra = load_dataset(ds, data_seed=301)
        raw = adata.obsm["protein"].astype(float)
        proteins = [p for p in raw.columns if p not in isotypes]
        pos_df, neg_df, rem_df = _lineage_masks_for_dataset(ds, adata, proteins, extra=extra)

        for seed in SEEDS:
            candidates: list[tuple[str, pd.DataFrame, str]] = []
            if seed == SEEDS[0]:
                candidates.append(("Raw", raw[proteins], "raw"))
                candidates.append(("CLR", clr_transform(raw[proteins]), "clr"))
                if has_cached_fit("dsb", ds, 0):
                    candidates.append(("dsb", load_cached_matrix("dsb", ds, 0, "dsb")[proteins], "dsb"))
            for arm in CORE_ARMS:
                if not has_cached_fit(arm, ds, seed):
                    continue
                kind = "native_posterior" if arm.startswith("hdprovi_") else "native"
                mat = load_cached_matrix(arm, ds, seed, kind)[proteins]
                candidates.append((ARM_LABELS[arm], mat, arm))
            if has_cached_fit("scar", ds, seed):
                candidates.append(("scAR", load_cached_matrix("scar", ds, seed, "native")[proteins], "scar"))
            sub_tv = _subtracted_totalvi(ds, seed, proteins)
            if sub_tv is not None:
                candidates.append(("totalVI (subtracted)", sub_tv, "totalvi_subtracted"))

            for label, mat, arm_id in candidates:
                is_count = arm_id not in ("clr", "dsb")
                if ds.startswith("sim_"):
                    both = (pos_df.sum() >= 50) & (neg_df.sum() >= 50)
                    auc_pos, auc_neg = pos_df.loc[:, both], neg_df.loc[:, both]
                    skip_iso = list(isotypes) + list(extra["truth"].get("absent_targets", []))
                else:
                    auc_pos, auc_neg = pos_df, neg_df
                    skip_iso = list(isotypes)
                # Simulations have planted native counts: score rank preservation against them, not noisy raw counts
                if ds.startswith("sim_") and len(pos_df.columns):
                    pos_rho = within_lineage_truth_rho(extra["truth"]["native"].loc[adata.obs_names, proteins], mat, pos_df)
                else:
                    pos_rho = within_lineage_pos_rho(raw, mat, pos_df) if len(pos_df.columns) else np.nan
                summary_rows.append(
                    {
                        "dataset": ds,
                        "arm": label,
                        "arm_id": arm_id,
                        "seed": seed,
                        "lineage_auroc": lineage_auroc(mat, auc_pos, auc_neg) if len(auc_pos.columns) else np.nan,
                        "pos_rank_rho": pos_rho,
                        "pos_rank_rho_vs_raw": within_lineage_pos_rho(raw, mat, pos_df) if len(pos_df.columns) else np.nan,
                        "removal": removal(raw, mat, rem_df) if (is_count and len(rem_df.columns)) else np.nan,
                        "positive_score": detection_rate(mat, pos_df) if (is_count and len(pos_df.columns)) else np.nan,
                        "n_dead": len(dead_proteins(mat, skip_iso)) if is_count else np.nan,
                        "n_flat": len(flat_proteins(raw, mat, skip_iso)) if is_count else np.nan,
                    }
                )

            if ds == "mule":
                for b_arm, b_lbl in (
                    ("hdprovi_ambient_isotype", "Anchored (batch_ambient_log_scale)"),
                    ("hdprovi_ambient_isotype_unanchored", "Unanchored N(0, 2)"),
                ):
                    if has_cached_fit(b_arm, ds, seed):
                        mat_b = load_cached_matrix(b_arm, ds, seed, "native_posterior")[proteins]
                        ed1_burden_rows.append(
                            {
                                "dataset": ds,
                                "arm": b_lbl,
                                "seed": seed,
                                "removal": removal(raw, mat_b, rem_df),
                                "positive_score": detection_rate(mat_b, pos_df),
                                "pos_rank_rho": within_lineage_pos_rho(raw, mat_b, pos_df),
                                "lineage_auroc": lineage_auroc(mat_b, pos_df, neg_df),
                                "n_dead": len(dead_proteins(mat_b, isotypes)),
                                "n_flat": len(flat_proteins(raw, mat_b, isotypes)),
                            }
                        )

        # Coexpression benchmarks on sim_*, pdc101, and mule
        if ds.startswith("sim_"):
            pair_specs = _sim_coexp_pair_specs(adata, proteins, extra)
            eval_stained = np.ones(adata.n_obs, dtype=bool)
        elif ds == "pdc101":
            grp = adata.obs["lineage"].astype(str).to_numpy()
            eval_stained = np.isin(grp, ["CD4 T", "CD8 T", "monocyte"])
            cd4_m = grp == "CD4 T"
            cd8_m = grp == "CD8 T"
            mono_m = grp == "monocyte"
            t_m = cd4_m | cd8_m
            pair_specs = [
                ("CD4", "CD8", cd4_m, cd8_m, t_m, "exclusive"),
                ("CD3", "CD14", t_m, mono_m, eval_stained, "exclusive"),
                ("CD3", "CD4", t_m, cd4_m, cd4_m, "positive_control"),
                ("CD3", "CD8", t_m, cd8_m, cd8_m, "positive_control"),
            ]
        elif ds == "mule":
            unstained = (adata.obs["sample"].astype(str) == "unstained").to_numpy()
            grp = adata.obs["celltypist"].astype(str).map(RNA_GROUPS).fillna("other").to_numpy()
            eval_stained = ~unstained
            cd4_m = eval_stained & (grp == "CD4 T")
            cd8_m = eval_stained & (grp == "CD8 T")
            t_m = eval_stained & np.isin(grp, ["CD4 T", "CD8 T", "other T"])
            b_m = eval_stained & (grp == "B")
            mono_m = eval_stained & (grp == "classical mono")
            pair_specs = [
                ("CD4", "CD8", cd4_m, cd8_m, t_m, "exclusive"),
                ("CD3", "CD19", t_m, b_m, eval_stained, "exclusive"),
                ("CD19", "CD14", b_m, mono_m, eval_stained, "exclusive"),
                ("CD3", "CD14", t_m, mono_m, eval_stained, "exclusive"),
                ("CD19", "CD20", b_m, b_m, b_m, "positive_control"),
                ("CD3", "CD4", t_m, cd4_m, cd4_m, "positive_control"),
                ("CD3", "CD8", t_m, cd8_m, cd8_m, "positive_control"),
            ]
        else:
            pair_specs = []

        X_pca = None
        cd4_umi = None
        if ds in ("pdc101", "mule"):
            ad_rna = adata.copy()
            sc.pp.normalize_total(ad_rna, target_sum=1e4)
            sc.pp.log1p(ad_rna)
            X_pca = PCA(n_components=min(20, ad_rna.n_vars - 1), random_state=0).fit_transform(
                ad_rna.X.toarray() if hasattr(ad_rna.X, "toarray") else ad_rna.X
            )
            if "CD4" in ad_rna.var_names:
                col = adata[:, "CD4"].layers["counts"] if "counts" in adata.layers else adata[:, "CD4"].X
                cd4_umi = np.asarray(col.toarray() if hasattr(col, "toarray") else col).ravel()

        ladder_arms = [
            ("Raw", "raw", "raw"),
            ("totalVI", "totalvi_scvitools", "native"),
            ("totalVI (subtracted)", "totalvi_scvitools", "native_subtracted"),
            ("HDProVI (totalvi, p_drop=0)", "hdprovi_totalvi_nodrop", "native_posterior"),
            ("HDProVI (totalvi, p_drop=0.15)", "hdprovi_totalvi", "native_posterior"),
            ("HDProVI (ambient)", "hdprovi_ambient", "native_posterior"),
            ("HDProVI (ambient_isotype, native)", "hdprovi_ambient_isotype", "native"),
            ("HDProVI (ambient_isotype, native_post)", "hdprovi_ambient_isotype", "native_posterior"),
            ("HDProVI (compound-gated)", "hdprovi_ambient_isotype", "gate_compound"),
        ]

        for seed in SEEDS:
            method_mats: list[tuple[str, pd.DataFrame, bool]] = []
            if seed == SEEDS[0]:
                method_mats.append(("Raw", raw[proteins], True))
                method_mats.append(("CLR", clr_transform(raw[proteins]), False))
                if has_cached_fit("dsb", ds, 0):
                    method_mats.append(("dsb", load_cached_matrix("dsb", ds, 0, "dsb")[proteins], False))
            for arm in CORE_ARMS:
                if has_cached_fit(arm, ds, seed):
                    kind = "native_posterior" if arm.startswith("hdprovi_") else "native"
                    method_mats.append((ARM_LABELS[arm], load_cached_matrix(arm, ds, seed, kind)[proteins], True))
            if has_cached_fit("scar", ds, seed):
                method_mats.append(("scAR", load_cached_matrix("scar", ds, seed, "native")[proteins], True))
            sub_tv = _subtracted_totalvi(ds, seed, proteins)
            if sub_tv is not None:
                method_mats.append(("totalVI (subtracted)", sub_tv, True))

            for m_label, mat, is_count in method_mats:
                for sa, sb, pa, pb, ev_m, role in pair_specs:
                    ca = sa if sa in mat.columns else resolve_protein_col(mat.columns, sa)
                    cb = sb if sb in mat.columns else resolve_protein_col(mat.columns, sb)
                    if ca is None or cb is None:
                        continue
                    off_m = eval_stained & (~pa) & (~pb)
                    coexp_rows.append(
                        {
                            "dataset": ds,
                            "arm": m_label,
                            "seed": seed,
                            "pair": f"{sa}/{sb}",
                            "role": role,
                            "fdp_tpr95": fdp_at_tpr95(mat, ca, cb, pa, pb, ev_m, tpr=0.95),
                            "dp_ge1": count_dual_positive_rate(mat, ca, cb, ev_m, threshold=1.0) if is_count else np.nan,
                            "dp_ge3": count_dual_positive_rate(mat, ca, cb, ev_m, threshold=3.0) if is_count else np.nan,
                            "off_lineage_coexp_rho": off_lineage_coexp_rho(mat, ca, cb, off_m) if off_m.any() else np.nan,
                        }
                    )

            if ds in ("pdc101", "mule"):
                c4, c8 = resolve_protein_col(proteins, "CD4"), resolve_protein_col(proteins, "CD8")
                if c4 and c8:
                    for step_lbl, arm_id, mat_kind in ladder_arms:
                        if arm_id == "raw":
                            if seed != SEEDS[0]:
                                continue
                            mat = raw[proteins]
                            dp_gate = np.nan
                        else:
                            if not has_cached_fit(arm_id, ds, seed):
                                continue
                            if mat_kind == "gate_compound":
                                nat_p = load_cached_matrix(arm_id, ds, seed, "native_posterior")[proteins]
                                g_df = load_cached_matrix(arm_id, ds, seed, "gate_compound")[proteins]
                                mat = nat_p * g_df.to_numpy(dtype=float)
                                dp_gate = gated_dual_positive_rate(g_df, c4, c8, t_m)
                            else:
                                mat = load_cached_matrix(arm_id, ds, seed, mat_kind)[proteins]
                                dp_gate = np.nan
                        ladder_rows.append(
                            {
                                "dataset": ds,
                                "step": step_lbl,
                                "seed": seed,
                                "fdp_tpr95": fdp_at_tpr95(mat, c4, c8, cd4_m, cd8_m, t_m, tpr=0.95),
                                "dp_ge3": count_dual_positive_rate(mat, c4, c8, t_m, threshold=3.0),
                                "dp_gated": dp_gate,
                            }
                        )
                        if step_lbl in (
                            "Raw",
                            "totalVI",
                            "HDProVI (totalvi, p_drop=0.15)",
                            "HDProVI (ambient_isotype, native_post)",
                        ):
                            st = cd4_cd8_boundary_stratification(mat, c4, c8, X_pca, cd4_m, cd8_m, cd4_umi)
                            for st_kind, st_df in st.items():
                                for _, r in st_df.iterrows():
                                    strat_rows.append({"dataset": ds, "arm": step_lbl, "seed": seed, "kind": st_kind} | r.to_dict())

                    # Off-target vs on-target positive_probability & compound gating
                    if has_cached_fit("hdprovi_ambient_isotype", ds, seed):
                        pprob = load_cached_matrix("hdprovi_ambient_isotype", ds, seed, "positive_probability")[proteins]
                        gc = load_cached_matrix("hdprovi_ambient_isotype", ds, seed, "gate_compound")[proteins]
                        for marker_col, m_stem in ((c8, "CD8"), (c4, "CD4")):
                            for lin_lbl, l_mask in (("CD4 T", cd4_m), ("CD8 T", cd8_m)):
                                pv = pprob.loc[l_mask, marker_col].to_numpy(float)
                                gv = gc.loc[l_mask, marker_col].to_numpy(bool)
                                gating_rows.append(
                                    {
                                        "dataset": ds,
                                        "seed": seed,
                                        "marker": m_stem,
                                        "lineage": lin_lbl,
                                        "role": "on_target" if (m_stem == "CD8" and lin_lbl == "CD8 T") or (m_stem == "CD4" and lin_lbl == "CD4 T") else "off_target",
                                        "p_pos_median": float(np.median(pv)),
                                        "p_pos_p90": float(np.quantile(pv, 0.90)),
                                        "p_pos_p99": float(np.quantile(pv, 0.99)),
                                        "call_prob_ge_05": float(np.mean(pv >= 0.5)),
                                        "call_compound": float(np.mean(gv)),
                                    }
                                )

    # Held-out isotype on mule (Fig. 2c)
    ad_m, _, _, _ = load_dataset("mule")
    raw_m = ad_m.obsm["protein"].astype(float)
    unst_m = (ad_m.obs["sample"].astype(str) == "unstained").to_numpy()
    for seed in SEEDS:
        if has_cached_fit("hdprovi_ambient_isotype_ho", "mule", seed):
            nat = load_cached_matrix("hdprovi_ambient_isotype_ho", "mule", seed, "native_posterior")
            amb = load_cached_matrix("hdprovi_ambient_isotype_ho", "mule", seed, "ambient")
            nsp = load_cached_matrix("hdprovi_ambient_isotype_ho", "mule", seed, "nonspecific")
            obs_ho_raw = raw_m.loc[~unst_m, HELD_OUT_ISO].sum()
            ho_rem = 1.0 - nat.loc[~unst_m, HELD_OUT_ISO].sum() / max(obs_ho_raw, 1e-8)
            unst_bio = [c for c in nat.columns if c != HELD_OUT_ISO]
            unst_rem = 1.0 - nat.loc[unst_m, unst_bio].to_numpy().sum() / max(raw_m.loc[unst_m, unst_bio].to_numpy().sum(), 1e-8)
            tot_dec = max((nat + amb + nsp).loc[unst_m, unst_bio].to_numpy().sum(), 1e-8)
            heldout_rows.append(
                {
                    "seed": seed,
                    "heldout_iso_removal": float(ho_rem),
                    "unstained_removal": float(unst_rem),
                    "unstained_ambient_share": float(amb.loc[unst_m, unst_bio].to_numpy().sum() / tot_dec),
                    "unstained_nonspecific_share": float(nsp.loc[unst_m, unst_bio].to_numpy().sum() / tot_dec),
                }
            )

    # ED2 nonspecific grid
    for ds in ("mule", "malt"):
        ad_d, _, iso_d, _ = load_dataset(ds)
        raw_d = ad_d.obsm["protein"].astype(float)
        prot_d = [c for c in raw_d.columns if c not in iso_d]
        pos_d, _, rem_d = _lineage_masks_for_dataset(ds, ad_d, prot_d)
        for reg in (0.0, 0.05, 0.2, 1.0):
            arm_n = f"hdprovi_nonneg_reg{reg}"
            for seed in SEEDS[:3]:
                if has_cached_fit(arm_n, ds, seed):
                    mat = load_cached_matrix(arm_n, ds, seed, "native_posterior")[prot_d]
                    ed2_rows.append(
                        {
                            "dataset": ds,
                            "reg": reg,
                            "seed": seed,
                            "removal": removal(raw_d, mat, rem_d),
                            "pos_rank_rho": within_lineage_pos_rho(raw_d, mat, pos_d),
                            "n_flat": len(flat_proteins(raw_d, mat, iso_d)),
                            "n_dead": len(dead_proteins(mat, iso_d)),
                        }
                    )

    ed1_sens_rows = _score_empty_profile_sensitivity()

    pd.DataFrame(summary_rows).to_csv(OUT_TABLES / "fig2_summary.tsv", sep="\t", index=False)
    pd.DataFrame(coexp_rows).to_csv(OUT_TABLES / "fig2_coexpression.tsv", sep="\t", index=False)
    pd.DataFrame(heldout_rows).to_csv(OUT_TABLES / "fig2_heldout_iso.tsv", sep="\t", index=False)
    pd.DataFrame(gating_rows).to_csv(OUT_TABLES / "fig2_gating_prob.tsv", sep="\t", index=False)
    pd.DataFrame(ed1_burden_rows).to_csv(OUT_TABLES / "ed1_burden_anchoring.tsv", sep="\t", index=False)
    pd.DataFrame(ed1_sens_rows).to_csv(OUT_TABLES / "ed1_empty_profile_sensitivity.tsv", sep="\t", index=False)
    pd.DataFrame(ed2_rows).to_csv(OUT_TABLES / "ed2_nonspecific_grid.tsv", sep="\t", index=False)
    pd.DataFrame(ladder_rows).to_csv(OUT_TABLES / "ed7_ablation_ladder.tsv", sep="\t", index=False)
    pd.DataFrame(strat_rows).to_csv(OUT_TABLES / "ed7_boundary_strat.tsv", sep="\t", index=False)
    print("Scored all Phase 1 tables into", OUT_TABLES, flush=True)


def _plot_biaxial_panel(ax, df_mat: pd.DataFrame, c4: str, c8: str, is_cd4: np.ndarray, title: str, rng: np.random.Generator) -> None:
    n_sub = min(1500, len(df_mat))
    idx = rng.choice(len(df_mat), size=n_sub, replace=False)
    x = np.log1p(np.clip(df_mat[c4].to_numpy(float)[idx], 0.0, None))
    y = np.log1p(np.clip(df_mat[c8].to_numpy(float)[idx], 0.0, None))
    c_arr = np.where(is_cd4[idx], "#0072B2", "#D55E00")
    ax.scatter(x, y, c=c_arr, s=2.2, alpha=0.45, edgecolors="none", rasterized=True)
    ax.set_title(title, fontsize=6.0, pad=2)
    ax.set_xlabel("log1p(CD4)", fontsize=5.5)
    ax.set_ylabel("log1p(CD8)", fontsize=5.5)
    ax.tick_params(labelsize=5.0)
    ax.grid(True, alpha=0.3)


def cmd_plot() -> None:
    apply_nature_style()
    summary = pd.read_csv(OUT_TABLES / "fig2_summary.tsv", sep="\t")
    coexp = pd.read_csv(OUT_TABLES / "fig2_coexpression.tsv", sep="\t")
    heldout = pd.read_csv(OUT_TABLES / "fig2_heldout_iso.tsv", sep="\t")
    gating = pd.read_csv(OUT_TABLES / "fig2_gating_prob.tsv", sep="\t")
    ed1_b = pd.read_csv(OUT_TABLES / "ed1_burden_anchoring.tsv", sep="\t")
    ed1_s = pd.read_csv(OUT_TABLES / "ed1_empty_profile_sensitivity.tsv", sep="\t")
    ed2 = pd.read_csv(OUT_TABLES / "ed2_nonspecific_grid.tsv", sep="\t")
    ladder = pd.read_csv(OUT_TABLES / "ed7_ablation_ladder.tsv", sep="\t")
    strat = pd.read_csv(OUT_TABLES / "ed7_boundary_strat.tsv", sep="\t")

    # ------------------------------------------------------------------
    # Main Figure 2 (Panels a-e)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.36)
    top = gs[0].subgridspec(1, 3, width_ratios=[1.1, 1.0, 0.9], wspace=1.0)
    bot = gs[1].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.62)

    # Panel a: Pareto tradeoff on mule and pdc101 (mean +/- SD ddof=1)
    ax_a = fig.add_subplot(top[0])
    add_panel_label(ax_a, "a")
    pareto_sub = summary[summary["dataset"].isin(["mule", "pdc101"]) & summary["removal"].notna()]
    p_agg = pareto_sub.groupby(["dataset", "arm"], as_index=False).agg(
        rem_m=("removal", "mean"),
        rem_sd=("removal", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
        pos_m=("positive_score", "mean"),
        pos_sd=("positive_score", lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0),
        dead_m=("n_dead", "mean"),
    )
    markers_ds = {"mule": "o", "pdc101": "^"}
    seen_arms = set()
    dead_offsets_map = {
        ("mule", "scAR"): (6, -9),
        ("pdc101", "HDProVI (ambient)"): (5, 7),
        ("pdc101", "HDProVI (totalvi)"): (-28, -11),
        ("pdc101", "scAR"): (-30, 8),
        ("pdc101", "totalVI (subtracted)"): (-28, -11),
    }
    for _, r in p_agg.iterrows():
        col = PALETTE.get(r["arm"], "#666666")
        lbl = r["arm"] if r["arm"] not in seen_arms else None
        seen_arms.add(r["arm"])
        ax_a.errorbar(
            r["rem_m"], r["pos_m"], xerr=r["rem_sd"], yerr=r["pos_sd"],
            fmt=markers_ds[r["dataset"]], color=col, ms=4.5, lw=0.7, capsize=1.5, label=lbl, zorder=3,
        )
        if r["dead_m"] >= 1.0:
            dx, dy = dead_offsets_map.get((str(r["dataset"]), str(r["arm"])), (5, -9))
            ax_a.annotate(f"{r['dead_m']:.0f} dead", (r["rem_m"], r["pos_m"]), xytext=(dx, dy), textcoords="offset points", fontsize=4.4, color=col)
    ax_a.axvline(0.0, color="#999999", ls=":", lw=0.6)
    ax_a.set_xlim(min(-0.1, float(p_agg["rem_m"].min()) - 0.25), 1.42)
    ax_a.set_ylim(0.70, 1.07)  # room for the legend below the data
    ax_a.set_xlabel("Background removal (1 = all removed)")
    ax_a.set_ylabel("Positive Score (TPR)")
    ax_a.set_title("Pareto denoising (Mulè ○, PDC101 △)")
    ax_a.legend(fontsize=4.0, loc="lower left", ncol=1, frameon=True, borderpad=0.3, labelspacing=0.25, handletextpad=0.3)
    ax_a.grid(True)

    # Panel b: Within-lineage rank preservation vs dead proteins
    ax_b = fig.add_subplot(top[1])
    add_panel_label(ax_b, "b")
    rank_agg = summary[summary["dataset"].isin(["mule", "pdc101"]) & summary["pos_rank_rho"].notna()].groupby("arm", as_index=False)[["pos_rank_rho", "n_dead"]].mean().sort_values("pos_rank_rho")
    y_b = np.arange(len(rank_agg))
    cols_b = [PALETTE.get(a, "#777777") for a in rank_agg["arm"]]
    ax_b.barh(y_b, rank_agg["pos_rank_rho"], color=cols_b, height=0.65)
    for i, (_, r) in enumerate(rank_agg.iterrows()):
        dead_txt = f" ({r['n_dead']:.0f} dead)" if np.isfinite(r["n_dead"]) and r["n_dead"] > 0 else ""
        ax_b.text(r["pos_rank_rho"] + 0.015, i, f"{r['pos_rank_rho']:.2f}{dead_txt}", va="center", ha="left", fontsize=4.8)
    short_b = {"HDProVI (ambient_isotype)": "HDP (amb_iso)", "HDProVI (ambient)": "HDP (ambient)", "HDProVI (totalvi)": "HDP (totalvi)"}
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([short_b.get(a, a) for a in rank_agg["arm"]], fontsize=5.0)
    ax_b.set_xlim(0, 1.28)
    ax_b.set_xlabel("Within-lineage Spearman ρ vs. raw")
    ax_b.set_title("Rank preservation\n& collapse")
    ax_b.grid(True, axis="x")

    # Panel c: Mulè N=0 controls (% removed, left axis) and MALT lineage AUROC (right axis)
    ax_c = fig.add_subplot(top[2])
    add_panel_label(ax_c, "c")
    if len(heldout):
        rem_vals = [100 * float(heldout["unstained_removal"].mean()), 100 * float(heldout["heldout_iso_removal"].mean())]
        rem_sd = [100 * float(heldout["unstained_removal"].std(ddof=1)), 100 * float(heldout["heldout_iso_removal"].std(ddof=1))]
        ax_c.bar([0, 1], rem_vals, yerr=rem_sd, color=["#0072B2", "#56B4E9"], width=0.6, capsize=2)
        for i, v in enumerate(rem_vals):
            ax_c.text(i, v + rem_sd[i] + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=4.8)
    ax_c.set_ylabel("% removed (HDProVI, 86-protein pool)")
    ax_c.set_ylim(0, 118)
    malt_agg = summary[(summary["dataset"] == "malt") & summary["lineage_auroc"].notna()].groupby("arm", as_index=False)["lineage_auroc"].mean()
    malt_agg = malt_agg.sort_values("lineage_auroc", ascending=False)
    ax_c2 = ax_c.twinx()
    ax_c2.spines["right"].set_visible(True)
    x_m = 3.4 + np.arange(len(malt_agg))
    ax_c2.bar(x_m, 100 * malt_agg["lineage_auroc"], color=[PALETTE.get(a_, "#888888") for a_ in malt_agg["arm"]], width=0.7)
    ax_c2.set_ylim(80, 100)
    ax_c2.set_ylabel("MALT lineage AUROC (%)")
    ax_c.axvline(2.4, color="#444444", ls="--", lw=0.6)
    ax_c.set_xlim(left=-1.7)
    ax_c.set_xticks([0, 1, *x_m])
    ax_c.set_xticklabels(["Mulè unstained", "Mulè held-out iso", *[a_.replace("HDProVI (", "HDP (").replace("ambient_isotype", "amb_iso").replace(" (subtracted)", " (sub.)") for a_ in malt_agg["arm"]]], rotation=90, ha="center", fontsize=4.2)
    ax_c.set_title("Controls and MALT")

    # Panel d: Biaxial FACS PDC101 CD4/CD8 + Dual+ (>= 3 counts) vs Obligate Coexpression
    d_gs = bot[0].subgridspec(2, 1, height_ratios=[0.9, 1.15], hspace=0.45)
    d_top = d_gs[0].subgridspec(1, 3, wspace=0.55)
    ad_p, _, iso_p, _ = load_dataset("pdc101")
    raw_p = ad_p.obsm["protein"].astype(float)
    prots_p = [c for c in raw_p.columns if c not in iso_p]
    c4_p, c8_p = resolve_protein_col(prots_p, "CD4"), resolve_protein_col(prots_p, "CD8")
    t_mask_p = np.isin(ad_p.obs["lineage"].astype(str).to_numpy(), ["CD4 T", "CD8 T"])
    is_cd4_p = (ad_p.obs["lineage"].astype(str).to_numpy() == "CD4 T")[t_mask_p]
    rng = np.random.default_rng(0)
    scatter_specs = [
        ("Raw ADT", raw_p.iloc[t_mask_p]),
        ("totalVI 1.5.2", load_cached_matrix("totalvi_scvitools", "pdc101", SEEDS[0], "native").iloc[t_mask_p]),
        ("HDProVI (amb_iso)", load_cached_matrix("hdprovi_ambient_isotype", "pdc101", SEEDS[0], "native_posterior").iloc[t_mask_p]),
    ]
    for idx_s, (ttl_s, df_s) in enumerate(scatter_specs):
        ax_s = fig.add_subplot(d_top[idx_s])
        if idx_s == 0:
            add_panel_label(ax_s, "d", x=-0.26, y=1.18)
        _plot_biaxial_panel(ax_s, df_s, c4_p, c8_p, is_cd4_p, ttl_s, rng)

    ax_d = fig.add_subplot(d_gs[1])
    coexp_sub = coexp[coexp["dataset"].isin(["pdc101", "mule"]) & coexp["dp_ge3"].notna()].copy()
    coexp_sub["ds_pair"] = coexp_sub["dataset"].map({"pdc101": "PDC101", "mule": "Mulè"}) + " " + coexp_sub["pair"]
    ordered_dp = [
        "PDC101 CD4/CD8", "PDC101 CD3/CD14", "Mulè CD4/CD8", "Mulè CD3/CD14", "Mulè CD19/CD14", "Mulè CD3/CD19",
        "PDC101 CD3/CD4", "PDC101 CD3/CD8", "Mulè CD3/CD4", "Mulè CD3/CD8", "Mulè CD19/CD20",
    ]
    ordered_dp = [p for p in ordered_dp if p in coexp_sub["ds_pair"].unique()]
    d_agg = coexp_sub.groupby(["ds_pair", "arm"], as_index=False)["dp_ge3"].mean()
    arms_show = [a for a in ["Raw", "totalVI", "totalVI (subtracted)", "scAR", "HDProVI (totalvi)", "HDProVI (ambient_isotype)"] if a in d_agg["arm"].unique()]
    x_d = np.arange(len(ordered_dp))
    w_d = 0.82 / max(len(arms_show), 1)
    for j, arm_n in enumerate(arms_show):
        ys = [float(d_agg.loc[(d_agg["ds_pair"] == p) & (d_agg["arm"] == arm_n), "dp_ge3"].mean()) * 100 for p in ordered_dp]
        ax_d.bar(x_d + (j - len(arms_show) / 2 + 0.5) * w_d, ys, width=w_d, color=PALETTE.get(arm_n, "#888888"), label=arm_n)
    ax_d.axvline(5.5, color="#444444", ls="--", lw=0.7)
    ax_d.text(2.3, 103, "Exclusive: false dual+ (↓)", ha="center", va="bottom", fontsize=4.8, fontweight="bold")
    ax_d.text(8.3, 103, "Co-expressed: true dual+ (↑)", ha="center", va="bottom", fontsize=4.8, fontweight="bold")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(ordered_dp, fontsize=4.6, rotation=90, ha="center")
    ax_d.set_ylim(0, 146)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_ylabel("Dual+ >= 3 counts (%)")
    ax_d.legend(ncol=3, fontsize=4.4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax_d.grid(True, axis="y")

    # Panel e: Stepwise ablation ladder & compound gating (count >= 3 / gated)
    ax_e = fig.add_subplot(bot[1])
    add_panel_label(ax_e, "e")
    if len(ladder):
        ladder["dp_eff"] = np.where(ladder["step"] == "HDProVI (compound-gated)", ladder["dp_gated"], ladder["dp_ge3"])
        order_l = [
            "Raw",
            "totalVI",
            "totalVI (subtracted)",
            "HDProVI (totalvi, p_drop=0)",
            "HDProVI (totalvi, p_drop=0.15)",
            "HDProVI (ambient)",
            "HDProVI (ambient_isotype, native)",
            "HDProVI (ambient_isotype, native_post)",
            "HDProVI (compound-gated)",
        ]
        lad_m = ladder[ladder["dataset"] == "mule"].groupby("step", as_index=False)["dp_eff"].mean()
        lad_p = ladder[ladder["dataset"] == "pdc101"].groupby("step", as_index=False)["dp_eff"].mean()
        steps_p = [s for s in order_l if s in lad_m["step"].values]
        y_e = np.arange(len(steps_p))
        vals_m = [float(lad_m.loc[lad_m["step"] == s, "dp_eff"].iloc[0]) * 100 for s in steps_p]
        vals_p = [float(lad_p.loc[lad_p["step"] == s, "dp_eff"].iloc[0]) * 100 if s in lad_p["step"].values else 0.0 for s in steps_p]
        ax_e.barh(y_e - 0.18, vals_p, height=0.34, color="#56B4E9", label="PDC101 FACS")
        ax_e.barh(y_e + 0.18, vals_m, height=0.34, color="#0072B2", label="Mulè PBMC")
        for i, (vp, vm) in enumerate(zip(vals_p, vals_m, strict=True)):
            ax_e.text(max(vp, vm) + 0.8, i, f"{vp:.1f}% / {vm:.1f}%", va="center", ha="left", fontsize=4.6)
        ax_e.set_yticks(y_e)
        ax_e.set_yticklabels([s.replace("HDProVI ", "").replace("ambient_isotype", "amb_iso").replace("native_post", "native_post") for s in steps_p], fontsize=4.6)
        ax_e.invert_yaxis()
        ax_e.set_xlim(0, max(*vals_p, *vals_m, 15) * 1.28)
        if len(gating):
            off_med = gating[(gating["dataset"] == "mule") & (gating["role"] == "off_target")]["p_pos_median"].median()
            ax_e.text(0.98, 0.36, f"Off-target median p_pos = {off_med:.1e}", transform=ax_e.transAxes, ha="right", va="bottom", fontsize=4.6, bbox={"boxstyle": "round,pad=0.2", "fc": "#f4f6f8", "ec": "#cccccc"})
        ax_e.legend(fontsize=4.8, loc="lower right", bbox_to_anchor=(1.0, 0.02))
    ax_e.set_xlabel("T-cell CD4⁺CD8⁺ Dual+ (>= 3 / gated, %)")
    ax_e.set_title("Stepwise resolution & compound gating")
    ax_e.grid(True, axis="x")

    save_pub_figure(fig, "fig2")

    # ------------------------------------------------------------------
    # ED Fig. 1 (Empty-droplet profile sensitivity & burden anchoring)
    # ------------------------------------------------------------------
    fig1, axes1 = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 2.7), constrained_layout=True)
    for idx_1, ax_1 in enumerate(axes1):
        add_panel_label(ax_1, chr(ord("a") + idx_1))
    if len(ed1_s):
        sub_none = ed1_s[ed1_s["max_adt_umi"] == "none"]
        for ds in sub_none["dataset"].unique():
            r_u = sub_none[(sub_none["dataset"] == ds) & (sub_none["method"] == "umi_window")]["pearson_vs_scar_ref"].mean()
            r_s = sub_none[(sub_none["dataset"] == ds) & (sub_none["method"] == "scar")]["pearson_vs_scar_ref"].mean()
            axes1[0].bar([f"{ds}\nscAR", f"{ds}\numi_win"], [r_s, r_u], color=["#0072B2", "#56B4E9"], width=0.55)
        axes1[0].set_ylim(0, 1.08)
        axes1[0].set_ylabel("Pearson r vs. scAR reference")
        axes1[0].set_title("scAR vs. umi_window")
        axes1[0].tick_params(axis="x", labelsize=5.0)
        axes1[0].grid(True, axis="y")

        ed1_s["umi_lbl"] = ed1_s["max_adt_umi"].astype(str)
        order_u = ["none", "10000", "3000", "1000"]
        ds_cols = {"malt": "#0072B2", "tenx_3p_v3": "#D55E00"}
        for ds in ed1_s["dataset"].unique():
            for meth, ls_m in (("scar", "-"), ("umi_window", "--")):
                ss = ed1_s[(ed1_s["dataset"] == ds) & (ed1_s["method"] == meth)].set_index("umi_lbl").reindex(order_u).reset_index()
                axes1[1].plot(np.arange(len(ss)), ss["pearson_vs_scar_ref"], marker="o" if meth == "scar" else "s", ls=ls_m, color=ds_cols.get(ds, "#333333"), ms=3.5, label=f"{ds} ({meth})")
        axes1[1].set_xticks(np.arange(len(order_u)))
        axes1[1].set_xticklabels(order_u, fontsize=5.0)
        axes1[1].set_ylim(0.72, 1.04)
        axes1[1].set_xlabel("max_adt_umi cutoff")
        axes1[1].set_ylabel("Profile Pearson r")
        axes1[1].set_title("Aggregate filtering")
        axes1[1].legend(fontsize=4.4, loc="lower left")
        axes1[1].grid(True)

    if len(ed1_b):
        agg_b = ed1_b.groupby("arm", as_index=False)[["removal", "pos_rank_rho"]].agg(["mean", "std"])
        arms_b = agg_b["arm"].tolist()
        x_b = np.arange(len(arms_b))
        axes1[2].bar(x_b - 0.18, agg_b[("removal", "mean")] * 100, yerr=agg_b[("removal", "std")] * 100, width=0.34, color="#0072B2", label="Unstained rem %", capsize=2)
        axes1[2].bar(x_b + 0.18, agg_b[("pos_rank_rho", "mean")] * 100, yerr=agg_b[("pos_rank_rho", "std")] * 100, width=0.34, color="#009E73", label="Pos rank ρ × 100", capsize=2)
        axes1[2].set_xticks(x_b)
        axes1[2].set_xticklabels(["Anchored\n(batch scale)", "Unanchored\nN(0, 2)"], fontsize=5.0)
        axes1[2].set_ylim(-12, 125)
        axes1[2].set_yticks([0, 20, 40, 60, 80, 100])
        axes1[2].set_ylabel("Score (%)")
        axes1[2].set_title("Burden anchoring (Mulè, 5 seeds)")
        axes1[2].legend(fontsize=4.6, loc="upper center", ncol=2)
        axes1[2].grid(True, axis="y")
        axes1[2].axhline(0, color="#444444", lw=0.6)
    save_pub_figure(fig1, "ed_fig1")

    # ------------------------------------------------------------------
    # ED Fig. 2 (Nonspecific nonnegative x isotype_reg sensitivity)
    # ------------------------------------------------------------------
    fig2, (ax2a, ax2b, ax2c) = plt.subplots(1, 3, figsize=(DOUBLE_COL_IN, 2.7), constrained_layout=True)
    for idx_2, ax_2 in enumerate((ax2a, ax2b, ax2c)):
        add_panel_label(ax_2, chr(ord("a") + idx_2))
    if len(ed2):
        for ds in ed2["dataset"].unique():
            sub = ed2[ed2["dataset"] == ds].groupby("reg", as_index=False)[["removal", "pos_rank_rho", "n_flat"]].mean()
            ax2a.plot(sub["reg"], sub["removal"] * 100, marker="o", label=ds)
            ax2b.plot(sub["reg"], sub["pos_rank_rho"], marker="s", label=ds)
            ax2c.plot(sub["reg"], sub["n_flat"], marker="^", label=ds)
        ax2a.set_xlabel("nonspecific_isotype_reg")
        ax2a.set_ylabel("Background removal (%)")
        ax2a.set_title("Removal sensitivity")
        ax2a.legend(fontsize=5.0)
        ax2a.grid(True)
        ax2b.set_xlabel("nonspecific_isotype_reg")
        ax2b.set_ylabel("Positive-lineage Spearman ρ")
        ax2b.set_title("Dynamic range preservation")
        ax2b.legend(fontsize=5.0)
        ax2b.grid(True)
        ax2c.set_xlabel("nonspecific_isotype_reg")
        ax2c.set_ylabel("Flat / collapsed proteins")
        ax2c.set_title("Protein collapse count")
        ax2c.legend(fontsize=5.0)
        ax2c.grid(True)
    save_pub_figure(fig2, "ed_fig2")

    # ------------------------------------------------------------------
    # ED Fig. 7 (Mechanistic dissection of totalVI false coexpression)
    # ------------------------------------------------------------------
    fig7 = plt.figure(figsize=(DOUBLE_COL_IN, 6.2))
    gs7 = fig7.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.44)
    top7 = gs7[0].subgridspec(1, 3, width_ratios=[1.15, 1.1, 1.1], wspace=0.38)
    bot7 = gs7[1].subgridspec(1, 6, wspace=0.34)

    # ED7a: Scale-free FDP@TPR95 across RNA-independent truth (sim_* + pdc101)
    ax7a = fig7.add_subplot(top7[0])
    add_panel_label(ax7a, "a")
    excl = coexp[(coexp["role"] == "exclusive") & coexp["dataset"].isin(["sim_realistic", "sim_stress", "pdc101", "mule"])]
    if len(excl):
        # mean over the dataset's exclusive pairs, then over seeds; NaN pairs (TPR 95% unreachable) are left out and counted
        s_agg = excl.groupby(["dataset", "arm"], as_index=False)["fdp_tpr95"].mean()
        arms_7a = [a for a in ["Raw", "CLR", "dsb", "scAR", "totalVI", "totalVI (subtracted)", "HDProVI (totalvi)", "HDProVI (ambient_isotype)"] if a in s_agg["arm"].unique()]
        x7a = np.arange(len(arms_7a))
        ds_7a = [("sim_realistic", "#E69F00"), ("sim_stress", "#D55E00"), ("pdc101", "#0072B2"), ("mule", "#009E73")]
        w7a = 0.2
        for j, (dsn, col_j) in enumerate(ds_7a):
            ys = [float(s_agg.loc[(s_agg["dataset"] == dsn) & (s_agg["arm"] == a), "fdp_tpr95"].mean()) * 100 for a in arms_7a]
            ax7a.bar(x7a + (j - 1.5) * w7a, ys, width=w7a, color=col_j, label=dsn)
            for i_a, a in enumerate(arms_7a):
                pairs_a = excl[(excl["dataset"] == dsn) & (excl["arm"] == a)].groupby("pair")["fdp_tpr95"]
                if len(pairs_a) and pairs_a.apply(lambda v: v.isna().any()).any():
                    never = [pair for pair, v in pairs_a if v.isna().all()]
                    mark = f"† no {', '.join(never)}" if never else "†"
                    ax7a.text(i_a + (j - 1.5) * w7a, ys[i_a] + 0.3, mark, ha="center", va="bottom", fontsize=5, rotation=90 if never else 0)
        ax7a.text(0.99, 0.74, "† pair left out where\n95% TPR is not reached", transform=ax7a.transAxes, ha="right", va="top", fontsize=5)
        ax7a.set_xticks(x7a)
        ax7a.set_xticklabels([a.replace("HDProVI ", "HDP ") for a in arms_7a], rotation=35, ha="right", fontsize=4.6)
        ax7a.set_ylabel("Exclusive-pair FDP @ 95% TPR (%)")
        ax7a.set_title("All exclusive pairs, 4 datasets")
        ax7a.legend(fontsize=4.6)
        ax7a.grid(True, axis="y")

    # ED7b: Stepwise ablation ladder (dp_eff count >= 3 / compound-gated)
    ax7b = fig7.add_subplot(top7[1])
    add_panel_label(ax7b, "b")
    if len(ladder):
        ladder["dp_eff"] = np.where(ladder["step"] == "HDProVI (compound-gated)", ladder["dp_gated"], ladder["dp_ge3"])
        order_l = [
            "Raw", "totalVI", "totalVI (subtracted)", "HDProVI (totalvi, p_drop=0)", "HDProVI (totalvi, p_drop=0.15)",
            "HDProVI (ambient)", "HDProVI (ambient_isotype, native)",
            "HDProVI (ambient_isotype, native_post)", "HDProVI (compound-gated)",
        ]
        for ds in ladder["dataset"].unique():
            sub = ladder[ladder["dataset"] == ds].groupby("step", as_index=False)["dp_eff"].mean()
            ord_use = [s for s in order_l if s in sub["step"].values]
            sub = sub.set_index("step").reindex(ord_use).reset_index()
            ax7b.plot(np.arange(len(sub)), sub["dp_eff"] * 100, marker="o", ms=3.5, label=ds)
        ax7b.set_xticks(np.arange(len(ord_use)))
        ax7b.set_xticklabels([s.replace("HDProVI ", "") for s in ord_use], rotation=35, ha="right", fontsize=4.5)
        ax7b.set_ylabel("CD4⁺CD8⁺ Dual+ (>= 3 / gated, %)")
        ax7b.set_title("5-seed ablation ladder")
        ax7b.legend(fontsize=4.8)
        ax7b.grid(True)

    # ED7c: FACS-sorted PDC101 RNA-kNN boundary strata (dp_ge3, 5-seed mean +/- SD)
    ax7c = fig7.add_subplot(top7[2])
    add_panel_label(ax7c, "c")
    if len(strat):
        sub_s = strat[(strat["dataset"] == "pdc101") & (strat["kind"] == "boundary")]
        if len(sub_s):
            s_agg_c = sub_s.groupby(["arm", "stratum"], as_index=False).agg(
                m=("dp_ge3", "mean"),
                sd=("dp_ge3", lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0),
            )
            order_u = ["Pure core (0–5% opp. kNN)", "Intermediate (5–25% opp. kNN)", "Boundary (>25% opp. kNN)"]
            for arm_n in ["Raw", "totalVI", "totalVI (subtracted)", "HDProVI (totalvi, p_drop=0.15)", "HDProVI (ambient_isotype, native_post)"]:
                ss = s_agg_c[s_agg_c["arm"] == arm_n].set_index("stratum").reindex(order_u).reset_index()
                if ss["m"].notna().any():
                    ax7c.errorbar(np.arange(len(order_u)), ss["m"] * 100, yerr=ss["sd"] * 100, marker="s", ms=3.5, capsize=2, label=arm_n.replace("HDProVI ", "HDP "))
            ax7c.set_xticks(np.arange(len(order_u)))
            ax7c.set_xticklabels(["Pure core\n(0–5%)", "Intermediate\n(5–25%)", "Boundary\n(>25%)"], fontsize=4.6)
            ax7c.set_ylabel("FACS PDC101 CD4⁺CD8⁺ >= 3 (%)")
            ax7c.set_title("RNA-kNN boundary strata")
            ax7c.legend(fontsize=4.3)
            ax7c.grid(True)

    # ED7d: 6-method biaxial log1p scatter matrix on FACS-sorted PDC101 CD4 vs CD8
    grid_methods = [
        ("Raw", raw_p.iloc[t_mask_p]),
        ("totalVI", load_cached_matrix("totalvi_scvitools", "pdc101", SEEDS[0], "native").iloc[t_mask_p]),
        ("scAR", load_cached_matrix("scar", "pdc101", SEEDS[0], "native").iloc[t_mask_p]),
        ("HDP (totalvi)", load_cached_matrix("hdprovi_totalvi", "pdc101", SEEDS[0], "native_posterior").iloc[t_mask_p]),
        ("HDP (ambient)", load_cached_matrix("hdprovi_ambient", "pdc101", SEEDS[0], "native_posterior").iloc[t_mask_p]),
        ("HDP (amb_iso)", load_cached_matrix("hdprovi_ambient_isotype", "pdc101", SEEDS[0], "native_posterior").iloc[t_mask_p]),
    ]
    for idx_g, (ttl_g, df_g) in enumerate(grid_methods):
        ax_g = fig7.add_subplot(bot7[idx_g])
        if idx_g == 0:
            add_panel_label(ax_g, "d", x=-0.30, y=1.18)
        _plot_biaxial_panel(ax_g, df_g, c4_p, c8_p, is_cd4_p, ttl_g, rng)

    save_pub_figure(fig7, "ed_fig7")
    print("Rendered fig2, ed_fig1, ed_fig2, ed_fig7.{png,pdf}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--gpu", type=int, default=0)
    p_fit.add_argument("--shard", type=int, default=0)
    p_fit.add_argument("--n-shards", type=int, default=2)
    p_base = sub.add_parser("baselines")
    p_base.add_argument("--gpu", type=int, default=0)
    sub.add_parser("score")
    sub.add_parser("plot")
    args = parser.parse_args()
    if args.cmd == "fit":
        cmd_fit(args.gpu, args.shard, args.n_shards)
    elif args.cmd == "baselines":
        cmd_baselines(args.gpu)
    elif args.cmd == "score":
        cmd_score()
    elif args.cmd == "plot":
        cmd_plot()


if __name__ == "__main__":
    main()
