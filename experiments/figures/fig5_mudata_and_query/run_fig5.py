"""Phase 4 benchmark runner, scorer, and figure renderer for Main Fig. 5."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hdprovi_figs")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anndata as ad
import matplotlib.pyplot as plt
import mudata as md
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr

from common.datasets import ARCHIVE_BENCH, load_dataset
from common.style import (
    DOUBLE_COL_IN,
    OUT_TABLES,
    REPO_ROOT,
    SEEDS,
    add_panel_label,
    apply_nature_style,
    save_pub_figure,
)

CACHE_FIG5_DIR = ARCHIVE_BENCH / "cache_v2" / "fig5_refs"
FALLBACK_FIG5_DIR = REPO_ROOT / "experiments" / "figures" / "output" / "cache" / "fig5_refs"

HELD_OUT_DONORS = ["d201", "d256"]
PARTIAL_DONORS = ["d201", "d212", "d234", "d250"]
RNA_ONLY_DONORS = ["d256", "d273"]

TENX_SETS = {
    "tenx_3p_v3": "5k_pbmc_protein_v3_nextgem",
    "pbmc5p": "sc5p_v2_hs_PBMC_10k",
    "pbmc3p31": "vdj_v1_hs_pbmc3",
    "malt": "malt_10k_protein_v3",
}
MARKERS = [
    "CD3", "CD19", "CD45RA", "CD4", "CD8", "CD14", "CD16", "CD56", "CD25", "CD45RO",
    "CD127", "CD11b", "CD20", "CD27", "CD28", "CD34", "CD62L", "CD69", "CD80", "CD86",
    "CD137", "CD197", "CD274", "HLA-DR",
]
TENX_TABLE = {m: f"{m}_PROT" for m in MARKERS} | {
    "CD278": "CD278 _PROT",
    "PD-1": "CD279_PROT",
    "IgG1": "MouseIgG1kappaisotype_PROT",
    "IgG2a": "MouseIgG2akappaisotype_PROT",
    "IgG2b": "Mouse IgG2bkIsotype_PROT",
}


def _mule_name(col: str) -> str | None:
    x = re.sub(r"^isotype_control_", "", str(col))
    head = x.split("_")[0].replace("CD8a", "CD8")
    return TENX_TABLE.get(head)


def _tile_ambient(ambient, samples: list[str]):
    from hdprovi.preprocessing import AmbientProfile

    n_s = len(samples)
    prof = np.tile(np.asarray(ambient.profile, dtype=np.float64), (n_s, 1))
    l1m = np.tile(np.asarray(ambient.log1p_mean, dtype=np.float64), (n_s, 1))
    l1s = np.tile(np.asarray(ambient.log1p_sd, dtype=np.float64), (n_s, 1))
    dm = np.tile(np.asarray(ambient.dsb_log_mean, dtype=np.float64), (n_s, 1))
    ds = np.tile(np.asarray(ambient.dsb_log_sd, dtype=np.float64), (n_s, 1))
    dc = None if ambient.droplet_counts is None else np.tile(np.asarray(ambient.droplet_counts, dtype=np.float64), (n_s, 1))
    return AmbientProfile(
        feature_names=list(ambient.feature_names),
        profile=prof,
        log1p_mean=l1m,
        log1p_sd=l1s,
        dsb_log_mean=dm,
        dsb_log_sd=ds,
        n_cell_free=int(ambient.n_cell_free),
        settings={"tiled": True},
        droplet_counts=dc,
        index=list(samples),
        index_key="sample",
        n_empty_droplets={s: int(ambient.n_cell_free) for s in samples},
    )


def _pad_ambient(profile, ref_names: list[str]):
    from hdprovi.preprocessing import AmbientProfile

    own = list(profile.feature_names)
    idx = [ref_names.index(n) for n in own]

    def _wide(arr, fill: float):
        v = np.atleast_2d(np.asarray(arr, dtype=float))
        out = np.full((v.shape[0], len(ref_names)), fill, dtype=float)
        out[:, idx] = v
        return out if profile.profile.ndim == 2 else out[0]

    return AmbientProfile(
        feature_names=list(ref_names),
        profile=_wide(profile.profile, 0.0),
        log1p_mean=_wide(profile.log1p_mean, 0.0),
        log1p_sd=_wide(profile.log1p_sd, 1.0),
        dsb_log_mean=_wide(profile.dsb_log_mean, 0.0),
        dsb_log_sd=_wide(profile.dsb_log_sd, 1.0),
        n_cell_free=int(profile.n_cell_free),
        settings={"padded": True},
        droplet_counts=None if profile.droplet_counts is None else _wide(profile.droplet_counts, 0.0),
        index=profile.index,
        index_key=profile.index_key,
        n_empty_droplets=profile.n_empty_droplets,
    )


def _fit_or_load_ref(ad_ref: ad.AnnData, ambient, isotypes: list[str], p_drop: float, name: str):
    import scvi
    import torch

    import hdprovi

    base = CACHE_FIG5_DIR if ARCHIVE_BENCH.exists() else FALLBACK_FIG5_DIR
    r_dir = base / name
    if (r_dir / "model.pt").exists():
        return hdprovi.HDProVI.load(r_dir, adata=ad_ref)

    scvi.settings.seed = SEEDS[0]
    torch.manual_seed(SEEDS[0])
    torch.cuda.manual_seed_all(SEEDS[0])
    ad_fit = ad_ref.copy()
    ad_fit.uns.pop("_scvi_uuid", None)
    hdprovi.HDProVI.setup_anndata(ad_fit, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    if abs(float(p_drop) - 0.15) < 1e-9:
        model = hdprovi.HDProVI(
            ad_fit,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ambient,
            isotype_names=isotypes,
        )
    else:
        from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

        tok = _LOADING_CHECKPOINT.set(True)
        try:
            model = hdprovi.HDProVI(
                ad_fit,
                sample_key="sample",
                protein_noise_model="ambient_isotype",
                ambient_profile=ambient,
                isotype_names=isotypes,
                protein_dropout_rate=p_drop,
            )
        finally:
            _LOADING_CHECKPOINT.reset(tok)
    model.train(max_epochs=150, n_epochs_kl_warmup=100, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    r_dir.mkdir(parents=True, exist_ok=True)
    model.save(r_dir, save_anndata=True, overwrite=True)
    return model


def cmd_run(gpu: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    import hdprovi
    from hdprovi.preprocessing import estimate_adt_ambient

    seed = SEEDS[0]
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    ad_mule, ambient, isotypes, _ = load_dataset("mule")
    stained = ad_mule.obs["sample"].astype(str) != "unstained"
    ad_s = ad_mule[stained].copy()
    ad_s.obs["sample"] = ad_s.obs["sample"].astype(str).astype("category")
    ad_s.obs["batch"] = ad_s.obs["batch"].astype(str).astype("category")

    if not (OUT_TABLES / "fig5_mudata_imputation.tsv").exists():
        # ------------------------------------------------------------------
        # 1. Panel 5a: Native MuData partial-panel & RNA-only integration
        # ------------------------------------------------------------------
        all_prots = list(ad_s.obsm["protein"].columns)
        bio_prots = [p for p in all_prots if p not in isotypes]
        rng = np.random.default_rng(seed)
        heldout_prots = sorted(rng.choice(bio_prots, size=30, replace=False).tolist())
        kept_prots = [p for p in all_prots if p not in heldout_prots]

        donors = sorted(ad_s.obs["sample"].astype(str).unique().tolist())
        by_sample: dict[str, list[str]] = {}
        prot_df = ad_s.obsm["protein"].copy().astype(np.float32)
        s_arr = ad_s.obs["sample"].astype(str).to_numpy()
        for d in donors:
            if d in RNA_ONLY_DONORS:
                by_sample[d] = []
                prot_df.loc[s_arr == d, :] = 0.0
            elif d in PARTIAL_DONORS:
                by_sample[d] = kept_prots
                prot_df.loc[s_arr == d, heldout_prots] = 0.0
            else:
                by_sample[d] = all_prots

        rna_ad = ad.AnnData(X=ad_s.X.copy(), obs=ad_s.obs.copy(), var=ad_s.var.copy())
        prot_ad = ad.AnnData(X=prot_df.to_numpy(dtype=np.float32), obs=pd.DataFrame(index=ad_s.obs_names), var=pd.DataFrame(index=all_prots))
        mdata = md.MuData({"rna": rna_ad, "prot": prot_ad})
        scvi.settings.seed = seed
        torch.manual_seed(seed)
        hdprovi.HDProVI.setup_mudata(mdata, sample_key="sample", batch_key="batch", modalities={"rna_layer": "rna", "protein_layer": "prot"})
        m_mu = hdprovi.HDProVI(
            mdata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ambient,
            isotype_names=isotypes,
            measured_proteins_by_sample=by_sample,
        )
        m_mu.train(max_epochs=120, n_epochs_kl_warmup=80, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
        print("  [fig5] MuData sample_noise_modes_:", dict(list(m_mu.sample_noise_modes_.items())[:6]), flush=True)

        imp = m_mu.get_protein_noise_decomposition(mdata, impute_unmeasured=True, n_draws=15, batch_size=512)["native"]
        true_raw = np.log1p(ad_s.obsm["protein"].astype(float))
        imp_log = np.log1p(imp.astype(float))
        imp_rows = []
        part_mask = np.isin(s_arr, PARTIAL_DONORS)
        rna_mask = np.isin(s_arr, RNA_ONLY_DONORS)
        for p_col in heldout_prots:
            r_p = float(spearmanr(true_raw.loc[part_mask, p_col], imp_log.loc[part_mask, p_col]).statistic)
            imp_rows.append({"regime": "Partial panel (30 held-out)", "protein": p_col, "spearman_rho": r_p})
        for p_col in bio_prots:
            r_r = float(spearmanr(true_raw.loc[rna_mask, p_col], imp_log.loc[rna_mask, p_col]).statistic)
            imp_rows.append({"regime": "RNA-only donors (83 bio)", "protein": p_col, "spearman_rho": r_r})
        pd.DataFrame(imp_rows).to_csv(OUT_TABLES / "fig5_mudata_imputation.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 2. Panel 5b: Modality-dropout alignment (0.15 vs 0.0) on held-out donors
    # ------------------------------------------------------------------
    is_ho = ad_s.obs["sample"].astype(str).isin(HELD_OUT_DONORS).to_numpy()
    ad_ref = ad_s[~is_ho].copy()
    ad_ref.obs["sample"] = ad_ref.obs["sample"].astype(str).astype("category")
    ad_ref.obs["batch"] = ad_ref.obs["batch"].astype(str).astype("category")
    ad_ho = ad_s[is_ho].copy()
    ad_ho.obs["sample"] = ad_ho.obs["sample"].astype(str)
    ad_ho.obs["batch"] = ad_ho.obs["batch"].astype(str)

    ref_015 = _fit_or_load_ref(ad_ref, ambient, isotypes, p_drop=0.15, name="ref_pdrop015")
    ref_000 = _fit_or_load_ref(ad_ref, ambient, isotypes, p_drop=0.0, name="ref_pdrop000")
    amb_ho = _tile_ambient(ambient, HELD_OUT_DONORS)

    if not (OUT_TABLES / "fig5_modality_dropout_alignment.tsv").exists():
        align_rows = []
        for lbl_p, ref_m in (("p_drop=0.15 (default)", ref_015), ("p_drop=0.0", ref_000)):
            prep_c = hdprovi.HDProVI.prepare_query_anndata(ad_ho, ref_m)
            q_cite = hdprovi.HDProVI.load_query_data(prep_c, ref_m, ambient_profile=amb_ho)
            q_cite.train(max_epochs=30, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
            u_c = q_cite.get_latent_representation(give_z=False)
            ood_c = q_cite.get_query_ood_diagnostics()

            ad_ho_rna = ad_ho.copy()
            del ad_ho_rna.obsm["protein"]
            prep_r = hdprovi.HDProVI.prepare_query_anndata(ad_ho_rna, ref_m)
            q_rna = hdprovi.HDProVI.load_query_data(prep_r, ref_m, ambient_profile=None)
            q_rna.train(max_epochs=30, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
            u_r = q_rna.get_latent_representation(give_z=False)
            ood_r = q_rna.get_query_ood_diagnostics()

            l2 = np.linalg.norm(u_c - u_r, axis=1)
            cos = np.sum(u_c * u_r, axis=1) / np.clip(np.linalg.norm(u_c, axis=1) * np.linalg.norm(u_r, axis=1), 1e-8, None)
            align_rows.append(
                {
                    "arm": lbl_p,
                    "u_l2_mean": float(np.mean(l2)),
                    "u_l2_sd": float(np.std(l2, ddof=1)),
                    "cosine_mean": float(np.mean(cos)),
                    "ood_cite_pct": 100.0 * float(ood_c["is_ood"].mean()),
                    "ood_rna_pct": 100.0 * float(ood_r["is_ood"].mean()),
                }
            )
        pd.DataFrame(align_rows).to_csv(OUT_TABLES / "fig5_modality_dropout_alignment.tsv", sep="\t", index=False)

    # ------------------------------------------------------------------
    # 3. Panels 5c & 5d: Cross-chemistry 10x queries + MALT OOD positive control
    # ------------------------------------------------------------------
    ref_sd = {k: v.detach().cpu().clone() for k, v in ref_015.module.state_dict().items()}
    n_ref = len(ref_015.sample_order)
    ref_prots = list(ad_ref.obsm["protein"].columns)
    raw_10x = ARCHIVE_BENCH / "raw_10x"
    ood_rows = []
    drift_audit = {}

    prep_h = hdprovi.HDProVI.prepare_query_anndata(ad_ho, ref_015)
    q_h = hdprovi.HDProVI.load_query_data(prep_h, ref_015, ambient_profile=amb_ho)
    q_h.train(max_epochs=30, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    ood_h = q_h.get_query_ood_diagnostics()
    ood_h["dataset"] = "mule_heldout_donors"
    ood_h["celltypist"] = ad_ho.obs["celltypist"].astype(str).reindex(ood_h.index).fillna("Unknown").to_numpy()
    ood_h["is_b_cell"] = ood_h["celltypist"].str.contains("B cell", case=False, na=False)
    ood_rows.append(ood_h[["dataset", "knn_distance_to_ref", "distance_ratio", "is_ood", "support_tier", "celltypist", "is_b_cell"]])

    for ds_key, pref in TENX_SETS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            filt = sc.read_10x_h5(raw_10x / f"{pref}_filtered_feature_bc_matrix.h5", gex_only=False)
            raw = sc.read_10x_h5(raw_10x / f"{pref}_raw_feature_bc_matrix.h5", gex_only=False)
        filt.var_names_make_unique()
        raw.var_names_make_unique()

        ab = filt[:, filt.var["feature_types"] == "Antibody Capture"]
        mapped = {v: _mule_name(v) for v in ab.var_names}
        keep_ab = [v for v in ab.var_names if mapped[v]]
        prot_q = pd.DataFrame(ab[:, keep_ab].X.toarray(), index=filt.obs_names, columns=[mapped[v] for v in keep_ab])

        q_ad = filt[:, filt.var["feature_types"] == "Gene Expression"].copy()
        q_ad.obsm["protein"] = prot_q
        q_ad.obs["sample"] = ds_key
        q_ad.obs["batch"] = ds_key

        raw_names = [mapped[v] if (t == "Antibody Capture" and v in mapped and mapped[v]) else v for v, t in zip(raw.var_names, raw.var["feature_types"], strict=True)]
        adt_feats = [mapped[v] for v in keep_ab]
        amb_q = estimate_adt_ambient(
            raw.X,
            raw_barcodes=raw.obs_names.to_numpy(),
            cell_barcodes=filt.obs_names.to_numpy(),
            feature_names=raw_names,
            adt_features=adt_feats,
        )
        padded_amb = _pad_ambient(amb_q, ref_prots)

        prep_q = hdprovi.HDProVI.prepare_query_anndata(q_ad, ref_015)
        qm = hdprovi.HDProVI.load_query_data(prep_q, ref_015, ambient_profile=padded_amb)
        qm.train(max_epochs=30, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)

        # Reference freeze audit: separate trainable parameters from non-trainable buffers
        ref_param_names = set(dict(ref_015.module.named_parameters()).keys())
        param_diffs = {}
        buf_diffs = {}
        for k, v in qm.module.state_dict().items():
            if k not in ref_sd:
                continue
            v_c, r_c = v.detach().cpu(), ref_sd[k]
            if v_c.shape != r_c.shape:
                if v_c.ndim == 0 or v_c.shape[1:] != r_c.shape[1:] or v_c.shape[0] < r_c.shape[0]:
                    continue
                v_c = v_c[: r_c.shape[0]]
            d_val = float(torch.max(torch.abs(v_c.float() - r_c.float())).item()) if v_c.numel() else 0.0
            if k in ref_param_names:
                param_diffs[k] = d_val
            else:
                buf_diffs[f"buffer:{k}"] = d_val
        n_ref_buffers = {name: buf.detach().cpu() for name, buf in ref_015.module.named_buffers()}
        for name, buf in qm.module.named_buffers():
            if name in n_ref_buffers and f"buffer:{name}" not in buf_diffs and buf.ndim >= 1 and buf.shape[0] >= n_ref_buffers[name].shape[0] and buf.shape[1:] == n_ref_buffers[name].shape[1:]:
                buf_diffs[f"buffer:{name}"] = float(torch.max(torch.abs(buf.detach().cpu()[: n_ref_buffers[name].shape[0]].float() - n_ref_buffers[name].float())).item())
        worst_param = max(param_diffs, key=param_diffs.get) if param_diffs else ""
        worst_buf = max(buf_diffs, key=buf_diffs.get) if buf_diffs else ""
        drift_audit[ds_key] = {
            "n_trainable_params_compared": len(param_diffs),
            "max_trainable_param_diff": param_diffs[worst_param] if worst_param else 0.0,
            "worst_trainable_param": worst_param,
            "n_buffers_compared": len(buf_diffs),
            "max_buffer_diff": buf_diffs[worst_buf] if worst_buf else 0.0,
            "worst_buffer": worst_buf,
            "n_shared_proteins": len(adt_feats),
        }

        ood = qm.get_query_ood_diagnostics()
        ad_prep, _, _, _ = load_dataset(ds_key)
        ct_map = ad_prep.obs["celltypist"].astype(str).reindex(ood.index).fillna("Unknown")
        ood["dataset"] = ds_key
        ood["celltypist"] = ct_map.to_numpy()
        ood["is_b_cell"] = ood["celltypist"].str.contains("B cell", case=False, na=False)
        ood_rows.append(ood[["dataset", "knn_distance_to_ref", "distance_ratio", "is_ood", "support_tier", "celltypist", "is_b_cell"]])
        print(f"  [fig5] query {ds_key}: n={len(ood)}, severe_ood={(ood['support_tier'] == 'severe_ood').mean():.3f}", flush=True)

    pd.concat(ood_rows, ignore_index=True).to_csv(OUT_TABLES / "fig5_query_ood_tiers.tsv", sep="\t", index=False)
    (OUT_TABLES / "fig5_ref_freeze_audit.json").write_text(json.dumps(drift_audit, indent=2))
    print("Saved all Phase 4 tables to", OUT_TABLES, flush=True)


def cmd_plot() -> None:
    apply_nature_style()
    imp = pd.read_csv(OUT_TABLES / "fig5_mudata_imputation.tsv", sep="\t")
    aln = pd.read_csv(OUT_TABLES / "fig5_modality_dropout_alignment.tsv", sep="\t")
    ood = pd.read_csv(OUT_TABLES / "fig5_query_ood_tiers.tsv", sep="\t")

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_IN, 5.6), constrained_layout=True)
    for idx_p, ax_p in enumerate(axes.flat):
        add_panel_label(ax_p, chr(ord("a") + idx_p))

    # 5a: MuData partial-panel & RNA-only imputation
    ax_a = axes[0, 0]
    regimes = ["Partial panel (30 held-out)", "RNA-only donors (83 bio)"]
    vals_a = [imp.loc[imp["regime"] == r, "spearman_rho"].dropna().to_numpy() for r in regimes]
    bp = ax_a.boxplot(vals_a, tick_labels=["Partial panel\n(30 held-out)", "RNA-only donors\n(83 bio)"], widths=0.45, patch_artist=True, showfliers=False)
    for p, c in zip(bp["boxes"], ["#0072B2", "#56B4E9"], strict=True):
        p.set_facecolor(c)
        p.set_alpha(0.85)
    for i, v in enumerate(vals_a, 1):
        ax_a.text(i, np.median(v) + 0.03, f"med {np.median(v):.2f}", ha="center", va="bottom", fontsize=5.0)
    ax_a.set_ylim(0, 1.05)
    ax_a.set_ylabel("Spearman ρ, imputed vs. raw ADT\n(raw is noisy: lower bound)")
    ax_a.set_title("Native MuData partial-panel imputation")
    ax_a.grid(True, axis="y")

    # 5b: Modality-dropout alignment (p_drop=0.15 vs 0.0)
    ax_b = axes[0, 1]
    x_b = np.arange(len(aln))
    ax_b.bar(x_b - 0.18, aln["u_l2_mean"], yerr=aln["u_l2_sd"], width=0.34, color="#0072B2", label="||u_CITE - u_RNA||₂", capsize=2)
    ax_b2 = ax_b.twinx()
    ax_b2.bar(x_b + 0.18, np.abs(aln["ood_cite_pct"] - aln["ood_rna_pct"]), width=0.34, color="#D55E00", label="|OOD_CITE - OOD_RNA| (%)")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(aln["arm"], fontsize=5.2)
    ax_b.set_ylabel("Latent u L2 gap")
    ax_b2.set_ylabel("OOD gap (%)")
    ax_b.set_ylim(0, 0.78)
    ax_b2.set_ylim(0, 3.6)
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, fontsize=4.6, loc="upper left")
    ax_b.set_title("Modality-dropout CITE / RNA alignment")
    ax_b.grid(True, axis="y")

    # 5c: support-tier shares per query set, ordered from within-study to dissociated tumour
    ax_c = axes[1, 0]
    ds_order = ["mule_heldout_donors", "pbmc5p", "pbmc3p31", "tenx_3p_v3", "malt"]
    ds_lbl = ["Mulè held-out\ndonors", "10x 5' v2", "10x 3' v3.1", "10x 3' v3", "MALT tumor"]
    tiers = ["in_support", "moderate_shift", "severe_ood"]
    tier_cols = {"in_support": "#009E73", "moderate_shift": "#E69F00", "severe_ood": "#D55E00"}
    bottoms = np.zeros(len(ds_order))
    x_c = np.arange(len(ds_order))
    for t_n in tiers:
        ys = np.array([100.0 * float((ood.loc[ood["dataset"] == d, "support_tier"] == t_n).mean()) for d in ds_order])
        ax_c.bar(x_c, ys, bottom=bottoms, width=0.6, color=tier_cols[t_n], label=t_n)
        bottoms += ys
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(ds_lbl, fontsize=4.6)
    ax_c.set_ylim(0, 124)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_ylabel("Query cells (%)")
    ax_c.set_title("Support tiers per query set")
    ax_c.legend(fontsize=4.8, loc="upper center", ncol=3)
    ax_c.grid(True, axis="y")

    # 5d: distance ratio per query set (median and IQR); it grows with study, chemistry and tissue shift
    ax_d = axes[1, 1]
    parts = [ood.loc[ood["dataset"] == d, "distance_ratio"].to_numpy() for d in ds_order]
    bp_d = ax_d.boxplot(parts, tick_labels=ds_lbl, widths=0.5, patch_artist=True, showfliers=False, whis=(5, 95))
    for p_, c_ in zip(bp_d["boxes"], ["#009E73", "#56B4E9", "#56B4E9", "#56B4E9", "#D55E00"], strict=True):
        p_.set_facecolor(c_)
        p_.set_alpha(0.85)
    for i, v in enumerate(parts, 1):
        ax_d.text(i + 0.3, np.median(v), f"{np.median(v):.2f}", ha="left", va="center", fontsize=4.6)
    ax_d.axhline(1.0, color="#666666", ls=":", lw=0.7, label="reference 95% quantile")
    ax_d.axhline(1.5, color="#D55E00", ls="--", lw=0.7, label="severe_ood (1.5x)")
    ax_d.set_ylim(0.5, 3.4)
    ax_d.tick_params(axis="x", labelsize=4.6)
    ax_d.set_ylabel("OOD distance ratio")
    ax_d.set_title("Domain-shift monitor (5th to 95th percentile whiskers)")
    ax_d.legend(fontsize=4.6, loc="upper left")
    ax_d.set_xlim(0.4, len(parts) + 0.9)
    ax_d.grid(True, axis="y")

    save_pub_figure(fig, "fig5")
    print("Rendered fig5.{png,pdf}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--gpu", type=int, default=0)
    sub.add_parser("plot")
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.gpu)
    elif args.cmd == "plot":
        cmd_plot()


if __name__ == "__main__":
    main()
