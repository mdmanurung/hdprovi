"""Phase 3 benchmark runner, scorer, and figure renderer for Main Fig. 4 & ED Figs. 4, 5."""

from __future__ import annotations

import argparse
import textwrap
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS for the invariance checks
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_hdprovi_figs")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, ttest_ind

from common.datasets import ARCHIVE_BENCH, load_dataset
from common.pseudobulk_de import pseudobulk_de
from common.style import (
    DOUBLE_COL_IN,
    OUT_TABLES,
    REPO_ROOT,
    SEEDS,
    add_panel_label,
    apply_nature_style,
    save_pub_figure,
)

CACHE_FIG4_DIR = ARCHIVE_BENCH / "cache_v2" / "fig4_cohort"
FALLBACK_FIG4_DIR = REPO_ROOT / "experiments" / "figures" / "output" / "cache" / "fig4_cohort"


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def _fit_or_load_mule_stained(gpu: int = 0):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    import hdprovi

    adata, ambient, isotypes, _ = load_dataset("mule")
    stained = adata.obs["sample"].astype(str) != "unstained"
    ad_s = adata[stained].copy()
    ad_s.obs["sample"] = ad_s.obs["sample"].astype(str).astype("category")
    ad_s.obs["batch"] = ad_s.obs["batch"].astype(str).astype("category")
    ad_s.uns.pop("_scvi_uuid", None)

    base = CACHE_FIG4_DIR if ARCHIVE_BENCH.exists() else FALLBACK_FIG4_DIR
    m_dir = base / "mule_stained"
    if (m_dir / "model.pt").exists():
        model = hdprovi.HDProVI.load(m_dir, adata=ad_s)
        return model, ad_s, isotypes

    scvi.settings.seed = SEEDS[0]
    torch.manual_seed(SEEDS[0])
    torch.cuda.manual_seed_all(SEEDS[0])
    hdprovi.HDProVI.setup_anndata(ad_s, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = hdprovi.HDProVI(ad_s, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=ambient, isotype_names=isotypes)
    model.train(max_epochs=150, n_epochs_kl_warmup=100, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    m_dir.mkdir(parents=True, exist_ok=True)
    model.save(m_dir, save_anndata=True, overwrite=True)
    return model, ad_s, isotypes


def _fit_or_load_sim_realistic(gpu: int = 0):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    import hdprovi

    adata, ambient, isotypes, extra = load_dataset("sim_realistic", data_seed=301)
    ad_s = adata.copy()
    ad_s.uns.pop("_scvi_uuid", None)
    base = CACHE_FIG4_DIR if ARCHIVE_BENCH.exists() else FALLBACK_FIG4_DIR
    m_dir = base / "sim_realistic_s301"
    if (m_dir / "model.pt").exists():
        model = hdprovi.HDProVI.load(m_dir, adata=ad_s)
        return model, ad_s, extra

    scvi.settings.seed = SEEDS[0]
    torch.manual_seed(SEEDS[0])
    torch.cuda.manual_seed_all(SEEDS[0])
    hdprovi.HDProVI.setup_anndata(ad_s, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = hdprovi.HDProVI(ad_s, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=ambient, isotype_names=isotypes)
    model.train(max_epochs=150, n_epochs_kl_warmup=100, accelerator="gpu", devices=1, batch_size=256, enable_progress_bar=False)
    m_dir.mkdir(parents=True, exist_ok=True)
    model.save(m_dir, save_anndata=True, overwrite=True)
    return model, ad_s, extra


def _null_split_table(model, ad_s, idx, X_log, keep_genes, ids_6k, splits, design: str, seed: int) -> pd.DataFrame:
    """Donor-label null splits: HDProVI DE (EB-t and bootstrap) and cell-level Wilcoxon."""
    donors_meta = ad_s.obs.drop_duplicates("sample").set_index("sample")
    rows = []
    for it, (g1, g2) in enumerate(splits):
        r05 = model.differential_expression(
            group1=g1, group2=g2, indices=idx, switched_off_proteins=[], random_state=seed
        )
        m1, m2 = np.isin(ids_6k, g1), np.isin(ids_6k, g2)
        p_wil = mannwhitneyu(X_log[m1][:, keep_genes], X_log[m2][:, keep_genes], axis=0, alternative="two-sided").pvalue
        # log2 fold change of the group means on the CP10k scale; the same |LFC| >= 0.5 cutoff HDProVI uses as delta
        lfc = (X_log[m1][:, keep_genes].mean(axis=0) - X_log[m2][:, keep_genes].mean(axis=0)) / np.log(2)
        sig = _bh_fdr(p_wil) < 0.05
        rows.append(
            {
                "split_design": design,
                "perm": it,
                "male_diff": int((donors_meta.loc[g1, "sex"] == "M").sum() - (donors_meta.loc[g2, "sex"] == "M").sum()),
                "rna_hits_eb": int(r05["rna"]["is_de_eb"].sum()),
                "rna_hits_pc05": int(r05["rna"]["is_de_fdr"].sum()),
                "rna_hits_wilcoxon": int(sig.sum()),
                "rna_hits_wilcoxon_lfc": int((sig & (np.abs(lfc) >= 0.5)).sum()),
                "protein_hits_eb": int(r05["protein"]["is_de_eb"].sum()),
                "protein_hits_pc05": int(r05["protein"]["is_de_fdr"].sum()),
            }
        )
        if (it + 1) % 20 == 0:
            print(f"  [fig4] null DE {design} {it + 1}/{len(splits)}", flush=True)
    return pd.DataFrame(rows)


def _sex_stratified_splits(donors_meta: pd.DataFrame, n: int, seed: int) -> list[tuple[list, list]]:
    """10-vs-10 donor splits that keep the sex mix within one donor of balance; the extra male alternates between groups."""
    rng = np.random.default_rng(seed + 1)
    males = sorted(donors_meta.index[donors_meta["sex"] == "M"])
    females = sorted(donors_meta.index[donors_meta["sex"] == "F"])
    n_half = len(donors_meta) // 2
    out = []
    for it in range(n):
        m, f = rng.permutation(males).tolist(), rng.permutation(females).tolist()
        n_m1 = len(m) // 2 + (it % 2 if len(m) % 2 else 0)
        out.append((m[:n_m1] + f[: n_half - n_m1], m[n_m1:] + f[n_half - n_m1 :]))
    return out


def _invariance_checks(model, idx, seed: int) -> dict:
    """Philox counterfactual draws: same cells under another batch size, another row order, and a repeat."""
    import torch

    out: dict = {"n_cells": int(len(idx))}
    # Default GPU kernels first: batch size 64 against 256, which can differ in the last float digits
    torch.use_deterministic_algorithms(False)
    a0 = model.sample_counterfactual_expression(indices=idx, batch_size=64, random_state=seed)
    b0 = model.sample_counterfactual_expression(indices=idx, batch_size=256, random_state=seed)
    for var in a0.data_vars:
        out[f"default_kernels/batch_size_256/{var}/max_abs_diff"] = float(np.nanmax(np.abs(a0[var].values.astype(np.float64) - b0[var].sel(cell_name=a0["cell_name"]).values.astype(np.float64))))
        out[f"default_kernels/{var}/max_abs_value"] = float(np.nanmax(np.abs(a0[var].values)))
    del a0, b0
    torch.use_deterministic_algorithms(True, warn_only=True)
    out["deterministic_cublas"] = True
    base = model.sample_counterfactual_expression(indices=idx, batch_size=64, random_state=seed)
    perm = np.random.default_rng(seed).permutation(len(idx))
    calls = {
        "batch_size_256": dict(indices=idx, batch_size=256),
        "repeat_same_call": dict(indices=idx, batch_size=64),
        "row_order_permuted": dict(indices=idx[perm], batch_size=64),
    }
    for name, kw in calls.items():
        other = model.sample_counterfactual_expression(random_state=seed, **kw)
        for var in base.data_vars:
            a = np.asarray(base[var].values, dtype=np.float64)
            b = np.asarray(other[var].sel(cell_name=base["cell_name"]).values, dtype=np.float64)  # align cells by name
            out[f"{name}/{var}/max_abs_diff"] = float(np.nanmax(np.abs(a - b)))
            out[f"{name}/{var}/max_abs_value"] = float(np.nanmax(np.abs(a)))
        del other
    return out


def _design_row(case: str, check: str, call) -> dict:
    """Run one check for real and report what it returned or raised."""
    try:
        res = call()
    except ValueError as exc:
        return {"case": case, "check": check, "status": "RAISED", "n_flags": 1, "flag_codes": type(exc).__name__, "detail": str(exc)[:400]}
    if hasattr(res, "flags_frame"):
        codes = sorted(res.flags_frame()["code"].unique().tolist())
        status = getattr(res, "model_status", "FAIL" if res.has_failures else "WARN" if res.has_warnings else "PASS")
        tab = ", ".join(f"{k}: {len(v)} rows" for k, v in res.tables.items() if len(v)) or "no tables"
        return {"case": case, "check": check, "status": status, "n_flags": len(res.flags), "flag_codes": ";".join(codes), "detail": f"switched_off={len(res.switched_off_proteins)}; {tab}"[:400]}
    aliased = bool(res["batch_aliased"].any()) if "batch_aliased" in res.columns else False
    return {"case": case, "check": check, "status": "FLAGGED" if aliased else "PASS", "n_flags": int(aliased), "flag_codes": "batch_aliased" if aliased else "", "detail": f"n_samples={int(res['n_samples'].iloc[0])}"}


def cmd_run(gpu: int) -> None:
    import hdprovi
    from hdprovi.diagnostics import check_donor_ppc, check_protein_collapse, check_seed_stability

    seed = SEEDS[0]
    model, ad_s, isotypes = _fit_or_load_mule_stained(gpu=gpu)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    donors_meta = ad_s.obs.drop_duplicates("sample").set_index("sample")[["age_group", "sex", "batch"]]
    ids = ad_s.obs["sample"].astype(str).to_numpy()
    ct = ad_s.obs["celltypist"].astype(str).to_numpy()

    # 1-2. Divergence, embedding, PERMANOVA, audit and half-split null
    if not (OUT_TABLES / "fig4_sample_embedding.tsv").exists():
        div = model.get_sample_divergence(random_state=seed)
        emb = model.get_sample_embedding(divergence=div, n_components=2, n_bootstrap=10)
        emb.join(donors_meta).to_csv(OUT_TABLES / "fig4_sample_embedding.tsv", sep="\t")
        perm = model.sample_group_test("age_group", divergence=div, adata=ad_s, n_permutations=999)
        pd.DataFrame([{"contrast": "age_group", "r2": float(perm["permanova"]["R2"]), "p_value": float(perm["permanova"]["pvalue"])}]).to_csv(OUT_TABLES / "fig4_group_test.tsv", sep="\t", index=False)
        audit = model.audit_sample_effects(adata=ad_s, random_state=seed)
        pd.DataFrame([{"between_sample": float(audit["between_sample_median"]), "within_sample_null": float(audit["within_sample_floor_median"]), "snr": float(audit["signal_to_noise_ratio"])}]).to_csv(OUT_TABLES / "fig4_audit_snr.tsv", sep="\t", index=False)
    if not (OUT_TABLES / "fig4_decompose_null.tsv").exists():
        z = model.get_latent_representation(give_z=True)
        rng = np.random.default_rng(seed)
        dec_rows = []
        for s in sorted(np.unique(ids)):
            rows = rng.permutation(np.flatnonzero(ids == s))
            half = np.where(np.arange(len(rows)) < len(rows) // 2, "A", "B")
            d = hdprovi.decompose_sample_divergence(z[rows], half, ct[rows], random_state=seed)
            dec_rows.append({"donor": s, "method": "knn", "composition": float(d.composition[0, 1]), "cell_state": float(d.cell_state[0, 1]), "total_kl": float(d.composition[0, 1] + d.cell_state[0, 1])})
        pd.DataFrame(dec_rows).to_csv(OUT_TABLES / "fig4_decompose_null.tsv", sep="\t", index=False)

    # 3. Aging DA: 19 single-batch donors (d209 excluded), v4.2.0 QLF-NB + TMM continuous age adjusted for sex + batch
    da_samples = [d for d in model.sample_order if d != "d209"]
    da_df = model.differential_abundance_test(
        "age", "celltypist", adata=ad_s, sample_subset=da_samples, covariates=["sex", "batch"], method="qlf_nb", normalization="tmm"
    )
    da_df.to_csv(OUT_TABLES / "fig4_aging_da.tsv", sep="\t")
    sex_by_age = pd.crosstab(donors_meta.loc[donors_meta.index != "d209", "age_group"], donors_meta.loc[donors_meta.index != "d209", "sex"])
    sex_by_age.to_csv(OUT_TABLES / "fig4_aging_design_balance.tsv", sep="\t")

    # 4. Null DE: the 100 random splits of the 12-18 run are kept whole, plus 100 sex-stratified splits; none is dropped
    idx_6k = np.sort(np.random.default_rng(seed).choice(ad_s.n_obs, size=min(6000, ad_s.n_obs), replace=False))
    X_raw = ad_s.X.toarray() if hasattr(ad_s.X, "toarray") else np.asarray(ad_s.X)
    lib = np.clip(X_raw.sum(axis=1, keepdims=True), 1.0, None)
    X_log = np.log1p(X_raw[idx_6k] / lib[idx_6k] * 1e4)
    keep_genes = np.flatnonzero((X_raw[idx_6k] > 0).mean(axis=0) >= 0.05)
    names = sorted(donors_meta.index.tolist())
    rng_null = np.random.default_rng(seed)
    random_splits = []
    for _ in range(100):
        p = rng_null.permutation(names).tolist()
        random_splits.append((p[:10], p[10:]))
    strat_splits = _sex_stratified_splits(donors_meta, 100, seed)
    null_all = pd.concat(
        [
            _null_split_table(model, ad_s, idx_6k, X_log, keep_genes, ids[idx_6k], random_splits, "random", seed),
            _null_split_table(model, ad_s, idx_6k, X_log, keep_genes, ids[idx_6k], strat_splits, "sex_stratified", seed),
        ]
    )
    null_all.to_csv(OUT_TABLES / "fig4_de_null_100.tsv", sep="\t", index=False)

    # 5. Sex positive control in CD4 T cells against edgeR and PyDESeq2 on the exported donor pseudobulk
    ct_name = "Tcm/Naive helper T cells"
    de_sex = model.differential_expression(group_key="sex", group1="F", group2="M", cell_type_key="celltypist", cell_type=ct_name, random_state=seed)
    pb = model.export_pseudobulk(cell_type_key="celltypist", min_cells=10)[ct_name]
    pb_counts = pd.DataFrame(pb.X.toarray() if hasattr(pb.X, "toarray") else np.asarray(pb.X), index=pb.obs_names, columns=pb.var_names)
    grp = pb.obs["sex"].astype(str).map({"M": "1_M", "F": "2_F"})  # F vs M, as the HDProVI contrast
    sex_merged = de_sex["rna"].copy()
    for engine, tag in (("edger", "edger"), ("pydeseq2", "pydeseq2")):
        res = pseudobulk_de(pb_counts, grp, engine)
        sex_merged = sex_merged.join(res.rename(columns={"log2fc": f"{tag}_log2fc", "pvalue": f"{tag}_pvalue", "fdr": f"{tag}_fdr"}), how="left")
    sex_merged.to_csv(OUT_TABLES / "fig4_sex_de.tsv", sep="\t")

    # 6. Philox counterfactual invariance on deterministic cuBLAS: batch size, row order, repeat
    (OUT_TABLES / "fig4_philox_invariance.json").write_text(json.dumps(_invariance_checks(model, idx_6k[:96], seed), indent=2))

    # 7. ED4: every row runs the check it names
    ad_scr = ad_s[:1000].copy()
    ad_scr.obsm["protein"] = ad_scr.obsm["protein"].copy()
    ad_scr.obsm["protein"][isotypes] = ad_scr.obsm["protein"][isotypes].to_numpy() * 25.0 + 50.0
    ad_zero = ad_s[:1000].copy()
    ad_zero.obsm["protein"] = ad_zero.obsm["protein"].copy()
    cd3 = [c for c in ad_zero.obsm["protein"].columns if str(c).startswith("CD3_")][0]
    ad_zero.obsm["protein"][cd3] = 0.0
    ad_nobridge = ad_s[ad_s.obs["sample"] != "d209"].copy()
    ad_conf = ad_nobridge[ad_nobridge.obs["sample"].isin(["d201", "d212", "d215", "d229"])].copy()
    ad_conf.obs["conf_batch"] = ad_conf.obs["age_group"].astype(str)
    ppc_cells = pd.DataFrame({"s": ids, "c": ct}).groupby(["s", "c"], observed=True).head(3).index.to_numpy()  # 3 cells per donor and type
    ad_ppc = ad_s[ppc_cells].copy()
    rng_seed = np.random.default_rng(0)
    noise_embeddings = {s_: rng_seed.normal(size=(500, 10)) for s_ in range(3)}
    ed4_rows = [
        _design_row("Clean Mulè cohort", "run_diagnostics", lambda: model.run_diagnostics(adata=ad_s, cell_type_key="celltypist")),
        _design_row("Bridge donor d209 (2 batches)", "check_design", lambda: hdprovi.check_design(ad_s, covariate_keys="age_group", sample_key="sample", batch_key="batch")),
        _design_row("Isotype counts x25 + 50", "run_diagnostics", lambda: model.run_diagnostics(adata=ad_scr, include_ppc=False)),
        _design_row("CD3 counts set to 0", "check_protein_collapse", lambda: check_protein_collapse(model, ad_zero, n_draws=3, batch_size=512)),
        _design_row("Batch-confounded subset", "check_design", lambda: hdprovi.check_design(ad_conf, covariate_keys="age_group", sample_key="sample", batch_key="conf_batch")),
        _design_row("3 cells per donor and cell type", "check_donor_ppc (ppc_min_cells_per_stratum)", lambda: check_donor_ppc(model, ad_ppc, group_key="celltypist", n_draws=3, batch_size=512)),
        _design_row("Unrelated random embeddings (3 seeds)", "check_seed_stability", lambda: check_seed_stability(noise_embeddings)),
    ]
    pd.DataFrame(ed4_rows).to_csv(OUT_TABLES / "ed4_diagnostics_gallery.tsv", sep="\t", index=False)

    # 8. ED5: planted donor program, case = high-level donors, control = low-level donors, balanced over stim/ctrl
    sim_model, ad_sim, extra = _fit_or_load_sim_realistic(gpu=gpu)
    prog_genes = set(extra["truth"]["donor_program_genes"])
    lv = extra["truth"]["donor_levels"]
    prog_ct = str(extra["truth"]["donor_program_cell_type"])
    ed5_rows = []
    for n_per in (4, 6, 8):
        k = n_per // 2  # per condition, so condition never separates the two groups
        case = [d for c in sorted(lv["condition"].unique()) for d in lv[lv["condition"] == c].sort_values("level", ascending=False, kind="stable").index[:k]]
        ctrl = [d for c in sorted(lv["condition"].unique()) for d in lv[lv["condition"] == c].sort_values("level", kind="stable").index[:k]]
        case, ctrl = [str(d) for d in case], [str(d) for d in ctrl]
        rna_s = sim_model.differential_expression(group1=case, group2=ctrl, cell_type_key="cell_type", cell_type=prog_ct, delta=0.2, n_bootstrap=250, random_state=seed)["rna"]
        for lbl_h, col_h in (("HDProVI EB-t", "is_de_eb"), ("HDProVI pc=0.5", "is_de_fdr")):
            called = set(rna_s.index[rna_s[col_h]])
            ed5_rows.append({"method": lbl_h, "n_donors_per_group": n_per, "pseudocount": 0.5, "tpr_planted_de": len(called & prog_genes) / max(len(prog_genes), 1), "empirical_fdp": len(called - prog_genes) / max(len(called), 1), "n_called": len(called)})
        pb_sim = sim_model.export_pseudobulk(cell_type_key="cell_type", min_cells=10)[prog_ct]
        pb_c = pd.DataFrame(pb_sim.X.toarray() if hasattr(pb_sim.X, "toarray") else np.asarray(pb_sim.X), index=pb_sim.obs_names, columns=pb_sim.var_names)
        keep = pb_c.index.isin(case + ctrl)
        grp_sim = pd.Series(np.where(pb_c.index[keep].isin(case), "2_case", "1_ctrl"), index=pb_c.index[keep])
        for engine, lbl in (("edger", "edgeR pseudobulk"), ("pydeseq2", "PyDESeq2 pseudobulk")):
            res = pseudobulk_de(pb_c[keep], grp_sim, engine)
            called = set(res.index[(res["fdr"] < 0.05) & (res["log2fc"].abs() >= 0.2)])  # same effect-size floor as delta=0.2
            ed5_rows.append({"method": lbl, "n_donors_per_group": n_per, "pseudocount": np.nan, "tpr_planted_de": len(called & prog_genes) / max(len(prog_genes), 1), "empirical_fdp": len(called - prog_genes) / max(len(called), 1), "n_called": len(called)})
    pd.DataFrame(ed5_rows).to_csv(OUT_TABLES / "ed5_de_power_fdr.tsv", sep="\t", index=False)
    print("Saved all Phase 3 tables to", OUT_TABLES, flush=True)


def cmd_plot() -> None:
    apply_nature_style()
    emb = pd.read_csv(OUT_TABLES / "fig4_sample_embedding.tsv", sep="\t", index_col=0)
    gt = pd.read_csv(OUT_TABLES / "fig4_group_test.tsv", sep="\t").iloc[0]
    audit = pd.read_csv(OUT_TABLES / "fig4_audit_snr.tsv", sep="\t").iloc[0]
    dec = pd.read_csv(OUT_TABLES / "fig4_decompose_null.tsv", sep="\t")
    da = pd.read_csv(OUT_TABLES / "fig4_aging_da.tsv", sep="\t", index_col=0)
    null_df = pd.read_csv(OUT_TABLES / "fig4_de_null_100.tsv", sep="\t")
    sex_df = pd.read_csv(OUT_TABLES / "fig4_sex_de.tsv", sep="\t", index_col=0)
    ed4 = pd.read_csv(OUT_TABLES / "ed4_diagnostics_gallery.tsv", sep="\t").fillna("")
    ed5 = pd.read_csv(OUT_TABLES / "ed5_de_power_fdr.tsv", sep="\t")

    # Main Fig. 4: 2 x 3
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE_COL_IN, 5.4), constrained_layout=True)
    for idx_p, ax_p in enumerate(axes.flat):
        add_panel_label(ax_p, chr(ord("a") + idx_p))

    # 4a: sample MDS by age group; each point is one donor
    ax_a = axes[0, 0]
    for grp, col in (("young", "#0072B2"), ("old", "#D55E00")):
        sub = emb[emb["age_group"] == grp]
        ax_a.scatter(sub.iloc[:, 0], sub.iloc[:, 1], c=col, s=30, label=f"{grp} (n={len(sub)})", edgecolor="white", lw=0.5)
    ax_a.set_xlabel("Sample MDS 1")
    ax_a.set_ylabel("Sample MDS 2")
    ax_a.set_title(f"PERMANOVA R²={gt['r2']:.2f}, p={gt['p_value']:.3f}\nbetween/within SNR={audit['snr']:.0f}x", fontsize=6, pad=6)
    ax_a.legend(fontsize=5.0)
    ax_a.grid(True)

    # 4b: aging differential abundance, v4.2.0 QLF-NB + TMM adjusted for sex + batch (d209 left out)
    ax_b = axes[0, 1]
    p_col = next(c for c in ("padj", "fdr", "p_adj", "pvalue") if c in da.columns)
    top = da.sort_values(p_col).head(10).iloc[::-1]
    stat_col = next(c for c in ("log2fc", "statistic", "effect", "log_enrichment") if c in da.columns)
    is_cont = "design" in da.columns and str(da["design"].iloc[0]) == "continuous"
    ax_b.barh(np.arange(len(top)), top[stat_col], color=np.where(top[p_col] < 0.05, "#D55E00", "#BBBBBB"), height=0.65)
    ax_b.set_yticks(np.arange(len(top)))
    ax_b.set_yticklabels([textwrap.fill(str(i), 22) for i in top.index], fontsize=4.4)
    ax_b.axvline(0, color="#333333", lw=0.6)
    ax_b.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax_b.set_xlabel(f"{'log2FC / year' if is_cont else 'DA log2FC'}; orange = {p_col} < 0.05")
    ax_b.set_title("Aging DA (19 donors, QLF-NB + TMM\nadj. sex + batch)", fontsize=5.8)
    ax_b.grid(True, axis="x")

    # 4c: same-donor half-split null divergence, one point per donor
    ax_c = axes[0, 2]
    if (dec["method"] == "gaussian").any():
        for i, (meth, col) in enumerate((("knn", "#0072B2"), ("gaussian", "#D55E00"))):
            v = dec.loc[dec["method"] == meth, "total_kl"].to_numpy()
            ax_c.scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, 0.05, len(v)), v, s=8, color=col, alpha=0.7)
            ax_c.hlines(v.mean(), i - 0.25, i + 0.25, color="#111111", lw=1.2)
        ax_c.set_xticks([0, 1])
        ax_c.set_xticklabels(["kNN", "Gaussian"], fontsize=5.5)
    else:
        for i, (col_k, lbl_k, clr_k) in enumerate((("composition", "Comp.", "#0072B2"), ("cell_state", "State", "#009E73"), ("total_kl", "Total", "#D55E00"))):
            v = dec[col_k].to_numpy()
            ax_c.scatter(np.full(len(v), i) + np.random.default_rng(i).normal(0, 0.05, len(v)), v, s=8, color=clr_k, alpha=0.7)
            ax_c.hlines(v.mean(), i - 0.25, i + 0.25, color="#111111", lw=1.2)
        ax_c.set_xticks([0, 1, 2])
        ax_c.set_xticklabels(["Comp.", "State", "Total"], fontsize=5.5)
    ax_c.set_ylabel("Half-split null divergence (nats)")
    ax_c.set_title("Same-donor null\n(points = donors, bar = mean)", fontsize=6)
    ax_c.grid(True, axis="y")

    # 4d: null splits with >= 1 DE hit, all splits reported, random vs sex-stratified
    ax_d = axes[1, 0]
    if "rna_hits_eb" in null_df.columns:
        readouts = [("rna_hits_wilcoxon", "Wilcoxon\n(cell)"), ("rna_hits_wilcoxon_lfc", "Wilcoxon\n+|LFC|"), ("rna_hits_pc05", "HDP RNA\nboot"), ("rna_hits_eb", "HDP RNA\nEB-t"), ("protein_hits_eb", "HDP prot\nEB-t")]
    else:
        readouts = [("rna_hits_wilcoxon", "Wilcoxon\n(cell)"), ("rna_hits_wilcoxon_lfc", "Wilcoxon\n+|LFC|"), ("rna_hits_pc001", "HDP RNA\npc=0.01"), ("rna_hits_pc05", "HDP RNA\npc=0.5"), ("protein_hits_pc05", "HDP prot\npc=0.5")]
    for j, (design, col) in enumerate((("random", "#999999"), ("sex_stratified", "#0072B2"))):
        sub = null_df[null_df["split_design"] == design]
        rates = [100 * float((sub[c] > 0).mean()) for c, _ in readouts]
        ax_d.bar(np.arange(len(readouts)) + (j - 0.5) * 0.38, rates, width=0.38, color=col, label=f"{design.replace('_', ' ')} (n={len(sub)})")
    ax_d.axhline(5.0, color="#333333", ls="--", lw=0.7)
    ax_d.set_xticks(np.arange(len(readouts)))
    ax_d.set_xticklabels([l for _, l in readouts], fontsize=4.6)
    ax_d.set_ylabel("Null splits with >= 1 hit (%)")
    ax_d.set_title("10-vs-10 donor-label null (dashed = 5%)", fontsize=6)
    ax_d.legend(fontsize=4.6)
    ax_d.grid(True, axis="y")

    # 4e: sex DE: HDProVI counterfactual LFC against edgeR pseudobulk log2FC
    ax_e = axes[1, 1]
    ok = sex_df["edger_log2fc"].notna()
    ax_e.scatter(sex_df.loc[ok, "edger_log2fc"], sex_df.loc[ok, "lfc_mean"], c="#999999", s=3, alpha=0.4, rasterized=True)
    ctrls = [g for g in ("XIST", "RPS4Y1", "DDX3Y", "UTY") if g in sex_df.index and ok.get(g, False)]
    if ctrls:
        ax_e.scatter(sex_df.loc[ctrls, "edger_log2fc"], sex_df.loc[ctrls, "lfc_mean"], c="#D55E00", s=20, zorder=4)
        for g in ctrls:
            ax_e.annotate(g, (sex_df.loc[g, "edger_log2fc"], sex_df.loc[g, "lfc_mean"]), xytext=(3, 2), textcoords="offset points", fontsize=4.8, fontweight="bold")
    r_p = float(pearsonr(sex_df.loc[ok, "edger_log2fc"], sex_df.loc[ok, "lfc_mean"]).statistic)
    ax_e.set_xlabel("edgeR pseudobulk log2FC (F vs. M)")
    ax_e.set_ylabel("HDProVI counterfactual LFC")
    ax_e.set_title(f"CD4 T sex DE: r={r_p:.2f} ({int(ok.sum())} genes)", fontsize=6)
    ax_e.grid(True)

    # 4f: planted-program power and false discovery, 8 donors per group
    ax_f = axes[1, 2]
    e8 = ed5[ed5["n_donors_per_group"] == 8]
    pick = [("HDProVI EB-t", "#0072B2"), ("HDProVI pc=0.5", "#56B4E9"), ("edgeR pseudobulk", "#009E73"), ("PyDESeq2 pseudobulk", "#CC79A7")]
    pick = [(m_, col) for m_, col in pick if (e8["method"] == m_).any()]
    for i, (m_, col) in enumerate(pick):
        r_ = e8[e8["method"] == m_]
        if len(r_):
            rec, fdp = 100 * float(r_["tpr_planted_de"].iloc[0]), 100 * float(r_["empirical_fdp"].iloc[0])
            ax_f.bar(i - 0.19, rec, width=0.36, color=col)
            ax_f.bar(i + 0.19, fdp, width=0.36, color=col, alpha=0.45, hatch="//")
            ax_f.text(i - 0.19, rec + 1.5, f"{rec:.0f}", ha="center", va="bottom", fontsize=4.8)
            ax_f.text(i + 0.19, fdp + 1.5, f"{fdp:.0f}", ha="center", va="bottom", fontsize=4.8)
    ax_f.set_xticks(range(len(pick)))
    ax_f.set_xticklabels([m_.replace(" pseudobulk", "").replace(" ", "\n") for m_, _ in pick], fontsize=4.8)
    ax_f.set_ylabel("Recall (solid) / FDP (hatched), %")
    ax_f.set_ylim(0, 112)
    ax_f.set_title("Simulated program, 8 vs 8 donors", fontsize=6)
    ax_f.grid(True, axis="y")

    save_pub_figure(fig, "fig4")

    # ED Fig. 4: executable DiagnosticReport / check_design gallery
    fig4e, ax4e = plt.subplots(figsize=(DOUBLE_COL_IN, 0.5 + 0.5 * len(ed4)), constrained_layout=True)
    ax4e.axis("off")
    cols = ["case", "check", "status", "n_flags", "flag_codes", "detail"]
    # tables written before the 400-character limit were cut at 150 characters: drop the cut-off last item
    ed4["detail"] = ed4["detail"].map(lambda d: d.rsplit(", ", 1)[0] if len(d) == 150 else d)
    wrap_at = {"case": 26, "check": 40, "status": 9, "n_flags": 7, "flag_codes": 28, "detail": 46}
    cells = [[textwrap.fill(str(v).replace(";", "; "), wrap_at[c]) for c, v in zip(cols, row, strict=True)] for row in ed4[cols].to_numpy()]
    tbl = ax4e.table(cellText=cells, colLabels=cols, colWidths=[0.15, 0.20, 0.07, 0.06, 0.22, 0.30], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(5.0)
    for (r_i, _c_i), cell in tbl.get_celld().items():
        n_lines = 1 if r_i == 0 else max(t.count("\n") + 1 for t in cells[r_i - 1])
        cell.set_height(0.032 * n_lines + 0.02)
    ax4e.set_title("Figure S7: Executable diagnostics validation gallery (v4.2.0)", fontsize=7.0, fontweight="bold")
    save_pub_figure(fig4e, "ed_fig4")

    # ED Fig. 5: DE power and empirical FDP against donors per group
    fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN * 0.85, 2.7), constrained_layout=True)
    add_panel_label(ax5a, "a")
    add_panel_label(ax5b, "b")
    methods_5 = list(ed5["method"].unique())
    for k_, m_ in enumerate(methods_5):
        ss = ed5[ed5["method"] == m_].sort_values("n_donors_per_group")
        dx_ = 0.07 * (k_ - (len(methods_5) - 1) / 2)  # small x offset so methods with identical values stay visible
        ax5a.plot(ss["n_donors_per_group"] + dx_, ss["tpr_planted_de"] * 100, marker="o", ms=3, label=m_)
        ax5b.plot(ss["n_donors_per_group"] + dx_, ss["empirical_fdp"] * 100, marker="s", ms=3, label=m_)
    for ax_x, yl, tt in ((ax5a, "Planted DE recall (%)", "Power (planted effects are large)"), (ax5b, "Empirical FDP (%)", "False discovery")):
        ax_x.set_xticks(sorted(ed5["n_donors_per_group"].unique()))
        ax_x.set_xlabel("Donors per group (balanced over stim/ctrl)")
        ax_x.set_ylabel(yl)
        ax_x.set_title(tt)
        ax_x.grid(True)
    ax5b.legend(fontsize=4.2, loc="upper right")
    ax5b.text(0.97, 0.45, "x offset per method;\nedgeR and PyDESeq2 coincide", transform=ax5b.transAxes, ha="right", fontsize=4.4, color="#555555")
    save_pub_figure(fig5, "ed_fig5")
    print("Rendered fig4, ed_fig4, ed_fig5.{png,pdf}", flush=True)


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
