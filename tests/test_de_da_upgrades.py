"""Comprehensive unit, simulated, and real-public-data tests for Item 1 DE and DA upgrades.

Covers:
- D1a_sizefactor: DESeq2 median-of-ratios normalization on counterfactual RNA means
- D2_auto_pc: Opt-in unweighted donor-pooled near-zero auto pseudocount
- D3: Diagnostic raw pseudobulk columns in differential_expression()
- D6_cov_glm_eb: General donor OLS + limma::treat in differential_expression() & get_sample_covariate_effects()
- P3: Group-blind protein low-expression / low-foreground filter before Smyth EB prior
- P4c_natpost_effnorm_filt: Opt-in efficiency-harmonized observed-cell native_posterior protein DE
- DA2c_ct_qlf_v2 + tmm_edgeR_pool: Default QLF-NB GLM DA + legacy knn_permutation imbalance guard
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scvi

from hdprovi import HDProVI, estimate_adt_ambient_per_sample
from hdprovi.model._cohort import (
    _tmm_edgeR_pooled,
    differential_abundance_test,
)
from hdprovi.model._v2_counterfactual import (
    _compute_eb_moderated_t_arrays,
    _compute_eb_moderated_t_glm,
    _deseq2_size_factor_normalize,
    _estimate_auto_pseudocount,
)
from tests.conftest import _build_multidonor_citeseq

_MULE_H5AD_ENV = os.environ.get("HDPROVI_MULE_H5AD", "")
MULE_H5AD = Path(_MULE_H5AD_ENV) if _MULE_H5AD_ENV else None


@pytest.fixture(scope="module")
def fitted_citeseq_8donor():
    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=77)
    adata = fx["adata"].copy()
    # Add sample-level sex and numeric age covariates cleanly
    samples = sorted(adata.obs["sample"].astype(str).unique().tolist())
    sex_map = {s: ("F" if i % 2 == 0 else "M") for i, s in enumerate(samples)}
    age_map = {s: float(25 + 5 * i) for i, s in enumerate(samples)}
    adata.obs["sex"] = adata.obs["sample"].astype(str).map(sex_map)
    adata.obs["age"] = adata.obs["sample"].astype(str).map(age_map).astype(np.float32)

    ambient = estimate_adt_ambient_per_sample(
        {sid: fx["lanes"][sid] for sid in samples},
        adt_features=fx["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=fx["isotype_names"],
        n_latent=8,
        n_latent_u=6,
        n_latent_sample=4,
    )
    model.train(max_epochs=30, accelerator="cpu", batch_size=64, n_epochs_kl_warmup=10)
    return {"model": model, "adata": adata, "truth": fx["truth"]}


# ---------------------------------------------------------------------------
# 1. Core statistical primitives (D1a, D2, D6)
# ---------------------------------------------------------------------------


def test_d1a_deseq2_size_factor_removes_compositional_drift_and_is_permutation_invariant():
    rng = np.random.default_rng(0)
    base = np.exp(rng.normal(2.0, 0.8, size=(10, 50)))
    # Stretch first 5 donors by 1.8x total scale (softmax compositional drift analog)
    drifted = base.copy()
    drifted[:5] *= 1.8
    normed, sf = _deseq2_size_factor_normalize(drifted)
    # Relative median ratio between groups collapses to ~1.0
    ratio = np.median(normed[:5].mean(axis=0) / normed[5:].mean(axis=0))
    assert abs(ratio - 1.0) < 0.05
    np.testing.assert_allclose(np.exp(np.mean(np.log(sf))), 1.0, atol=1e-12)

    # Row-permutation invariance
    perm = rng.permutation(10)
    normed_p, sf_p = _deseq2_size_factor_normalize(drifted[perm])
    np.testing.assert_allclose(normed_p, normed[perm], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sf_p, sf[perm], rtol=1e-12, atol=1e-12)


def test_d2_auto_pseudocount_is_permutation_invariant_and_scales_with_gene_count():
    rng = np.random.default_rng(1)
    # 4k-like scale (mean ~2.5) vs 20k-like scale (5x smaller rates)
    rates_4k = np.exp(rng.normal(0.0, 1.0, size=(12, 200)))
    raw_4k = rng.poisson(rates_4k).astype(np.float64)
    raw_4k[:, :40] = 0.0  # 40 unexpressed genes
    rates_4k[:, :40] = rng.uniform(0.02, 0.20, size=(12, 40))

    pc_4k = _estimate_auto_pseudocount(rates_4k, raw_4k, library_size=1e4)
    pc_20k = _estimate_auto_pseudocount(rates_4k / 5.0, raw_4k, library_size=1e4)
    assert 0.05 < pc_4k < 0.25
    np.testing.assert_allclose(pc_20k, pc_4k / 5.0, rtol=1e-10)

    # Strict donor-permutation invariance
    for _ in range(10):
        perm = rng.permutation(12)
        pc_p = _estimate_auto_pseudocount(rates_4k[perm], raw_4k[perm], library_size=1e4)
        assert pc_p == pytest.approx(pc_4k, rel=0.0, abs=1e-15)


def test_d6_glm_eb_matches_two_group_and_paired_to_machine_precision():
    rng = np.random.default_rng(2)
    n1, n2, n_feat = 6, 6, 40
    y1 = rng.normal(2.0, 0.4, size=(n1, n_feat))
    y2 = rng.normal(2.0, 0.4, size=(n2, n_feat))
    y1[:, :5] += 1.2

    # 1. Unpaired two-group equivalence across delta = 0.0, 0.2, 0.5
    y_all = np.vstack([y1, y2])
    x_2g = np.column_stack([np.ones(n1 + n2), np.concatenate([np.ones(n1), np.zeros(n2)])])
    c_2g = np.array([0.0, 1.0])
    for delta in (0.0, 0.2, 0.5):
        l1, t1, p1, d0_1, s0_1 = _compute_eb_moderated_t_arrays(y1, y2, paired=False, delta=delta)
        l2, t2, p2, d0_2, s0_2, _ = _compute_eb_moderated_t_glm(y_all, x_2g, c_2g, delta=delta)
        np.testing.assert_allclose(l2, l1, atol=1e-13)
        np.testing.assert_allclose(t2, t1, atol=1e-12)
        np.testing.assert_allclose(p2, p1, atol=1e-12)
        np.testing.assert_allclose(d0_2, d0_1, rtol=1e-10)
        np.testing.assert_allclose(s0_2, s0_1, rtol=1e-10)

    # 2. Paired equivalence (~ condition + donor)
    donor_dummies = np.eye(n1, dtype=np.float64)[:, 1:]  # reference donor 0 absorbed into intercept
    x_pair = np.column_stack(
        [
            np.ones(2 * n1),
            np.concatenate([np.ones(n1), np.zeros(n1)]),
            np.vstack([donor_dummies, donor_dummies]),
        ]
    )
    c_pair = np.zeros(x_pair.shape[1], dtype=np.float64)
    c_pair[1] = 1.0
    for delta in (0.0, 0.2, 0.5):
        l1, t1, p1, d0_1, _ = _compute_eb_moderated_t_arrays(y1, y2, paired=True, delta=delta)
        l2, t2, p2, d0_2, _, _ = _compute_eb_moderated_t_glm(y_all, x_pair, c_pair, delta=delta)
        np.testing.assert_allclose(l2, l1, atol=1e-13)
        np.testing.assert_allclose(t2, t1, atol=1e-12)
        np.testing.assert_allclose(p2, p1, atol=1e-12)
        np.testing.assert_allclose(d0_2, d0_1, rtol=1e-10)

    # 3. Partial-panel NaN rows with collinear column pruning
    y_nan = y_all.copy()
    y_nan[:n1, 0] = np.nan  # entire group1 missing -> contrast unestimable -> NaN
    y_nan[0, 1] = np.nan  # 1 donor missing -> still estimable and finite
    l_n, _, p_n, _, _, _ = _compute_eb_moderated_t_glm(y_nan, x_2g, c_2g, delta=0.2)
    assert np.isnan(l_n[0]) and np.isnan(p_n[0])
    assert np.isfinite(l_n[1]) and np.isfinite(p_n[1])


# ---------------------------------------------------------------------------
# 2. End-to-end DE upgrades (D1a, D2, D3, D6, P3, P4c) on simulated cohort
# ---------------------------------------------------------------------------


def test_de_upgrades_end_to_end_on_simulated_cohort(fitted_citeseq_8donor):
    model = fitted_citeseq_8donor["model"]
    adata = fitted_citeseq_8donor["adata"]

    # Default run (delta=0.5 -> normalize_size_factors auto=True, D3 diagnostics, P3 filter)
    de_def = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        cell_type="T_cell",
        n_bootstrap=40,
        delta=0.5,
        switched_off_proteins=[],
        random_state=0,
    )
    rna_df, prot_df = de_def["rna"], de_def["protein"]
    assert rna_df.attrs["normalize_size_factors"] is True
    assert prot_df.attrs["protein_mode"] == "counterfactual"
    for col in ("raw_mean_g1", "raw_mean_g2", "raw_lfc", "pct_nonzero_g1", "pct_nonzero_g2", "n_donors_nonzero"):
        assert col in rna_df.columns
        assert col in prot_df.columns
    assert "excluded_low_expression" in prot_df.columns
    assert "mean_fg_prob" in prot_df.columns

    # delta=0.0 -> normalize_size_factors="auto" turns OFF automatically
    de_d0 = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        cell_type="T_cell",
        n_bootstrap=40,
        delta=0.0,
        switched_off_proteins=[],
        random_state=0,
    )
    assert de_d0["rna"].attrs["normalize_size_factors"] is False

    # Opt-in pseudocount="auto" + covariates=["sex"] + protein_mode="native_posterior" (P4c)
    de_opt = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        covariates=["sex"],
        cell_type_key="cell_type",
        cell_type="T_cell",
        pseudocount="auto",
        protein_mode="native_posterior",
        n_bootstrap=40,
        delta=0.2,
        switched_off_proteins=[],
        random_state=0,
    )
    assert de_opt["rna"].attrs["pseudocount_mode"] == "auto"
    assert float(de_opt["rna"].attrs["pseudocount"]) > 0.0
    assert de_opt["rna"].attrs["covariates"] == ["sex"]
    assert de_opt["protein"].attrs["protein_mode"] == "native_posterior"
    assert np.isfinite(de_opt["rna"]["eb_pvalue"].dropna()).all()
    assert np.isfinite(de_opt["protein"]["eb_pvalue"].dropna()).all()

    # Continuous covariate_key="age" + covariates=["sex"]
    de_age = model.differential_expression(
        adata,
        covariate_key="age",
        covariates=["sex"],
        cell_type_key="cell_type",
        cell_type="T_cell",
        delta=0.0,
        switched_off_proteins=[],
        random_state=0,
    )
    assert de_age["rna"].attrs["covariate_key"] == "age"
    assert "eb_lfc" in de_age["rna"].columns and "eb_fdr" in de_age["rna"].columns
    assert np.isfinite(de_age["rna"]["eb_pvalue"].dropna()).all()

    # get_sample_covariate_effects(include_features=True) exposes EB-t/FDR variables
    eff = model.get_sample_covariate_effects(
        adata,
        sample_cov_keys=["condition", "age"],
        include_features=True,
        cell_type_key="cell_type",
    )
    for var in (
        "rna_eb_lfc",
        "rna_eb_t_stat",
        "rna_eb_pvalue",
        "rna_eb_fdr",
        "protein_native_eb_lfc",
        "protein_native_eb_t_stat",
        "protein_native_eb_pvalue",
        "protein_native_eb_fdr",
    ):
        assert var in eff.data_vars
    assert np.isfinite(eff["rna_eb_pvalue"].values).all()


# ---------------------------------------------------------------------------
# 3. DA2c_ct_qlf_v2 + tmm_edgeR_pool (simulated stress tests + real Mulè)
# ---------------------------------------------------------------------------


def _make_da_stub(obs: pd.DataFrame) -> tuple[SimpleNamespace, ad.AnnData]:
    adata = ad.AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
    stub = SimpleNamespace(
        _get_obs_df=lambda obj: obj.obs,
        _validate_anndata=lambda obj: obj,
        get_latent_representation=lambda *a, **kw: np.zeros((len(obs), 2), dtype=np.float32),
    )
    return stub, adata


def test_da2c_qlf_nb_handles_10x_imbalance_compositional_closure_and_complete_separation():
    rng = np.random.default_rng(2026)

    # A. 10x group-correlated cell-count imbalance under exact null (100 vs 1,000 cells/donor)
    n_donors = 16
    props = np.array([0.30, 0.25, 0.18, 0.12, 0.08, 0.04, 0.02, 0.01])
    cts = [f"CT_{i}" for i in range(len(props))]
    fwer_hits = 0
    for _rep in range(20):
        rows = []
        samples = [f"D{d:02d}" for d in range(n_donors)]
        for d, sid in enumerate(samples):
            grp = "A" if d < 8 else "B"
            n_c = 100 if grp == "A" else 1000
            cnts = rng.multinomial(n_c, props)
            for ct, k_c in zip(cts, cnts, strict=True):
                rows.extend([{"sample": sid, "group": grp, "ct": ct}] * int(k_c))
        obs = pd.DataFrame(rows)
        stub, adata = _make_da_stub(obs)
        res = differential_abundance_test(
            stub,
            adata=adata,
            sample_key="sample",
            group_key="group",
            cell_type_key="ct",
            validated_sample_order=samples,
            method="qlf_nb",
            min_samples_per_group=4,
        )
        if bool((res["padj"] <= 0.05).any()):
            fwer_hits += 1
    assert fwer_hits <= 3, f"QLF-NB inflated FWER under 10x imbalance: {fwer_hits}/20"

    # B. 3x major-lineage compositional expansion: pooled TMM detects CT_0 with near-zero spillover
    rows_comp = []
    samples = [f"D{d:02d}" for d in range(16)]
    for d, sid in enumerate(samples):
        grp = "A" if d < 8 else "B"
        p_d = props.copy()
        if grp == "A":
            p_d[0] *= 3.0
            p_d = p_d / p_d.sum()
        cnts = rng.multinomial(500, p_d)
        for ct, k_c in zip(cts, cnts, strict=True):
            rows_comp.extend([{"sample": sid, "group": grp, "ct": ct}] * int(k_c))
    obs_c = pd.DataFrame(rows_comp)
    stub_c, adata_c = _make_da_stub(obs_c)
    res_tmm = differential_abundance_test(
        stub_c,
        adata=adata_c,
        sample_key="sample",
        group_key="group",
        cell_type_key="ct",
        validated_sample_order=samples,
        method="qlf_nb",
        normalization="tmm",
        min_samples_per_group=4,
    )
    assert bool(res_tmm.loc["CT_0", "padj"] <= 0.05)
    assert float(res_tmm.loc["CT_0", "log2fc"]) > 1.0
    untouched_fp = int((res_tmm.drop(index="CT_0")["padj"] <= 0.05).sum())
    assert untouched_fp <= 1

    # C. Complete separation (0 cells in Group B for CT_rare, 40/donor in Group A) -> finite predFC & strong p
    rows_sep = []
    for d, sid in enumerate(samples):
        grp = "A" if d < 8 else "B"
        rows_sep.extend([{"sample": sid, "group": grp, "ct": "CT_0"}] * 200)
        rows_sep.extend([{"sample": sid, "group": grp, "ct": "CT_1"}] * 200)
        rows_sep.extend([{"sample": sid, "group": grp, "ct": "CT_2"}] * 100)
        rows_sep.extend([{"sample": sid, "group": grp, "ct": "CT_3"}] * 100)
        if grp == "A":
            rows_sep.extend([{"sample": sid, "group": grp, "ct": "CT_sep"}] * 40)
    obs_s = pd.DataFrame(rows_sep)
    stub_s, adata_s = _make_da_stub(obs_s)
    res_sep = differential_abundance_test(
        stub_s,
        adata=adata_s,
        sample_key="sample",
        group_key="group",
        cell_type_key="ct",
        validated_sample_order=samples,
        method="qlf_nb",
        min_samples_per_group=4,
    )
    assert bool(res_sep.loc["CT_sep", "is_complete_separation"]) is True
    assert np.isfinite(res_sep.loc["CT_sep", "log2fc"])
    assert float(res_sep.loc["CT_sep", "log2fc"]) > 3.0
    assert float(res_sep.loc["CT_sep", "padj"]) < 1e-3

    # D. Continuous covariate + adjustment covariates
    rows_cont = []
    for d, sid in enumerate(samples):
        age = float(20 + 4 * d)
        batch = "b0" if d % 2 == 0 else "b1"
        p_d = props.copy()
        p_d[4] *= float(np.exp(-0.04 * (age - 50.0)))  # CT_4 declines with age
        p_d = p_d / p_d.sum()
        cnts = rng.multinomial(600, p_d)
        for ct, k_c in zip(cts, cnts, strict=True):
            rows_cont.extend([{"sample": sid, "age": age, "batch": batch, "ct": ct}] * int(k_c))
    obs_cont = pd.DataFrame(rows_cont)
    stub_cont, adata_cont = _make_da_stub(obs_cont)
    res_cont = differential_abundance_test(
        stub_cont,
        adata=adata_cont,
        sample_key="sample",
        group_key="age",
        cell_type_key="ct",
        validated_sample_order=samples,
        method="qlf_nb",
        covariates=["batch"],
        min_samples_per_group=4,
    )
    assert res_cont.loc["CT_4", "log2fc"] < 0.0
    assert float(res_cont.loc["CT_4", "padj"]) < 0.05

    # E. Legacy knn_permutation warns on >1.5x group cell-count imbalance
    rows_imb = []
    u_imb = []
    for d, sid in enumerate(samples):
        grp = "A" if d < 8 else "B"
        n_c = 10 if grp == "A" else 50
        for _ in range(n_c):
            rows_imb.append({"sample": sid, "group": grp, "ct": "CT_0"})
            u_imb.append(rng.normal(0.0, 1.0, size=2))
    obs_i = pd.DataFrame(rows_imb)
    ad_i = ad.AnnData(X=np.zeros((len(obs_i), 2), dtype=np.float32), obs=obs_i)
    stub_i = SimpleNamespace(
        _get_obs_df=lambda obj: obj.obs,
        _validate_anndata=lambda obj: obj,
        get_latent_representation=lambda *a, **kw: np.vstack(u_imb).astype(np.float32),
    )
    with pytest.warns(UserWarning, match="cell-count imbalance"):
        differential_abundance_test(
            stub_i,
            adata=ad_i,
            sample_key="sample",
            group_key="group",
            cell_type_key="ct",
            validated_sample_order=samples,
            method="knn_permutation",
            k=5,
            min_samples_per_group=4,
            n_permutations=19,
            random_state=0,
        )


def test_tmm_edgeR_pooled_zero_fallbacks_on_low_count_matrix():
    rng = np.random.default_rng(7)
    # Sparse low-count donor x cell_type matrix (100 cells/donor) where min_count_all=5 fails
    props = np.array([0.35, 0.25, 0.15, 0.10, 0.07, 0.04, 0.025, 0.015])
    K = np.vstack([rng.multinomial(100, props) for _ in range(16)]).astype(np.float64)
    raw_lib = K.sum(axis=1)
    eff_lib, info = _tmm_edgeR_pooled(K, raw_lib)
    assert info["fallback_donors"] == 0
    assert np.isfinite(eff_lib).all() and (eff_lib > 0).all()


@pytest.mark.skipif(
    MULE_H5AD is None or not MULE_H5AD.exists(),
    reason="Set HDPROVI_MULE_H5AD to run real Mulè PBMC test",
)
def test_real_mule_pbmc_da2c_recovers_mait_aging_and_controls_sex_and_10x_imbalance():
    assert MULE_H5AD is not None
    a = ad.read_h5ad(MULE_H5AD, backed="r")
    obs = a.obs[["sample", "batch", "celltypist", "sex", "age", "age_group"]].copy()
    a.file.close()
    for c in ("sample", "batch", "celltypist", "sex", "age_group"):
        obs[c] = obs[c].astype(str)
    obs["age"] = obs["age"].astype(float)
    obs19 = obs[(obs["sample"] != "unstained") & (obs["sample"] != "d209")].reset_index(drop=True)
    samples = sorted(obs19["sample"].unique().tolist())
    stub, adata = _make_da_stub(obs19)

    # 1. Real Mulè continuous aging adjusted for sex + batch recovers canonical MAIT depletion
    res_age = differential_abundance_test(
        stub,
        adata=adata,
        sample_key="sample",
        group_key="age",
        cell_type_key="celltypist",
        validated_sample_order=samples,
        method="qlf_nb",
        covariates=["sex", "batch"],
        normalization="tmm",
        min_samples_per_group=4,
    )
    assert float(res_age.loc["MAIT cells", "log2fc"]) < 0.0
    assert float(res_age.loc["MAIT cells", "padj"]) < 0.05

    # 2. Negative control: sex adjusted for age + batch yields 0 false positive cell types
    res_sex = differential_abundance_test(
        stub,
        adata=adata,
        sample_key="sample",
        group_key="sex",
        cell_type_key="celltypist",
        validated_sample_order=samples,
        method="qlf_nb",
        covariates=["age", "batch"],
        normalization="tmm",
        min_samples_per_group=4,
    )
    assert int((res_sex["padj"] <= 0.05).sum()) == 0
