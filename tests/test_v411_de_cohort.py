"""Regression tests for HDProVI v4.1.1 Step 3 DE, cohort statistics, OT/covariate, pseudobulk, and ensemble fixes."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from scipy.stats import norm as scipy_norm
from scipy.stats import t as scipy_t

from hdprovi import HDProVI, combine_hdprovi_seed_results, decompose_sample_divergence, estimate_adt_ambient_per_sample
from hdprovi.model._cohort import differential_abundance, differential_abundance_test
from hdprovi.model._pseudobulk import export_pseudobulk
from hdprovi.model._v2_counterfactual import (
    _compute_eb_moderated_t_arrays,
    _dirichlet_bootstrap_de_table,
    _sort_de_table,
    donor_bootstrapped_differential_expression,
)
from tests.conftest import _build_multidonor_citeseq

# ---------------------------------------------------------------------------
# 1. P0-2: limma::treat composite-null EB moderated t-test & DE table sorting
# ---------------------------------------------------------------------------


def test_eb_treat_exact_formula_finite_and_infinite_d0_and_paired():
    """_compute_eb_moderated_t_arrays matches McCarthy & Smyth (2009) limma::treat exactly."""
    rng = np.random.default_rng(101)
    n1, n2, n_feat = 6, 6, 60
    # Heterogeneous variances -> finite d0
    sds = rng.uniform(0.1, 0.8, size=n_feat)
    y1 = rng.normal(loc=5.0, scale=sds[None, :], size=(n1, n_feat))
    y2 = rng.normal(loc=5.0, scale=sds[None, :], size=(n2, n_feat))
    y1[:, 0] += 1.5  # strong signal > delta
    y1[:, 1] += 0.51  # boundary signal ~ delta
    y1[:, 2] += 0.20  # sub-threshold signal < delta

    delta = 0.5
    lfc0, t0, p0, d0, s0_sq = _compute_eb_moderated_t_arrays(y1, y2, delta=0.0)
    lfc_tr, t_tr, p_tr, d0_tr, s0_tr = _compute_eb_moderated_t_arrays(y1, y2, delta=delta)

    assert np.isfinite(d0) and d0 > 0.0
    assert d0_tr == pytest.approx(d0)
    assert s0_tr == pytest.approx(s0_sq)
    np.testing.assert_allclose(lfc_tr, lfc0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(t_tr, t0, rtol=0.0, atol=0.0)

    # Verify exact hand-computed limma::treat p-value
    m1 = y1.mean(axis=0)
    m2 = y2.mean(axis=0)
    df = float(n1 + n2 - 2)
    s2 = (np.sum((y1 - m1) ** 2, axis=0) + np.sum((y2 - m2) ** 2, axis=0)) / df
    s2_post = (d0 * s0_sq + df * s2) / (d0 + df)
    se = np.sqrt(np.maximum(s2_post, 1e-12) * (1.0 / n1 + 1.0 / n2))
    expected_p = np.minimum(
        1.0,
        scipy_t.sf((np.abs(lfc0) - delta) / se, df=d0 + df) + scipy_t.sf((np.abs(lfc0) + delta) / se, df=d0 + df),
    )
    np.testing.assert_allclose(p_tr, expected_p, rtol=1e-12, atol=1e-14)
    # Composite-null treat p-value is strictly >= point-null p-value
    assert (p_tr >= p0 - 1e-15).all()

    # Infinite d0 case (all features share identical sample variance -> v_excess <= 0 -> d0 == inf)
    base_col = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 0.0]) * 0.2
    y1_inf = np.tile(base_col[:, None], (1, 10))
    y2_inf = np.tile(base_col[:, None], (1, 10))
    y1_inf[:, 0] += 1.2
    y1_inf[:, 1] += 0.51
    y1_inf[:, 2] += 0.25
    lfc_i, _, p_i, d0_i, s0_i = _compute_eb_moderated_t_arrays(y1_inf, y2_inf, delta=delta)
    assert np.isinf(d0_i)
    se_i = np.sqrt(s0_i * (1.0 / n1 + 1.0 / n2))
    exp_i = np.minimum(
        1.0,
        scipy_norm.sf((np.abs(lfc_i) - delta) / se_i) + scipy_norm.sf((np.abs(lfc_i) + delta) / se_i),
    )
    np.testing.assert_allclose(p_i, exp_i, rtol=1e-12, atol=1e-14)

    # Paired mode with delta > 0
    lfc_p, _, p_p, d0_p, s0_p = _compute_eb_moderated_t_arrays(y1, y2, paired=True, delta=delta)
    diff = y1 - y2
    df_p = float(n1 - 1)
    s2_p = np.var(diff, axis=0, ddof=1)
    s2_post_p = (d0_p * s0_p + df_p * s2_p) / (d0_p + df_p) if np.isfinite(d0_p) else np.full_like(s2_p, s0_p)
    se_p = np.sqrt(np.maximum(s2_post_p, 1e-12) / n1)
    if np.isinf(d0_p):
        exp_p = np.minimum(
            1.0,
            scipy_norm.sf((np.abs(lfc_p) - delta) / se_p) + scipy_norm.sf((np.abs(lfc_p) + delta) / se_p),
        )
    else:
        exp_p = np.minimum(
            1.0,
            scipy_t.sf((np.abs(lfc_p) - delta) / se_p, df=d0_p + df_p)
            + scipy_t.sf((np.abs(lfc_p) + delta) / se_p, df=d0_p + df_p),
        )
    np.testing.assert_allclose(p_p, exp_p, rtol=1e-12, atol=1e-14)

    with pytest.raises(ValueError, match="delta"):
        _compute_eb_moderated_t_arrays(y1, y2, delta=-0.1)


def test_eb_treat_blocks_boundary_lfc_false_positives_and_sorts_by_eb_pvalue():
    """Boundary |LFC| ~= delta is NOT falsely called DE under limma::treat; table sorts by eb_pvalue ascending."""
    rng = np.random.default_rng(202)
    n1, n2, n_feat = 8, 8, 40
    # Very low noise so a boundary LFC=0.51 would get p ~ 1e-9 under point-null delta=0
    noise = rng.normal(0.0, 0.03, size=(n1 + n2, n_feat))
    log2_mat = 8.0 + noise
    log2_mat[:n1, 0] += 1.50  # true large effect -> called DE
    log2_mat[:n1, 1] += 0.51  # barely above delta=0.5 -> must NOT be called DE under limma::treat!
    log2_mat[:n1, 2] += 0.25  # below delta=0.5 -> p > 0.5, not DE
    mat = np.power(2.0, log2_mat)
    names = [f"F_{i}" for i in range(n_feat)]

    excl = np.zeros(n_feat, dtype=bool)
    excl[3] = True  # excluded feature must sort to bottom

    df_point = _dirichlet_bootstrap_de_table(
        mat[:n1],
        mat[n1:],
        names,
        n_bootstrap=60,
        delta=0.0,
        fdr_target=0.05,
        pseudocount=1e-6,
        rng=np.random.default_rng(0),
        excluded_mask=excl,
        sort=True,
    )
    df_treat = _dirichlet_bootstrap_de_table(
        mat[:n1],
        mat[n1:],
        names,
        n_bootstrap=60,
        delta=0.5,
        fdr_target=0.05,
        pseudocount=1e-6,
        rng=np.random.default_rng(0),
        excluded_mask=excl,
        sort=True,
    )

    # Under point-null delta=0, F_1 (LFC=0.51) gets a tiny p-value
    assert float(df_point.loc["F_1", "eb_pvalue"]) < 1e-4
    # Under composite-null delta=0.5 (limma::treat), F_1 is NOT significant while F_0 IS
    assert bool(df_treat.loc["F_0", "is_de_eb"]) is True
    assert float(df_treat.loc["F_1", "eb_pvalue"]) > 0.1
    assert bool(df_treat.loc["F_1", "is_de_eb"]) is False
    assert float(df_treat.loc["F_2", "eb_pvalue"]) > 0.5
    assert bool(df_treat.loc["F_2", "is_de_eb"]) is False

    # Table ordering: F_0 first (smallest eb_pvalue), F_3 last (excluded_switched_off=True)
    assert df_treat.index[0] == "F_0"
    assert df_treat.index[-1] == "F_3"
    kept = df_treat[~df_treat["excluded_switched_off"]]
    pvals = kept["eb_pvalue"].to_numpy()
    assert np.all(np.diff(pvals[np.isfinite(pvals)]) >= -1e-15)

    # Direct _sort_de_table tie-breaking test: eb_pvalue ascending overrides prob_de descending; |eb_lfc| breaks ties
    toy = pd.DataFrame(
        {
            "excluded_switched_off": [False, False, False, True],
            "eb_pvalue": [0.05, 0.01, 0.01, np.nan],
            "eb_lfc": [2.0, -0.8, 1.4, np.nan],
            "prob_de": [0.99, 0.10, 0.20, np.nan],
            "lfc_mean": [2.0, -0.8, 1.4, np.nan],
        },
        index=["high_prob_high_p", "tie_small_lfc", "tie_large_lfc", "excluded"],
    )
    sorted_toy = _sort_de_table(toy)
    assert list(sorted_toy.index) == ["tie_large_lfc", "tie_small_lfc", "high_prob_high_p", "excluded"]


# ---------------------------------------------------------------------------
# 2. Common-support admissibility intersection & unstained / RNA-only batch exclusion
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def quick_multidonor_model():
    """Fast 8-donor 2-batch model for v4.1.1 counterfactual, DE, and pseudobulk regression tests."""
    import scvi

    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    lanes = fx["lanes"]
    ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in sorted(lanes)},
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
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=3,
    )
    model.train(max_epochs=6, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    return {"model": model, "adata": adata, "fx": fx}


def test_de_admissibility_intersects_common_support_and_warns_when_empty(quick_multidonor_model):
    """DE intersects admissibility across active contrasted donors so groups average the exact same cells."""
    model = quick_multidonor_model["model"]
    adata = quick_multidonor_model["adata"]
    sample_order = list(model.sample_order)

    is_t = (adata.obs["cell_type"] == "T_cell").to_numpy()
    is_b = (adata.obs["cell_type"] == "B_cell").to_numpy()
    treated_samples = set(adata.obs.loc[adata.obs["condition"] == "treated", "sample"].astype(str).unique())

    # Group 1 (treated) supports T_cell + B_cell; Group 2 (control) supports T_cell only.
    mask = np.zeros((adata.n_obs, len(sample_order)), dtype=bool)
    for j, s in enumerate(sample_order):
        mask[:, j] = (is_t | is_b) if s in treated_samples else is_t
    adm = xr.DataArray(
        mask, dims=("cell_name", "sample"), coords={"cell_name": list(adata.obs_names), "sample": sample_order}
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        de_common = model.differential_expression(
            adata,
            group1="treated",
            group2="control",
            group_key="condition",
            admissibility=adm,
            n_bootstrap=40,
            switched_off_proteins=[],
            random_state=0,
        )
        de_t_only = model.differential_expression(
            adata,
            group1="treated",
            group2="control",
            group_key="condition",
            indices=np.flatnonzero(is_t),
            n_bootstrap=40,
            switched_off_proteins=[],
            random_state=0,
        )

    # Common-support intersection yields identical means & EB stats to restricting directly to T_cell!
    for mod in ("rna", "protein"):
        aligned = de_common[mod].reindex(de_t_only[mod].index)
        np.testing.assert_allclose(aligned["group1_mean"], de_t_only[mod]["group1_mean"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(aligned["group2_mean"], de_t_only[mod]["group2_mean"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(aligned["eb_lfc"], de_t_only[mod]["eb_lfc"], rtol=1e-5, atol=1e-6)

    # Disjoint support (group1=T_cell only, group2=B_cell only) emits clear warning and produces NaN cleanly
    disjoint = np.zeros((adata.n_obs, len(sample_order)), dtype=bool)
    for j, s in enumerate(sample_order):
        disjoint[:, j] = is_t if s in treated_samples else is_b
    adm_disjoint = xr.DataArray(
        disjoint, dims=("cell_name", "sample"), coords={"cell_name": list(adata.obs_names), "sample": sample_order}
    )
    with pytest.warns(UserWarning, match="Common-support intersection"):
        de_empty = model.differential_expression(
            adata,
            group1="treated",
            group2="control",
            group_key="condition",
            admissibility=adm_disjoint,
            n_bootstrap=20,
            switched_off_proteins=[],
            random_state=0,
        )
    assert de_empty["rna"]["eb_lfc"].isna().all()
    assert not bool(de_empty["rna"]["is_de_eb"].any())
    assert not bool(de_empty["rna"]["is_de_fdr"].any())


@pytest.mark.parametrize("mode", ["rna_only_batch", "unstained_batch"])
def test_transform_batch_none_excludes_rna_only_or_unstained_batch_from_protein_averaging(mode):
    """transform_batch=None excludes RNA-only or all-unstained batches from protein averaging while keeping them in RNA."""
    import scvi

    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    lanes = fx["lanes"]
    prots = list(fx["adt_features"])
    isotypes = list(fx["isotype_names"])
    bio_prots = [p for p in prots if p not in set(isotypes)]

    b0_samples = sorted(adata.obs.loc[adata.obs["batch"].astype(str) == "B_0", "sample"].astype(str).unique())

    if mode == "rna_only_batch":
        measured = {s: (prots if s in b0_samples else []) for s in sorted(lanes)}
        amb = estimate_adt_ambient_per_sample(
            {s: lanes[s] for s in b0_samples}, adt_features=prots, index_key="sample", method="umi_window"
        )
        HDProVI.setup_anndata(
            adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
        )
        model = HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=isotypes,
            measured_proteins_by_sample=measured,
            n_latent=4,
            n_latent_u=4,
            n_latent_sample=2,
        )
    else:
        adata.obs["is_unstained"] = (adata.obs["batch"].astype(str) == "B_1").astype(bool)
        amb = estimate_adt_ambient_per_sample(
            {s: lanes[s] for s in sorted(lanes)}, adt_features=prots, index_key="sample", method="umi_window"
        )
        HDProVI.setup_anndata(
            adata,
            layer="counts",
            protein_expression_obsm_key="protein",
            sample_key="sample",
            batch_key="batch",
            unstained_key="is_unstained",
        )
        model = HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=isotypes,
            n_latent=4,
            n_latent_u=4,
            n_latent_sample=2,
        )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64, enable_progress_bar=False)

    # Perturb batch 1 protein efficiency dramatically so any leak into batch averaging is immediately visible
    with torch.no_grad():
        model.module.log_per_batch_efficiency[:, 1].add_(5.0)

    kw = {"indices": np.arange(8), "target_samples": [b0_samples[0]], "n_draws": 2, "random_state": 3}
    ds_all = model.sample_counterfactual_expression(adata, transform_batch=None, **kw)
    ds_b0 = model.sample_counterfactual_expression(adata, transform_batch=0, **kw)
    ds_b1 = model.sample_counterfactual_expression(adata, transform_batch=1, **kw)

    # Protein matches stained batch 0 exactly (unpolluted by batch 1!)
    np.testing.assert_allclose(
        ds_all["protein_native"].sel(protein=bio_prots).values,
        ds_b0["protein_native"].sel(protein=bio_prots).values,
        rtol=1e-6,
        atol=1e-6,
    )
    # Explicit transform_batch=1 genuinely differs from batch 0 (proving exclusion is non-trivial)
    assert not np.allclose(
        ds_b1["protein_native"].sel(protein=bio_prots).values,
        ds_b0["protein_native"].sel(protein=bio_prots).values,
        rtol=1e-2,
        atol=1e-2,
    )
    if mode == "unstained_batch":
        assert float(ds_b1["protein_native"].sel(protein=bio_prots).mean()) > 10.0 * float(
            ds_all["protein_native"].sel(protein=bio_prots).mean()
        )

    # RNA still averages across BOTH batch 0 and batch 1 (simplex-renormalized geometric mean)
    lib = float(ds_all.attrs["library_size"])
    s0 = np.maximum(ds_b0["rna_rate"].values / lib, 1e-12)
    s1 = np.maximum(ds_b1["rna_rate"].values / lib, 1e-12)
    geom = np.sqrt(s0 * s1)
    expected_rna = lib * (geom / np.maximum(geom.sum(axis=-1, keepdims=True), 1e-12))
    np.testing.assert_allclose(ds_all["rna_rate"].values, expected_rna, rtol=1e-4, atol=1e-5)

    # DE protein group means with transform_batch=None also exclude batch 1 (match transform_batch=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        de_all = model.differential_expression(
            adata,
            group1=["S_4", "S_6"],
            group2=["S_0", "S_2"],
            indices=np.arange(16),
            n_bootstrap=20,
            transform_batch=None,
            switched_off_proteins=[],
            random_state=0,
        )
        de_b0 = model.differential_expression(
            adata,
            group1=["S_4", "S_6"],
            group2=["S_0", "S_2"],
            indices=np.arange(16),
            n_bootstrap=20,
            transform_batch=0,
            switched_off_proteins=[],
            random_state=0,
        )
    np.testing.assert_allclose(
        de_all["protein"].reindex(de_b0["protein"].index)["group1_mean"],
        de_b0["protein"]["group1_mean"],
        rtol=1e-5,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# 3. Paired DA zero-count artifact & n_cells < k warning (_cohort.py)
# ---------------------------------------------------------------------------


def test_paired_da_zero_count_donors_set_zero_delta_and_knn_warns_below_k():
    """When k_a == 0 and k_b == 0 in paired DA, donor delta is 0.0 (no log(n_b/n_a) artifact); n_cells < k warns."""
    rng = np.random.default_rng(303)
    obs_rows = []
    u_blocks = []
    sample_order = []
    # 10 paired donors; pre has 40 cells, post has 160 cells (4x imbalance!).
    # Rare cell type sits far away at [20, 0] and appears ONLY in donors D0..D3 (equal proportions),
    # while donors D4..D9 have ZERO Rare cells in both pre and post.
    for d in range(10):
        for tp, n_total in (("pre", 40), ("post", 160)):
            sid = f"D{d}_{tp}"
            sample_order.append(sid)
            n_rare = (n_total // 10) if d < 4 else 0
            n_t = (n_total - n_rare) // 2
            n_b = n_total - n_rare - n_t
            for ct, cnt, center in (
                ("T_cell", n_t, np.array([0.0, 0.0])),
                ("B_cell", n_b, np.array([0.0, 8.0])),
                ("Rare", n_rare, np.array([25.0, 0.0])),
            ):
                if cnt > 0:
                    u_blocks.append(center + rng.normal(0.0, 0.2, size=(cnt, 2)))
                    obs_rows.extend([{"sample": sid, "donor": f"D{d}", "timepoint": tp, "cell_type": ct}] * cnt)

    obs = pd.DataFrame(obs_rows, index=[f"c_{i}" for i in range(len(obs_rows))])
    adata = ad.AnnData(np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
    u_lat = np.vstack(u_blocks).astype(np.float32)

    class _Stub:
        def __init__(self):
            self.sample_order = list(sample_order)

        def _validate_anndata(self, a):
            return a

        def _get_obs_df(self, a):
            return a.obs

        def get_latent_representation(self, *_a, **_k):
            return u_lat

    res = differential_abundance_test(
        _Stub(),
        adata=adata,
        sample_key="sample",
        group_key="timepoint",
        cell_type_key="cell_type",
        validated_sample_order=sample_order,
        density_estimator="knn",
        k=15,
        donor_key="donor",
        min_samples_per_group=8,
        max_exact=2000,
        random_state=0,
    )
    deltas = res.attrs["donor_log_ratios"]
    # Donors D4..D9 have zero Rare cells in both pre and post -> exact 0.0 (not +log(4) = +1.386!)
    absent_deltas = deltas.loc[[f"D{d}" for d in range(4, 10)], "Rare"].to_numpy()
    np.testing.assert_array_equal(absent_deltas, np.zeros(6))
    assert abs(float(res.loc["Rare", "statistic"])) < 0.25

    # kNN DA warns cleanly when any sample has n_cells < k (here pre samples have 40 < k=50)
    with pytest.warns(UserWarning, match=r"fewer than k cells"):
        differential_abundance(
            _Stub(),
            adata=adata,
            sample_key="sample",
            density_estimator="knn",
            k=50,
            omit_original_sample=True,
        )


# ---------------------------------------------------------------------------
# 4. kNN KL leave-one-out correction & no rare-type mass extrapolation (_cohort_v2.py)
# ---------------------------------------------------------------------------


def test_decompose_knn_loo_bias_and_no_rare_type_mass_extrapolation():
    """decompose_sample_divergence includes +log(m/(m-1)) and does not divide state_ij by covered mass."""
    from hdprovi.model._cohort import _kth_cdist_pair, _kth_cdist_self

    rng = np.random.default_rng(404)
    # 1. Exact Wang et al. (2009) +log(m/(m-1)) parity on a single shifted cell type with small m=12
    x0 = rng.normal([0.0, 0.0, 0.0], 1.0, size=(12, 3))
    x1 = rng.normal([2.0, 0.0, 0.0], 1.0, size=(12, 3))
    emb = np.vstack([x0, x1])
    sids = np.array(["S0"] * 12 + ["S1"] * 12)
    cts = np.array(["T"] * 24)
    k = 5
    dec = decompose_sample_divergence(emb, sids, cts, k=k, random_state=0)

    rho0 = np.log(_kth_cdist_self(x0, k, self_match=True))
    rho1 = np.log(_kth_cdist_self(x1, k, self_match=True))
    nu01, nu10 = _kth_cdist_pair(x0, x1, k)
    loo = np.log(12.0 / 11.0)
    kl01 = 3.0 * np.mean(np.log(nu01) - rho0) + loo
    kl10 = 3.0 * np.mean(np.log(nu10) - rho1) + loo
    assert float(dec["cell_state"].sel(sample_x="S0", sample_y="S1")) == pytest.approx(max(kl01 + kl10, 0.0), rel=1e-12)

    # 2. No rare-type mass extrapolation: adding 50% skipped rare types halves Major's proportion
    # from 1.0 -> 0.5, so cell_state must scale by 0.5 (NOT stay at 1.0 by dividing by mass=0.5).
    maj0 = rng.normal([0.0, 0.0], 0.5, size=(40, 2))
    maj1 = rng.normal([3.0, 0.0], 0.5, size=(40, 2))
    dec_full = decompose_sample_divergence(
        np.vstack([maj0, maj1]),
        np.array(["S0"] * 40 + ["S1"] * 40),
        np.array(["Major"] * 80),
        k=8,
        random_state=0,
    )
    # Add 40 cells per sample spread across 10 rare types (4 cells each < k+1=9 -> all skipped!)
    rare_pts0 = rng.normal([10.0, 10.0], 0.5, size=(40, 2))
    rare_pts1 = rng.normal([10.0, 10.0], 0.5, size=(40, 2))
    rare_labels = [f"Rare_{i // 4}" for i in range(40)]
    emb_mix = np.vstack([maj0, rare_pts0, maj1, rare_pts1])
    sids_mix = np.array(["S0"] * 80 + ["S1"] * 80)
    cts_mix = np.array(["Major"] * 40 + rare_labels + ["Major"] * 40 + rare_labels)
    with pytest.warns(UserWarning, match="skipped"):
        dec_mix = decompose_sample_divergence(emb_mix, sids_mix, cts_mix, k=8, random_state=0)

    assert float(dec_mix["covered_mass"].sel(sample_x="S0", sample_y="S1")) == pytest.approx(0.5)
    assert float(dec_mix["cell_state"].sel(sample_x="S0", sample_y="S1")) == pytest.approx(
        0.5 * float(dec_full["cell_state"].sel(sample_x="S0", sample_y="S1")),
        rel=1e-12,
    )


# ---------------------------------------------------------------------------
# 5. Covariate transfer & OT pairing (_perturb_counterfactual.py)
# ---------------------------------------------------------------------------


def test_predict_covariate_unseen_combo_and_partial_panel_mask():
    """Unseen categorical combinations set is_extrapolation=True + warn; impute_unmeasured=False masks partial proteins."""
    import scvi

    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    lanes = fx["lanes"]
    prots = list(fx["adt_features"])
    isotypes = list(fx["isotype_names"])

    # Assign 'sex' so (control, F), (control, M), (treated, M) exist, while (treated, F) is UNSEEN!
    sex_map = {
        "S_0": "F",
        "S_1": "F",
        "S_2": "M",
        "S_3": "M",
        "S_4": "M",
        "S_5": "M",
        "S_6": "M",
        "S_7": "M",
    }
    adata.obs["sex"] = adata.obs["sample"].astype(str).map(sex_map)

    # Drop P_0 from S_7 only -> P_0 is partially measured across training donors
    measured = {s: list(prots) for s in sorted(lanes)}
    measured["S_7"] = [p for p in prots if p != "P_0"]
    amb = estimate_adt_ambient_per_sample(
        {s: lanes[s] for s in sorted(lanes)}, adt_features=prots, index_key="sample", method="umi_window"
    )
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=isotypes,
        measured_proteins_by_sample=measured,
        n_latent=4,
        n_latent_u=4,
        n_latent_sample=2,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64, enable_progress_bar=False)

    targets = pd.DataFrame(
        {"condition": ["control", "treated"], "sex": ["F", "F"]},
        index=["seen_ctrl_F", "unseen_trt_F"],
    )
    with pytest.warns(UserWarning, match="unseen categorical combination"):
        pred = model.predict_covariate_counterfactual(
            adata,
            sample_cov_keys=["condition", "sex"],
            target_covariates=targets,
            indices=np.arange(10),
            impute_unmeasured=False,
        )
    assert bool(pred["is_unseen_combination"].sel(target_profile="seen_ctrl_F")) is False
    assert bool(pred["is_extrapolation"].sel(target_profile="seen_ctrl_F")) is False
    assert bool(pred["is_unseen_combination"].sel(target_profile="unseen_trt_F")) is True
    assert bool(pred["is_extrapolation"].sel(target_profile="unseen_trt_F")) is True

    # P_0 was missing in 1 training donor (S_7) -> masked to NaN when impute_unmeasured=False
    assert np.isnan(pred["protein_native"].sel(protein="P_0").values).all()
    assert np.isnan(pred["protein_foreground_probability"].sel(protein="P_0").values).all()
    assert np.isfinite(pred["protein_native"].sel(protein="P_1").values).all()

    # With impute_unmeasured=True, P_0 is finite
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pred_imp = model.predict_covariate_counterfactual(
            adata,
            sample_cov_keys=["condition", "sex"],
            target_covariates=targets,
            indices=np.arange(10),
            impute_unmeasured=True,
        )
    assert np.isfinite(pred_imp["protein_native"].sel(protein="P_0").values).all()


def test_ot_pairing_absolute_row_mass_floor_and_partial_panel_w_denom_threshold(quick_multidonor_model, monkeypatch):
    """OT pairing flags low_support when >50% of cells are unmatched and requires w_denom >= 0.5 for partial-panel protein."""
    import hdprovi.model._perturb_counterfactual as pc_mod

    model = quick_multidonor_model["model"]
    adata = quick_multidonor_model["adata"]

    # Case 1: >50% of group1 cells (75%) sit far away in u-space with no matching controls
    rng = np.random.default_rng(505)
    orig_extract = pc_mod._extract_observed_log_features

    def fake_extract_majority_unmatched(m, ad_obj, cell_idx, **kw):
        u, rna, prot = orig_extract(m, ad_obj, cell_idx, **kw)
        conds = ad_obj.obs["condition"].iloc[cell_idx].astype(str).to_numpy()
        u_mod = np.zeros_like(u)
        if (conds == "treated").all():
            n = len(cell_idx)
            n_match = n // 4  # only 25% matched, 75% far away unmatched!
            u_mod[:n_match] = rng.normal(0.0, 0.15, size=(n_match, u.shape[1]))
            u_mod[n_match:] = 30.0 + rng.normal(0.0, 0.15, size=(n - n_match, u.shape[1]))
        else:
            u_mod[:] = rng.normal(0.0, 0.15, size=u.shape)
        return u_mod, rna, prot

    monkeypatch.setattr(pc_mod, "_extract_observed_log_features", fake_extract_majority_unmatched)
    ot_maj = model.ot_counterfactual_pairing(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        max_cells_per_group=40,
        reg=0.05,
        reg_m=0.1,
        random_state=0,
    )
    g1_df = ot_maj["group1_cells"]
    n1 = len(g1_df)
    n_match = n1 // 4
    # Because 75% of cells are unmatched, their median-normalized marginal_mass_ratio is ~1.0
    # (so row_mass_rel < 0.1 alone would miss them!), yet absolute row_ratio < 0.05 flags all of them!
    assert float(g1_df.iloc[n_match:]["marginal_mass_ratio"].median()) >= 0.5
    assert bool(g1_df.iloc[n_match:]["low_support"].all()) is True
    assert bool((~g1_df.iloc[:n_match]["low_support"]).all()) is True
    assert ot_maj["ite_rna"].iloc[n_match:].isna().all().all()
    assert ot_maj["ite_protein_native"].iloc[n_match:].isna().all().all()

    # Case 2: Partial-panel control protein requires w_denom >= 0.5 (not > 1e-12)
    def fake_extract_partial_ctrl(m, ad_obj, cell_idx, **kw):
        u, rna, prot = orig_extract(m, ad_obj, cell_idx, **kw)
        conds = ad_obj.obs["condition"].iloc[cell_idx].astype(str).to_numpy()
        u_mod = np.zeros_like(u)
        prot_mod = prot.copy()
        n = len(cell_idx)
        half = n // 2
        if (conds == "treated").all():
            # Cluster A (first half) at 0, Cluster B (second half) at 4
            u_mod[:half] = rng.normal(0.0, 0.05, size=(half, u.shape[1]))
            u_mod[half:] = 4.0 + rng.normal(0.0, 0.05, size=(n - half, u.shape[1]))
            prot_mod[:] = 2.0
        else:
            # Control Cluster A (first half) is RNA-only on protein 0 (NaN); Control Cluster B measured protein 0
            u_mod[:half] = rng.normal(0.0, 0.05, size=(half, u.shape[1]))
            u_mod[half:] = 4.0 + rng.normal(0.0, 0.05, size=(n - half, u.shape[1]))
            prot_mod[:] = 1.0
            prot_mod[:half, 0] = np.nan
        return u_mod, rna, prot_mod

    monkeypatch.setattr(pc_mod, "_extract_observed_log_features", fake_extract_partial_ctrl)
    ot_pp = model.ot_counterfactual_pairing(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        max_cells_per_group=40,
        reg=0.1,
        reg_m=float("inf"),  # balanced OT so tail coupling weights exist (> 1e-12) between clusters A and B
        random_state=0,
    )
    ite_p0 = ot_pp["ite_protein_native"].iloc[:, 0].to_numpy()
    half = len(ite_p0) // 2
    # Cluster A perturbed cells pair predominantly with RNA-only Cluster A controls -> w_denom < 0.5 -> NaN!
    assert np.isnan(ite_p0[:half]).all()
    # Cluster B perturbed cells pair with stained Cluster B controls -> w_denom >= 0.5 -> finite (~1.0)!
    assert np.isfinite(ite_p0[half:]).all()
    np.testing.assert_allclose(ite_p0[half:], 1.0, atol=0.1)


# ---------------------------------------------------------------------------
# 6. Pseudobulk nested-donor warning & docstrings (_pseudobulk.py, _ensemble.py)
# ---------------------------------------------------------------------------


def test_export_pseudobulk_warns_when_registered_donor_key_differs_from_sample_key():
    """export_pseudobulk emits a UserWarning when registered donor_key != sample_key, and stays silent when equal."""
    import scvi

    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    donor_map = {f"S_{i}": f"D_{i // 2}" for i in range(8)}
    adata.obs["bio_donor"] = adata.obs["sample"].astype(str).map(donor_map)
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        donor_key="bio_donor",
    )
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    model.train(max_epochs=1, accelerator="cpu", batch_size=64, enable_progress_bar=False)

    with pytest.warns(UserWarning, match=r"registered donor_key='bio_donor'"):
        pb = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, n_draws=2)
    assert "T_cell" in pb

    # Explicitly collapsing by donor_key suppresses the nested-donor warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pb_donor = model.export_pseudobulk(
            adata, cell_type_key="cell_type", sample_key="bio_donor", min_cells=5, n_draws=2
        )
    assert not [w for w in caught if "registered donor_key" in str(w.message)]
    assert pb_donor["T_cell"].n_obs == 4


def test_docstrings_clarify_treat_scope_pseudobulk_counts_and_ensemble_usage():
    """Verify honest scope & usage documentation on DE, export_pseudobulk, and combine_hdprovi_seed_results."""
    de_doc = donor_bootstrapped_differential_expression.__doc__ or ""
    assert "limma::treat" in de_doc
    assert "exploratory screening" in de_doc
    assert "export_pseudobulk" in de_doc

    pb_doc = export_pseudobulk.__doc__ or ""
    assert "rna_ambient_clean" in pb_doc
    assert "Do **not** pass float" in pb_doc or "raw integer counts" in pb_doc

    ens_doc = combine_hdprovi_seed_results.__doc__ or ""
    assert "random_state" in ens_doc
    assert "differential_expression" in ens_doc
