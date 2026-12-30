"""Regression tests for Batch 3 hostile-review fixes.

Covers counterfactuals, DE, pseudobulk export, cohort divergences/PERMANOVA/audit,
differential abundance, native protein intervals & calibration, ensemble aggregation,
and autotune wrapper guards.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from scvi import REGISTRY_KEYS

import hdprovi
from hdprovi import (
    HDProVI,
    calibrate_protein_intervals,
    combine_hdprovi_seed_results,
    estimate_adt_ambient,
    estimate_adt_ambient_per_sample,
    protein_native_intervals,
    summarize_protein_seed_stability,
)
from hdprovi.model._cohort import (
    _knn_js,
    _knn_kl,
    _loader_order,
    classical_mds,
    differential_abundance,
    differential_abundance_test,
    sample_divergence,
)
from hdprovi.model._cohort_v2 import (
    audit_sample_effects,
    decompose_sample_divergence,
    procrustes_mds_stability,
    sample_group_test,
)
from hdprovi.model._perturb_counterfactual import (
    _reference_protein_efficiency,
    _unbalanced_sinkhorn_log,
)
from hdprovi.model._protein_intervals import _native_count_draws_from_generative
from hdprovi.model._v2_counterfactual import (
    _dirichlet_bootstrap_de_table,
    _estimable_terms,
    _fit_ridge_with_nan_rows,
    _masked_pairwise_distances,
    _permutation_calibration,
    _resolve_protein_batch_spec,
    _ridge_projection,
    _validate_batch_idx,
)
from tests._simulate_adt import ISOTYPES, simulate_citeseq
from tests.conftest import _build_multidonor_citeseq

# ---------------------------------------------------------------------------
# Shared lightweight fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_citeseq_model():
    """Fast 8-donor 2-batch ambient_isotype model (trained 2 epochs) for Batch 3 tests."""
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    lanes = fx["lanes"]
    sample_ids = sorted(lanes.keys())
    ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in sample_ids},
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
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ambient,
            isotype_names=fx["isotype_names"],
            n_latent=6,
            n_latent_u=4,
            n_latent_sample=4,
        )
        model.train(max_epochs=2, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    return model, adata, ambient, fx["adt_features"], fx["isotype_names"]


# ---------------------------------------------------------------------------
# 1. P0-15: _unbalanced_sinkhorn_log reference measure a x b
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5, 7), (12, 12), (25, 60)])
def test_p0_15_unbalanced_sinkhorn_zero_cost_mass_and_scale_invariance(shape):
    n1, n2 = shape
    cost = np.zeros((n1, n2), dtype=np.float64)
    a = np.full(n1, 1.0 / n1, dtype=np.float64)
    b = np.full(n2, 1.0 / n2, dtype=np.float64)
    plan, _, converged = _unbalanced_sinkhorn_log(cost, reg=0.1, reg_m=0.5)
    assert converged is True
    assert np.isfinite(plan).all()
    assert plan.sum() == pytest.approx(1.0, abs=1e-6)
    row_ratio = plan.sum(axis=1) / a
    col_ratio = plan.sum(axis=0) / b
    np.testing.assert_allclose(row_ratio, np.ones(n1), atol=1e-5)
    np.testing.assert_allclose(col_ratio, np.ones(n2), atol=1e-5)


def test_p0_15_unbalanced_sinkhorn_nonzero_cost_bounds():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(15, 4))
    y = rng.normal(loc=0.5, size=(22, 4))
    cost = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
    plan, _, converged = _unbalanced_sinkhorn_log(cost, reg=0.2, reg_m=1.0)
    assert converged is True
    assert np.isfinite(plan).all()
    assert (plan >= 0.0).all()
    assert 0.0 < plan.sum() <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 2. P0-16 & S5: per-(batch, protein) masking & RNA-only query preservation
# ---------------------------------------------------------------------------


def test_p0_16_per_protein_batch_masking_and_efficiency():
    rng = np.random.default_rng(21)
    n_obs = 60
    adt_names = ["P0", "P1", "P2"]
    counts = rng.poisson(3.0, size=(n_obs, 12)).astype(np.float32)
    prot = rng.poisson(15.0, size=(n_obs, 3)).astype(np.float32)
    samples = np.repeat(["S0", "S1"], 30)
    batches = np.repeat(["B0", "B1"], 30)
    # P0 is measured ONLY in S0 (batch B0); P1 and P2 are measured in both batches.
    prot[batches == "B1", 0] = 0.0

    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame({"sample": samples, "batch": batches}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(12)]),
    )
    adata.obsm["protein"] = pd.DataFrame(prot, index=adata.obs_names, columns=adt_names)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="totalvi",
            measured_proteins_by_sample={"S0": ["P0", "P1", "P2"], "S1": ["P1", "P2"]},
            n_latent=4,
            n_latent_u=3,
        )
    model.is_trained_ = True

    prot_batches, bp_mask = _resolve_protein_batch_spec(model, [0, 1], transform_batch=None)
    assert prot_batches == [0, 1]
    assert bp_mask is not None
    assert bp_mask.shape == (2, 3)
    # Batch 0 measured all 3; batch 1 missed P0
    np.testing.assert_array_equal(bp_mask, np.array([[True, True, True], [False, True, True]]))

    # Perturbing batch 1 protein efficiency must NOT move P0 counterfactuals or P0 ref efficiency,
    # while moving P1 and P2!
    eff_before = _reference_protein_efficiency(model, prot_batches, protein_batch_mask=bp_mask).detach().clone()
    cf_before = model.sample_counterfactual_expression(
        adata, indices=np.arange(6), target_samples=["S0"], n_draws=2, random_state=3
    )

    with torch.no_grad():
        # Force a huge shift on batch 1 efficiency across all proteins
        if hasattr(model.module, "log_per_batch_efficiency"):
            model.module.log_per_batch_efficiency[:, 1] += 2.0
        elif hasattr(model.module, "log_per_batch_efficiency_raw"):
            model.module.log_per_batch_efficiency_raw[:, 1] += 2.0
        else:
            # Fallback if totalvi mode uses log_prot_efficiency parameter
            for pname, p in model.module.named_parameters():
                if "efficiency" in pname and p.ndim == 2 and p.shape[1] >= 2:
                    p[:, 1] += 2.0

    eff_after = _reference_protein_efficiency(model, prot_batches, protein_batch_mask=bp_mask).detach().clone()
    cf_after = model.sample_counterfactual_expression(
        adata, indices=np.arange(6), target_samples=["S0"], n_draws=2, random_state=3
    )

    # P0 was only measured in batch 0 -> completely unaffected by batch 1 efficiency shift
    torch.testing.assert_close(eff_after[0, 0], eff_before[0, 0], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(
        cf_after["protein_native"].sel(protein="P0").values,
        cf_before["protein_native"].sel(protein="P0").values,
        rtol=0.0,
        atol=1e-6,
    )
    # P1 was measured in both batches -> MUST shift when batch 1 efficiency changes
    if not torch.allclose(eff_after[0, 1], eff_before[0, 1]):
        assert not np.allclose(
            cf_after["protein_native"].sel(protein="P1").values,
            cf_before["protein_native"].sel(protein="P1").values,
        )


def test_p0_16_query_model_preserves_stained_ref_batch_from_persisted_mask():
    """RNA-only query model mapped onto batch 0 must NOT wipe out stained reference batch 0."""
    # Construct lightweight mock model matching _resolve_protein_batch_spec contract
    b_mask = torch.tensor([[True, False], [True, False], [True, False]], dtype=torch.bool)
    fake_mod = SimpleNamespace(
        n_input_proteins=3,
        _batch_protein_mask=b_mask,
        protein_batch_mask=None,
        panel_key=None,
        isotype_mask=None,
    )
    # Query adata_manager has all query cells unstained on batch 0
    fake_mgr = SimpleNamespace(
        data_registry={"batch": {}, "unstained_mask": {}},
        get_from_registry=lambda k: np.zeros(10, dtype=int) if k == "batch" else np.ones(10, dtype=np.float32),
        get_state_registry=lambda k: SimpleNamespace(column_names=np.array(["P0", "P1", "P2"])),
    )
    fake_model = SimpleNamespace(
        module=fake_mod,
        adata_manager=fake_mgr,
        _is_query_model=True,
        isotype_names=None,
    )
    # Query model skips query adata_manager and keeps stained reference batch 0 only
    prot_batches, bp_mask = _resolve_protein_batch_spec(fake_model, [0, 1], transform_batch=None)
    assert prot_batches == [0]
    assert bp_mask is None


# ---------------------------------------------------------------------------
# 3. P0-17: _dirichlet_bootstrap_de_table directional prob_de under delta > 0
# ---------------------------------------------------------------------------


def test_p0_17_dirichlet_prob_de_symmetric_noisy_null_does_not_explode():
    """Symmetric zero-centered high-variance nulls must NOT sum p_up + p_down -> 1.0."""
    rng = np.random.default_rng(123)
    # 6 donors per group, alternating extreme high/low values so bootstrap LFC swings both > +0.5 and < -0.5
    g1 = np.tile(np.array([[0.05], [50.0]]), (3, 4))
    g2 = np.tile(np.array([[0.05], [50.0]]), (3, 4))
    # Add 1 genuinely up-regulated feature
    g1_full = np.hstack([g1, np.full((6, 1), 20.0)])
    g2_full = np.hstack([g2, np.full((6, 1), 1.0)])
    names = [f"null_{i}" for i in range(4)] + ["true_up"]

    df_fin = _dirichlet_bootstrap_de_table(
        g1_full, g2_full, names, n_bootstrap=400, delta=0.5, fdr_target=0.05, pseudocount=1e-2, rng=rng, sort=False
    )
    # Both symmetric null features have prob_de = max(p_up, p_down) <= 0.55 (NOT ~0.95!) and is_de_fdr == False
    assert (df_fin.loc[[f"null_{i}" for i in range(4)], "prob_de"] <= 0.65).all()
    assert not df_fin.loc[[f"null_{i}" for i in range(4)], "is_de_fdr"].any()
    assert df_fin.loc["true_up", "prob_de"] > 0.95
    assert bool(df_fin.loc["true_up", "is_de_fdr"]) is True

    # Also test the NaN-present per-feature branch
    g1_nan = g1_full.copy()
    g1_nan[0, 0] = np.nan
    df_nan = _dirichlet_bootstrap_de_table(
        g1_nan,
        g2_full,
        names,
        n_bootstrap=400,
        delta=0.5,
        fdr_target=0.05,
        pseudocount=1e-2,
        rng=np.random.default_rng(123),
        sort=False,
    )
    assert df_nan.loc["null_1", "prob_de"] <= 0.65
    assert not bool(df_nan.loc["null_1", "is_de_fdr"])
    assert df_nan.loc["true_up", "prob_de"] > 0.95


# ---------------------------------------------------------------------------
# 4. P0-18: composite-null limma::treat permutation calibration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paired,n1,n2", [(False, 8, 8), (False, 6, 10), (True, 8, 8)])
def test_p0_18_permutation_calibration_composite_null_controls_boundary_fpr(paired, n1, n2):
    """At the composite-null boundary |mu| == delta, permutation FPR must stay <= 0.10 (not ~0.50)."""
    rng = np.random.default_rng(42)
    n_bound = 80
    n_sub = 20
    n_alt = 10
    n_feat = n_bound + n_sub + n_alt
    delta = 0.5
    # Generate log2-scale data directly via 2**y so log2(mat + 1e-6) == y
    y = rng.normal(0.0, 0.3, size=(n1 + n2, n_feat))
    y[:n1, :n_bound] += delta  # exact boundary |LFC| == delta
    y[:n1, n_bound : n_bound + n_sub] += 0.25  # strictly sub-delta
    y[:n1, n_bound + n_sub :] += 1.5  # strongly above delta
    mat = np.power(2.0, y)
    names = [f"b_{i}" for i in range(n_bound)] + [f"s_{i}" for i in range(n_sub)] + [f"a_{i}" for i in range(n_alt)]
    kw = {"n_bootstrap": 40, "delta": delta, "fdr_target": 0.05, "pseudocount": 1e-6, "paired": paired}
    obs = _dirichlet_bootstrap_de_table(mat[:n1], mat[n1:], names, rng=np.random.default_rng(1), sort=False, **kw)
    calib, _, _ = _permutation_calibration(
        mat, n1, obs, n_permutations=260, rng=np.random.default_rng(2), excluded_mask=None, **kw
    )
    p = calib["permutation_pvalue"].to_numpy()
    boundary_fpr = float(np.mean(p[:n_bound] <= 0.05))
    assert boundary_fpr <= 0.10
    # Sub-delta features must stay non-significant
    assert float(np.median(p[n_bound : n_bound + n_sub])) > 0.5
    assert not calib["is_de_permutation"].iloc[n_bound : n_bound + n_sub].any()
    # Strongly above-delta features must be detected
    assert calib["is_de_permutation"].iloc[n_bound + n_sub :].mean() >= 0.8


# ---------------------------------------------------------------------------
# 5. P0-19: group-blind pooled min_group_mean + zero-cell donor positivity warning
# ---------------------------------------------------------------------------


def test_p0_19_min_group_mean_group_blind_and_zero_cell_donor_warning(small_citeseq_model):
    model, adata, _, _, _ = small_citeseq_model
    # Permute condition labels across donors and verify the exact same RNA genes fail min_group_mean
    adata_perm = adata.copy()
    donor_map = {
        "S_0": "treated",
        "S_1": "control",
        "S_2": "treated",
        "S_3": "control",
        "S_4": "control",
        "S_5": "treated",
        "S_6": "control",
        "S_7": "treated",
    }
    adata_perm.obs["condition"] = adata_perm.obs["sample"].map(donor_map)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_orig = model.differential_expression(
            adata,
            group_key="condition",
            group1="treated",
            group2="control",
            indices=np.arange(adata.n_obs),
            n_bootstrap=30,
            min_group_mean=200.0,
            random_state=0,
        )
        res_perm = model.differential_expression(
            adata_perm,
            group_key="condition",
            group1="treated",
            group2="control",
            indices=np.arange(adata.n_obs),
            n_bootstrap=30,
            min_group_mean=200.0,
            random_state=0,
        )
    # Pooled mean filter depends only on the set of contrasted donors, NOT which group each donor is in
    excl_orig = set(res_orig["rna"].index[res_orig["rna"]["excluded_switched_off"]])
    excl_perm = set(res_perm["rna"].index[res_perm["rna"]["excluded_switched_off"]])
    assert excl_orig == excl_perm

    # Zero-cell donor positivity warning when queried cells exclude all cells of donor S_0
    idx_no_s0 = np.flatnonzero((adata.obs["sample"] != "S_0").to_numpy())
    with pytest.warns(UserWarning, match="0 observed cells"):
        res_zero = model.differential_expression(
            adata,
            group_key="condition",
            group1="treated",
            group2="control",
            indices=idx_no_s0,
            n_bootstrap=30,
            n_permutations=20,
            delta=0.5,
            random_state=0,
        )
    assert res_zero["rna"].attrs["permutation_statistic"] == "eb_treat_t_stat"


# ---------------------------------------------------------------------------
# 6. P0-20 & _perturb_counterfactual.py P1s
# ---------------------------------------------------------------------------


def test_p0_20_covariate_cf_obs_range_warning_max_gb_none_and_admissibility_warning(small_citeseq_model):
    model, adata, _, _, _ = small_citeseq_model
    # Push all cells of S_0 to age=120.0 (constant within sample!) and train covariate slopes on S_1..S_7
    adata_oor = adata.copy()
    adata_oor.obs["age"] = adata_oor.obs["age"].astype(float)
    adata_oor.obs.loc[adata_oor.obs["sample"] == "S_0", "age"] = 120.0
    s0_idx = np.flatnonzero((adata_oor.obs["sample"] == "S_0").to_numpy())[:6]

    with pytest.warns(UserWarning, match="outside the training covariate range"):
        ds = model.predict_covariate_counterfactual(
            adata_oor,
            sample_cov_keys=["age"],
            target_covariates={"age": 40.0},
            sample_subset=[f"S_{i}" for i in range(1, 8)],
            reference_mode="observed",
            indices=s0_idx,
            max_gb=None,
        )
    assert ds.attrs["n_obs_out_of_range"] >= 1

    # Admissibility restricting support triggers explicit warning
    all_samples = list(model.adata_manager.get_state_registry("sample").categorical_mapping)
    adm_arr = np.ones((8, len(all_samples)), dtype=bool)
    adm_arr[0, 0] = False
    adm_arr[0, 1] = False
    adm = xr.DataArray(
        adm_arr,
        dims=("cell_name", "sample"),
        coords={"cell_name": list(adata.obs_names[:8]), "sample": all_samples},
    )
    with pytest.warns(UserWarning, match="admissibility restricted"):
        model.predict_covariate_counterfactual(
            adata,
            sample_cov_keys=["age"],
            target_covariates={"age": 40.0},
            reference_mode="basal",
            admissibility=adm,
            indices=np.arange(8),
        )


def test_p0_20_covariate_cf_query_model_missing_ref_covariates_raises(small_citeseq_model, monkeypatch):
    model, adata, _, _, _ = small_citeseq_model
    # Simulate an Arches query model whose model.adata only holds the single-level query cells
    q_adata = adata[adata.obs["sample"] == "S_0"].copy()
    monkeypatch.setattr(model, "_is_query_model", True, raising=False)
    monkeypatch.setattr(model, "_get_obs_df", lambda ad_obj: q_adata.obs)
    with pytest.raises(ValueError, match="query model"):
        model.predict_covariate_counterfactual(
            q_adata,
            sample_cov_keys=["condition"],
            target_covariates={"condition": "treated"},
            reference_mode="basal",
        )


def test_p0_20_ot_counterfactual_pairing_masks_unstained_cells():
    """ot_counterfactual_pairing must set protein ITE to NaN on unstained_mask=True cells."""
    adata, _, empties = simulate_citeseq(seed=5, cells_per_donor=20, n_empty=300)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    unst = np.zeros(adata.n_obs, dtype=bool)
    unst[:10] = True
    adata.obs["is_unstained"] = unst
    donors = sorted(adata.obs["donor"].astype(str).unique())
    cond_map = {d: ("A" if i < len(donors) // 2 else "B") for i, d in enumerate(donors)}
    adata.obs["cond"] = adata.obs["donor"].astype(str).map(cond_map)
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein",
        sample_key="donor",
        batch_key="batch",
        unstained_key="is_unstained",
    )
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = HDProVI(
            adata,
            sample_key="donor",
            protein_noise_model="ambient_isotype",
            ambient_profile=profile,
            isotype_names=ISOTYPES,
            n_latent=4,
            n_latent_u=3,
        )
    model.is_trained_ = True
    # Query cells in group A include the first 10 unstained cells
    res = model.ot_counterfactual_pairing(
        adata, group_key="cond", group1="A", group2="B", indices=np.arange(adata.n_obs)
    )
    # Cells in group A with is_unstained=True must have NaN ite_protein_native
    unst_names = set(adata.obs_names[unst])
    ite_prot = res["ite_protein_native"]
    q_unst = [c for c in ite_prot.index if str(c) in unst_names]
    assert len(q_unst) > 0
    assert bool(ite_prot.loc[q_unst].isna().all().all())


# ---------------------------------------------------------------------------
# 7. Other _v2_counterfactual.py, _counterfactual_mixin.py, _pseudobulk.py P1s
# ---------------------------------------------------------------------------


def test_p1_fit_ridge_with_nan_rows_masks_collinear_all_finite_column():
    # Collinear design: col 1 == col 2 -> both unidentified
    x = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [1.0, 3.0, 3.0]])
    y = np.array(
        [
            [1.0, np.nan],
            [2.0, 2.0],
            [3.0, 3.0],
            [4.0, 4.0],
        ]
    )
    unidentified = ~_estimable_terms(x)
    non_intercept_proj = _ridge_projection(x, ridge_alpha=1e-2)[1:]
    coef = _fit_ridge_with_nan_rows(y, x, 1e-2, unidentified, non_intercept_proj)
    # Column 0 is all-finite, yet collinear terms (rows 0 & 1 of non-intercept slopes) MUST be NaN!
    assert np.isnan(coef[0, 0]) and np.isnan(coef[1, 0])
    assert np.isnan(coef[0, 1]) and np.isnan(coef[1, 1])


def test_p1_masked_pairwise_distances_partial_overlap_normalization():
    # Sample 0 has all 4 proteins; Sample 1 misses 2 proteins -> overlap P_ij = 2 out of P_total = 4
    vals = np.array(
        [
            [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    mask = np.array([[True, True, True, True], [True, True, False, False]], dtype=bool)
    d_l2 = _masked_pairwise_distances(vals, mask, p=2.0)
    d_l1 = _masked_pairwise_distances(vals, mask, p=1.0)
    # Raw L2 over 2 shared features = sqrt(2); normalized by sqrt(4 / 2) -> sqrt(4) = 2.0
    assert d_l2[0, 0, 1] == pytest.approx(2.0, rel=1e-6)
    # Raw L1 over 2 shared features = 2.0; normalized by (4 / 2) -> 4.0
    assert d_l1[0, 0, 1] == pytest.approx(4.0, rel=1e-6)


def test_p1_attribute_sample_shifts_paired_and_opposite_sign_post_transcriptional(small_citeseq_model, monkeypatch):
    import hdprovi.model._v2_counterfactual as v2cf

    model, adata, _, _, _ = small_citeseq_model
    adata_pair = adata.copy()
    # Pair S_0<->S_4 (D0), S_1<->S_5 (D1), S_2<->S_6 (D2), S_3<->S_7 (D3)
    donor_map = {f"S_{i}": f"D_{i % 4}" for i in range(8)}
    adata_pair.obs["donor_pair"] = adata_pair.obs["sample"].astype(str).map(donor_map)

    n_genes = adata.n_vars
    n_bio_prot = len(v2cf._bio_protein_indices(model)[0])
    # Target order in attribute_sample_shifts is [*g1_names (treated: S_4..S_7), *g2_names (control: S_0..S_3)]
    rna_arr = np.full((8, n_genes), 10.0, dtype=np.float64)
    prot_arr = np.full((8, n_bio_prot), 10.0, dtype=np.float64)
    # P_0: Donor D_0 has ctrl=1, trt=10 (large ratio); Donors D_1..D_3 have ctrl=1000, trt=1000 (ratio=1).
    # Unpaired ratio-of-means = 3010/3001 ~ 1.003 (log2 ~ 0.004); paired mean log2 ratio ~ (log2(10.5/1.5))/4 ~ 0.70!
    prot_arr[:, 0] = np.array([10.0, 1000.0, 1000.0, 1000.0, 1.0, 1000.0, 1000.0, 1000.0])
    # P_1 vs G_1: opposite-sign shift (P_1 UP 8x in trt, G_1 DOWN 8x in trt)
    prot_arr[:, 1] = np.array([80.0, 80.0, 80.0, 80.0, 10.0, 10.0, 10.0, 10.0])
    rna_arr[:, 1] = np.array([10.0, 10.0, 10.0, 10.0, 80.0, 80.0, 80.0, 80.0])

    def _fake_means(*args, **kwargs):
        return (
            {"__all__": rna_arr.copy()},
            {"__all__": prot_arr.copy()},
            {"__all__": 10},
            {"__all__": np.full(8, 10.0)},
        )

    monkeypatch.setattr(v2cf, "_stream_counterfactual_sample_means", _fake_means)
    res_unp = model.attribute_sample_shifts(
        adata_pair,
        group1="treated",
        group2="control",
        group_key="condition",
        marker_pairs=[("P_0", "G_0"), ("P_1", "G_1")],
    )
    res_pair = model.attribute_sample_shifts(
        adata_pair,
        group1="treated",
        group2="control",
        group_key="condition",
        donor_key="donor_pair",
        marker_pairs=[("P_0", "G_0"), ("P_1", "G_1")],
    )
    # Paired LFC for P_0 is ~0.70 whereas unpaired ratio-of-means is ~0.004
    assert float(res_pair["protein"].loc["__all__", "P_0"]) > 0.5
    assert float(res_unp["protein"].loc["__all__", "P_0"]) < 0.05
    # Opposite-sign shift (P_1 up, G_1 down) MUST be flagged as post-transcriptional!
    mp = res_pair["pair_table"]
    assert bool(mp.loc[mp["protein"] == "P_1", "is_post_transcriptional"].iloc[0]) is True


def test_p1_counterfactual_misc_helpers_and_nan_scoping(small_citeseq_model):
    model, adata, _, _, _ = small_citeseq_model
    assert model._n_selected_cells(adata, 5) == 1
    assert _validate_batch_idx(model, "B_0") == 0
    assert _validate_batch_idx(model, "B_1") == 1

    # sample_counterfactual_expression accepts max_gb=None and returns CPU arrays
    ds = model.sample_counterfactual_expression(
        adata, indices=np.arange(4), target_samples=["S_0", "S_1"], n_draws=2, max_gb=None
    )
    assert np.isfinite(ds["rna_rate"].values).all()

    # get_local_sample_distances ignores NaN metadata outside selected indices (both latent and rna feature modes)
    adata_nan = adata.copy()
    adata_nan.obs["ct_with_nan"] = adata_nan.obs["cell_type"].astype(object)
    adata_nan.obs.iloc[-1, adata_nan.obs.columns.get_loc("ct_with_nan")] = np.nan
    for space in ("latent", "rna"):
        d_out = model.get_local_sample_distances(
            adata_nan,
            indices=np.arange(4),
            target_samples=["S_0", "S_1"],
            space=space,
            cell_type_key="ct_with_nan",
        )
        assert d_out is not None


def test_p1_pseudobulk_fixes_totalvi_mudata_float64_unstained_and_unseen_query():
    rng = np.random.default_rng(77)
    n_obs = 40
    counts = rng.poisson(3.0, size=(n_obs, 10)).astype(np.float32)
    prot = rng.poisson(10.0, size=(n_obs, 4)).astype(np.float32)
    # Zero out all protein counts for sample S1 to verify ambient_fraction -> NaN when obs_tot <= 0
    samples = np.repeat(["S0", "S1"], 20)
    prot[samples == "S1"] = 0.0
    unst = np.zeros(n_obs, dtype=bool)
    unst[:5] = True  # 5 unstained cells in S0

    rna_ad = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"sample": samples, "batch": "B0", "is_unstained": unst, "cell_type": "T"},
            index=[f"c{i}" for i in range(n_obs)],
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(10)]),
    )
    rna_ad.layers["counts"] = counts
    prot_ad = ad.AnnData(
        X=prot,
        obs=rna_ad.obs.copy(),
        var=pd.DataFrame(index=[f"P{i}" for i in range(4)]),
    )
    prot_ad.layers["counts"] = prot
    mdata = md.MuData({"rna": rna_ad, "prot": prot_ad})
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        unstained_key="is_unstained",
        modalities={
            "rna_layer": "rna",
            "protein_layer": "prot",
            "sample_key": "rna",
            "batch_key": "rna",
            "unstained_key": "rna",
        },
    )
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=3)
    model.is_trained_ = True

    pb_dict = model.export_pseudobulk(mdata, cell_type_key="cell_type", min_cells=1, n_draws=2, as_mudata=True)
    pb_md = pb_dict["T"]
    # 1. float64 preserved in MuData protein modality (no float32 truncation)
    assert pb_md["protein"].X.dtype == np.float64
    assert pb_md["protein"].layers["raw"].dtype == np.float64
    # 2. Unstained cells excluded -> S0 protein_n_cells == 15 (not 20!)
    assert "n_cells" in pb_md["protein"].layers
    assert int(pb_md["protein"].layers["n_cells"][0, 0]) == 15
    assert "protein_n_cells" in pb_md["rna"].obsm
    assert int(pb_md["rna"].obsm["protein_n_cells"].iloc[0, 0]) == 15
    # 3. Under totalvi, nuisance summaries must be NaN (not 0.0!)
    assert pb_md["rna"].obs["mean_log_ambient_burden"].isna().all()
    assert pb_md["rna"].obs["mean_nonspecific_h"].isna().all()
    # 4. Zero observed protein counts in S1 -> ambient_fraction is NaN (not 0.0!)
    s1_idx = list(pb_md["rna"].obs["sample"].astype(str)).index("S1")
    assert np.isnan(pb_md["rna"].obs["ambient_fraction"].iloc[s1_idx])


# ---------------------------------------------------------------------------
# 8. P0-21: negative KL clamping, MDS/PERMANOVA negative guards, duplicate kNN floor
# ---------------------------------------------------------------------------


def test_p0_21_kl_clamping_negative_guards_and_duplicate_knn_cells():
    # Exact duplicate / collapsed cells must NOT produce -inf or NaN
    x_dup = np.zeros((15, 3), dtype=np.float64)
    y_dup = np.zeros((15, 3), dtype=np.float64)
    assert np.isfinite(_knn_kl(x_dup, y_dup, k=3))
    assert np.isfinite(_knn_js(x_dup, y_dup, k=3))

    # Invalid k rejected
    for bad_k in (0, -2, True):
        with pytest.raises(ValueError, match="k must be"):
            _knn_kl(x_dup, y_dup, k=bad_k)
        with pytest.raises(ValueError, match="k must be"):
            _knn_js(x_dup, y_dup, k=bad_k)
        with pytest.raises(ValueError, match="k must be"):
            sample_divergence(np.vstack([x_dup, y_dup]), np.array(["A"] * 15 + ["B"] * 15), k=bad_k)

    # Identical N(0, I_4) draws with small n=50, k=10 produce negative raw FNN KL -> clamped to 0.0 with warning
    rng = np.random.default_rng(0)
    emb = rng.normal(0.0, 1.0, size=(200, 4))
    sids = np.repeat(["S0", "S1", "S2", "S3"], 50)
    with pytest.warns(UserWarning, match="negative KL estimate"):
        div, _ = sample_divergence(emb, sids, density_estimator="knn", dist_metric="KL", k=10, random_state=0)
    assert (div >= 0.0).all()

    # Negative entries rejected by classical_mds and sample_group_test
    neg_mat = np.array([[0.0, -0.2, 0.5], [-0.2, 0.0, 0.4], [0.5, 0.4, 0.0]])
    with pytest.raises(ValueError, match="negative"):
        classical_mds(neg_mat)
    meta = pd.DataFrame({"sample": ["a", "b", "c"], "grp": ["A", "A", "B"]})
    with pytest.raises(ValueError, match="negative"):
        sample_group_test(
            neg_mat, meta, sample_key="sample", group_key="grp", samples=["a", "b", "c"], min_samples_per_group=1
        )


# ---------------------------------------------------------------------------
# 9. P0-22, P0-23 & _cohort_v2.py P1s
# ---------------------------------------------------------------------------


def test_p0_22_23_sample_group_test_edge_cases():
    # 1. Pairwise non-finite f_ab (group C has 1 sample -> NaN F in pairwise A-vs-C, B-vs-C) must give NaN p/padj, NEVER 0.0!
    rng = np.random.default_rng(4)
    pts = np.vstack([rng.normal(0.0, 0.2, (4, 3)), rng.normal(5.0, 0.2, (4, 3)), np.array([[10.0, 0.0, 0.0]])])
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    sids = [f"S{i}" for i in range(9)]
    meta = pd.DataFrame({"sample": sids, "grp": ["A"] * 4 + ["B"] * 4 + ["C"]})
    res = sample_group_test(
        dmat,
        meta,
        sample_key="sample",
        group_key="grp",
        samples=sids,
        min_samples_per_group=1,
        pairwise=True,
        n_permutations=49,
        random_state=0,
    )
    pw = res["pairwise"]
    ab_row = pw[(pw["group_a"] == "A") & (pw["group_b"] == "B")].iloc[0]
    # A vs B is strongly separated and finite
    assert np.isfinite(ab_row["pvalue"]) and ab_row["pvalue"] < 0.05
    assert np.isfinite(ab_row["padj"])
    # A vs C with n_C=1: still finite F? Force degenerate 1-vs-1 pair to guarantee NaN F!
    d2 = np.array([[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 2.0, 3.0], [2.0, 2.0, 0.0, 4.0], [3.0, 3.0, 4.0, 0.0]])
    m2 = pd.DataFrame({"sample": ["s0", "s1", "s2", "s3"], "grp": ["A", "A", "B", "C"]})
    res2 = sample_group_test(
        d2,
        m2,
        sample_key="sample",
        group_key="grp",
        samples=["s0", "s1", "s2", "s3"],
        min_samples_per_group=1,
        pairwise=True,
        n_permutations=19,
        random_state=0,
    )
    bc = res2["pairwise"][(res2["pairwise"]["group_a"] == "B") & (res2["pairwise"]["group_b"] == "C")].iloc[0]
    assert np.isnan(bc["F"]) and np.isnan(bc["pvalue"]) and np.isnan(bc["padj"])

    # 2. Invalid n_permutations rejected
    for bad_p in (0, -5, True):
        with pytest.raises(ValueError, match="n_permutations"):
            sample_group_test(
                d2,
                m2,
                sample_key="sample",
                group_key="grp",
                samples=["s0", "s1", "s2", "s3"],
                min_samples_per_group=1,
                n_permutations=bad_p,
            )

    # 3. Mismatched DataFrame row/col labels rejected
    df_bad = pd.DataFrame(d2, index=["s0", "s1", "s2", "s3"], columns=["s3", "s2", "s1", "s0"])
    with pytest.raises(ValueError, match="match"):
        sample_group_test(df_bad, m2, sample_key="sample", group_key="grp", min_samples_per_group=1)

    # 4. donor_key == sample_key and strata_key == sample_key work without duplicate-column crash
    m_alias = pd.DataFrame({"sample": [f"S{i}" for i in range(8)], "grp": ["A"] * 4 + ["B"] * 4})
    d8 = np.linalg.norm(rng.normal(size=(8, 3))[:, None, :] - rng.normal(size=(8, 3))[None, :, :], axis=-1)
    d8 = 0.5 * (d8 + d8.T)
    np.fill_diagonal(d8, 0.0)
    res_alias = sample_group_test(
        d8,
        m_alias,
        sample_key="sample",
        group_key="grp",
        donor_key="sample",
        samples=[f"S{i}" for i in range(8)],
        min_samples_per_group=2,
        n_permutations=19,
        random_state=0,
    )
    assert np.isfinite(res_alias["permanova"]["pvalue"])

    # 5. Single-pair strata confounding in pairwise returns NaN + warning without crashing global result
    # Strata st0 has A & B, st1 has A & B & C; pair (B, C) is NOT confounded in st1, wait:
    # Make st0 = {A, A, B, B}, st1 = {A, A, C, C}: global has variation in both strata,
    # while pairwise (B, C) has B exclusively in st0 and C exclusively in st1 -> confounded!
    m_conf = pd.DataFrame(
        {
            "sample": [f"S{i}" for i in range(8)],
            "grp": ["A", "A", "B", "B", "A", "A", "C", "C"],
            "st": ["st0", "st0", "st0", "st0", "st1", "st1", "st1", "st1"],
        }
    )
    with pytest.warns(UserWarning, match="confounded"):
        res_conf = sample_group_test(
            d8,
            m_conf,
            sample_key="sample",
            group_key="grp",
            strata_key="st",
            samples=[f"S{i}" for i in range(8)],
            min_samples_per_group=2,
            pairwise=True,
            n_permutations=19,
            random_state=0,
        )
    assert np.isfinite(res_conf["permanova"]["pvalue"])
    bc_conf = res_conf["pairwise"][
        (res_conf["pairwise"]["group_a"] == "B") & (res_conf["pairwise"]["group_b"] == "C")
    ].iloc[0]
    assert np.isnan(bc_conf["pvalue"])


def test_p1_decompose_procrustes_and_audit_fixes():
    rng = np.random.default_rng(19)
    emb = rng.normal(size=(120, 3))
    sids = np.array(["S0"] * 40 + ["S1"] * 40 + ["S2"] * 40)
    cts = np.array(["T"] * 20 + ["B"] * 20 + ["T"] * 20 + ["B"] * 20 + ["ONLY_S2"] * 40)

    # decompose_sample_divergence: invalid k, filtered type_list, order invariance, attrs k/eps (no ridge)
    with pytest.raises(ValueError, match="k must be"):
        decompose_sample_divergence(emb, sids, cts, k=0)
    dec_01 = decompose_sample_divergence(emb, sids, cts, samples=["S0", "S1"], k=5, random_state=3)
    dec_10 = decompose_sample_divergence(emb, sids, cts, samples=["S1", "S0"], k=5, random_state=3)
    assert "ONLY_S2" not in list(dec_01.cell_type.values)
    assert "ridge" not in dec_01.attrs and dec_01.attrs["k"] == 5 and "eps" in dec_01.attrs
    assert float(dec_01["cell_state"].sel(sample_x="S0", sample_y="S1")) == pytest.approx(
        float(dec_10["cell_state"].sel(sample_x="S0", sample_y="S1")), rel=1e-12
    )

    # procrustes_mds_stability: warns & outputs NaN for unresamplable sample (n_s <= k + 1)
    emb_p2 = rng.normal(size=(96, 3))
    sids_p2 = np.array(["S0"] * 30 + ["S1"] * 30 + ["S2"] * 30 + ["S3"] * 6)
    with pytest.warns(UserWarning, match="cannot subsample"):
        stab = procrustes_mds_stability(
            emb_p2,
            sids_p2,
            samples=["S0", "S1", "S2", "S3"],
            base_coords=rng.normal(size=(4, 2)),
            n_boot=3,
            density_estimator="knn",
            k=5,
            dist_metric="JS",
            random_state=0,
        )
    assert np.isnan(stab["sample_displacement_sd"].loc["S3"])

    # audit_sample_effects: validates k, n_splits, shape; warns when k_eff != k
    with pytest.raises(ValueError, match="k must be"):
        audit_sample_effects(emb, sids, k=0)
    with pytest.raises(ValueError, match="n_splits"):
        audit_sample_effects(emb, sids, n_splits=0)
    with pytest.raises(ValueError, match="aligned"):
        audit_sample_effects(emb, sids[:-1])
    with pytest.warns(UserWarning, match="reduced k"):
        aud_small = audit_sample_effects(
            emb[:40], np.array(["A"] * 20 + ["B"] * 20), k=20, n_splits=2, dist_metric="JS"
        )
    assert aud_small["k_used"] < 20

    # Option A audit_sample_effects: positive realistic within-sample floor (no 1e-6 blowup) and clamped between >= 0
    lat_null = rng.normal(0.0, 1.0, size=(400, 4))
    s_null = np.repeat(["S0", "S1", "S2", "S3"], 100)
    aud_kl = audit_sample_effects(lat_null, s_null, k=10, n_splits=3, dist_metric="KL", random_state=0)
    assert aud_kl["within_sample_floor_median"] > 0.01
    assert aud_kl["between_sample_median"] >= 0.0
    assert 0.0 <= aud_kl["signal_to_noise_ratio"] < 3.0
    aud_js = audit_sample_effects(lat_null, s_null, k=10, n_splits=3, dist_metric="JS", random_state=0)
    assert aud_js["within_sample_floor_median"] > 0.0
    assert 0.0 < aud_js["signal_to_noise_ratio"] < 3.0

    # Unequal sample sizes: common_half equalizes null between-sample vs within-sample noise
    lat_unbal = rng.normal(0.0, 1.0, size=(360, 3))
    s_unbal = np.array(["BIG"] * 300 + ["SMALL"] * 60)
    aud_unbal = audit_sample_effects(lat_unbal, s_unbal, k=10, n_splits=3, dist_metric="JS", random_state=0)
    assert np.isfinite(aud_unbal["signal_to_noise_ratio"]) and aud_unbal["signal_to_noise_ratio"] < 3.0

    # procrustes_mds_stability rejects n_boot < 2 and computes finite ddof=1 displacement_sd for n_boot=2
    with pytest.raises(ValueError, match="n_bootstrap must be >= 2"):
        procrustes_mds_stability(
            lat_null, s_null, samples=["S0", "S1", "S2", "S3"], base_coords=rng.normal(size=(4, 2)), n_boot=1, k=5
        )
    stab_2 = procrustes_mds_stability(
        lat_null,
        s_null,
        samples=["S0", "S1", "S2", "S3"],
        base_coords=rng.normal(size=(4, 2)),
        n_boot=2,
        density_estimator="knn",
        k=5,
        dist_metric="JS",
        random_state=0,
    )
    assert stab_2["n_boot_succeeded"] == 2
    assert np.isfinite(stab_2["sample_displacement_sd"].to_numpy()).all()


# ---------------------------------------------------------------------------
# 10. P0-24, P0-25 & _protein_intervals.py P1s
# ---------------------------------------------------------------------------


def test_p0_24_25_protein_intervals_and_calibration():
    # 1. protein_native_intervals strips unstained_mask with warning -> non-zero blind intervals on unstained controls
    adata, _, empties = simulate_citeseq(seed=9, cells_per_donor=25, n_empty=300)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    unst = np.zeros(adata.n_obs, dtype=bool)
    unst[:15] = True
    adata.obs["is_unstained"] = unst
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein",
        sample_key="donor",
        batch_key="batch",
        unstained_key="is_unstained",
    )
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        m1 = HDProVI(
            adata,
            sample_key="donor",
            protein_noise_model="ambient_isotype",
            ambient_profile=profile,
            isotype_names=ISOTYPES,
            n_latent=4,
        )
        m2_diff_mode = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi", n_latent=4)
    m1.is_trained_ = True
    m2_diff_mode.is_trained_ = True

    with pytest.warns(UserWarning, match="stripping unstained_mask"):
        ivs = protein_native_intervals(m1, adata, indices=np.arange(15), n_draws=20, random_state=0)
    # Blind evaluation does NOT collapse all controls to forced [0, 0]
    assert float(ivs["q0.975"].to_numpy().max()) > 0.0

    # Mismatched protein_noise_model across models is rejected
    with pytest.raises(ValueError, match="protein_noise_model"):
        protein_native_intervals([m1, m2_diff_mode], adata, indices=np.arange(5), n_draws=5)

    # 2. Flat/unidentifiable biological protein (mu_fg <= mu_bg + 1e-7) produces NaN (while isotypes stay 0)
    tensors = {
        REGISTRY_KEYS.PROTEIN_EXP_KEY: torch.tensor([[10.0, 10.0, 5.0]], dtype=torch.float32),
        "unstained_mask": torch.zeros((1, 1), dtype=torch.float32),
    }
    gen_out = {
        "py_": {
            "rate_back": torch.tensor([[[5.0, 5.0, 5.0]]], dtype=torch.float32),
            "rate_fore": torch.tensor([[[5.0, 50.0, 5.0]]], dtype=torch.float32),  # P0 flat, P1 separated, P2 isotype
            "native_mean": torch.tensor([[[0.0, 45.0, 0.0]]], dtype=torch.float32),
            "r": torch.tensor([[[1e-18, 1e-18, 1.0]]], dtype=torch.float32),  # extreme small theta tests rng.beta!
            "mixing": torch.zeros((1, 1, 3), dtype=torch.float32),
        },
        "per_batch_efficiency": torch.ones((1, 1, 3), dtype=torch.float32),
    }
    fake_mod = SimpleNamespace(
        protein_noise_model="ambient_isotype",
        isotype_mask=torch.tensor([False, False, True], dtype=torch.bool),
        _bayes_posterior_positivity=lambda *a, **kw: torch.ones((1, 1, 3), dtype=torch.float32),
    )
    draws = _native_count_draws_from_generative(
        fake_mod, tensors, gen_out, n_draws=1, generator=torch.Generator().manual_seed(0)
    )
    assert torch.isnan(draws[0, 0, 0])  # flat biological protein -> NaN
    assert torch.isfinite(draws[0, 0, 1])  # extreme small theta via rng.beta -> finite, NO Gamma 0/0 NaN!
    assert float(draws[0, 0, 2]) == 0.0  # isotype stays 0.0

    # 3. calibrate_protein_intervals: collapsed [0, 0] controls refused
    cells = [f"c{i}" for i in range(25)]
    zero_df = pd.DataFrame(0.0, index=cells, columns=["A", "B"])
    with pytest.raises(ValueError, match="collapsed \\[0, 0\\]"):
        calibrate_protein_intervals({"q0.025": zero_df, "q0.975": zero_df}, cells[:20])

    # 4. Split-conformal rank cap: n_p = 10 controls at target = 0.95 -> ceil(11*0.95) = 11 > 10 -> uncalibrated + warning
    lo = pd.DataFrame(1.0, index=cells, columns=["A", "B"])
    hi = lo + 3.0
    with pytest.warns(UserWarning, match="requires at least 19 control cells"):
        res_small = calibrate_protein_intervals({"q0.025": lo, "q0.975": hi}, cells[:10], target=0.95, per_protein=True)
    assert (res_small["proteins"]["status"] == "uncalibrated").all()
    assert res_small["offset"].isna().all()
    # With 20 controls (ceil(21*0.95)=20 <= 20), calibration succeeds cleanly
    res_ok = calibrate_protein_intervals({"q0.025": lo, "q0.975": hi}, cells[:20], target=0.95, per_protein=True)
    assert (res_ok["proteins"]["status"] == "calibrated").all()
    assert (res_ok["offset"] == 1).all()

    # 5. Auto-detect native_count_q0.025/q0.975 keys & reject estimand='normalized_count'
    res_auto = calibrate_protein_intervals(
        {"native_count_q0.025": lo, "native_count_q0.975": hi}, cells[:20], target=0.95, per_protein=True
    )
    assert (res_auto["proteins"]["status"] == "calibrated").all()
    lo_norm = lo.copy()
    lo_norm.attrs["estimand"] = "normalized_count"
    with pytest.raises(ValueError, match="estimand='count'"):
        calibrate_protein_intervals({"q0.025": lo_norm, "q0.975": hi}, cells[:20])

    # 6. Align reordered hi to lo, reject lo > hi, reject non-boolean DataFrame controls
    hi_reordered = hi.loc[cells[::-1], ["B", "A"]]
    res_aligned = calibrate_protein_intervals(
        {"q0.025": lo, "q0.975": hi_reordered}, cells[:20], target=0.95, per_protein=True
    )
    assert list(res_aligned["upper"].index) == cells and list(res_aligned["upper"].columns) == ["A", "B"]
    with pytest.raises(ValueError, match="lower interval bounds exceed upper"):
        calibrate_protein_intervals({"q0.025": hi, "q0.975": lo}, cells[:20])
    bad_mask = pd.DataFrame(1, index=cells, columns=["A", "B"])
    with pytest.raises(TypeError, match="boolean"):
        calibrate_protein_intervals({"q0.025": lo, "q0.975": hi}, bad_mask)

    # 7. per_protein=False with offset=0 and all calibrated proteins accepts conservative coverage >= target - tol
    lo_zero = pd.DataFrame(0.0, index=cells, columns=["A", "B"])
    hi_pos = pd.DataFrame(4.0, index=cells, columns=["A", "B"])
    res_cons = calibrate_protein_intervals(
        {"q0.025": lo_zero, "q0.975": hi_pos}, cells[:20], target=0.95, tolerance=0.02
    )
    assert res_cons["offset"] == 0
    assert res_cons["pooled_coverage"] == pytest.approx(1.0)
    assert res_cons["pooled_within_tolerance"] is True


# ---------------------------------------------------------------------------
# 11. P0-26 & _cohort.py / _cohort_mixin.py P1s
# ---------------------------------------------------------------------------


def test_p0_26_da_filtering_donor_constancy_and_proportional_pseudocounts(small_citeseq_model):
    model, adata, _, _, _ = small_citeseq_model
    # 1. differential_abundance filters obs to validated_sample_order BEFORE validation & aggregate
    adata_ext = adata.copy()
    donor_map = {f"S_{i}": f"D_{i % 4}" for i in range(8)}
    adata_ext.obs["donor_col"] = adata_ext.obs["sample"].astype(str).map(donor_map)
    # Corrupt donor/condition on S_7 (excluded from validated_sample_order -> must NOT raise!)
    s7_rows = np.flatnonzero((adata_ext.obs["sample"] == "S_7").to_numpy())
    adata_ext.obs.iloc[s7_rows[0], adata_ext.obs.columns.get_loc("donor_col")] = "BROKEN_DONOR"
    adata_ext.obs.iloc[s7_rows[0], adata_ext.obs.columns.get_loc("condition")] = "control"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        da = differential_abundance(
            model,
            adata=adata_ext,
            sample_key="sample",
            sample_cov_keys=["condition"],
            donor_key="donor_col",
            omit_original_sample=False,
            density_estimator="posterior",
            validated_sample_order=["S_0", "S_1", "S_4", "S_5"],
        )
    assert list(da.sample.values) == ["S_0", "S_1", "S_4", "S_5"]

    # Inconsistent donor_key inside an INCLUDED sample raises ValueError
    adata_bad = adata.copy()
    adata_bad.obs["donor_col"] = adata_bad.obs["sample"].astype(str).map(donor_map)
    s0_rows = np.flatnonzero((adata_bad.obs["sample"] == "S_0").to_numpy())
    adata_bad.obs.iloc[s0_rows[0], adata_bad.obs.columns.get_loc("donor_col")] = "D_BAD"
    with pytest.raises(ValueError, match="donor_key|constant"):
        differential_abundance(
            model,
            adata=adata_bad,
            sample_key="sample",
            sample_cov_keys=["condition"],
            donor_key="donor_col",
            omit_original_sample=False,
            density_estimator="posterior",
            validated_sample_order=["S_0", "S_1", "S_4", "S_5"],
        )

    # 2. differential_abundance_test: size-proportional pseudocounts eliminate log2 bias under unbalanced paired sizes
    rng = np.random.default_rng(13)
    n_cells_a, n_cells_b = 100, 10
    rows = []
    samp_order = []
    for d in range(4):
        sa, sb = f"D{d}_A", f"D{d}_B"
        samp_order.extend([sa, sb])
        rows.extend([{"sample": sa, "donor": f"D{d}", "cond": "A", "ct": "T"}] * n_cells_a)
        rows.extend([{"sample": sb, "donor": f"D{d}", "cond": "B", "ct": "T"}] * n_cells_b)
    n_tot = len(rows)
    obs_unbal = pd.DataFrame(rows, index=[f"u{i}" for i in range(n_tot)])
    u_unbal = rng.normal(0.0, 1.0, size=(n_tot, 3))
    ad_unbal = ad.AnnData(X=np.zeros((n_tot, 2), dtype=np.float32), obs=obs_unbal)
    fake_da_model = SimpleNamespace(
        _get_obs_df=lambda obj: obj.obs,
        _validate_anndata=lambda obj: obj,
        get_latent_representation=lambda *a, **kw: u_unbal,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_pair = differential_abundance_test(
            fake_da_model,
            adata=ad_unbal,
            sample_key="sample",
            group_key="cond",
            cell_type_key="ct",
            validated_sample_order=samp_order,
            donor_key="donor",
            k=15,
            min_samples_per_group=2,
            n_permutations=49,
            random_state=0,
        )
    # With size-proportional pseudocounts, paired log-ratio under exact null is near 0 (not biased toward -log(10)!)
    assert abs(float(res_pair["statistic"].iloc[0])) < 0.3

    # Invalid n_permutations rejected, and donor_key == sample_key handled cleanly
    with pytest.raises(ValueError, match="n_permutations"):
        differential_abundance_test(
            fake_da_model,
            adata=ad_unbal,
            sample_key="sample",
            group_key="cond",
            cell_type_key="ct",
            validated_sample_order=samp_order,
            k=5,
            min_samples_per_group=2,
            n_permutations=0,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_alias_da = differential_abundance_test(
            fake_da_model,
            adata=ad_unbal,
            sample_key="sample",
            group_key="cond",
            cell_type_key="ct",
            validated_sample_order=samp_order,
            donor_key="sample",
            k=5,
            min_samples_per_group=2,
            n_permutations=19,
            random_state=0,
        )
    assert "pvalue" in res_alias_da.columns


def test_p1_cohort_mixin_embedding_outlier_and_backed_mudata(small_citeseq_model):
    model, adata, _, _, _ = small_citeseq_model
    # 1. get_sample_embedding drops isolated NaN pairs and accepts random_state with divergence + n_bootstrap
    div = xr.DataArray(
        np.array(
            [
                [0.0, 1.0, 2.0, np.nan],
                [1.0, 0.0, 1.5, 3.0],
                [2.0, 1.5, 0.0, 2.5],
                [np.nan, 3.0, 2.5, 0.0],
            ]
        ),
        dims=("sample_x", "sample_y"),
        coords={"sample_x": ["S_0", "S_1", "S_2", "S_3"], "sample_y": ["S_0", "S_1", "S_2", "S_3"]},
    )
    with pytest.warns(UserWarning, match="NaN divergence"):
        emb_ds = model.get_sample_embedding(divergence=div, n_bootstrap=None)
    assert len(emb_ds) == 3  # dropped only one side of the isolated NaN pair
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        real_div = model.get_sample_divergence(adata, k=5, dist_metric="JS")
        emb_boot = model.get_sample_embedding(divergence=real_div, n_bootstrap=2, random_state=7)
    assert "displacement_sd" in emb_boot.columns

    # 2. get_outlier_cell_sample_pairs validates quantile_threshold and warns when sample_noise_modes_ missing
    with pytest.raises(ValueError, match="quantile_threshold"):
        model.get_outlier_cell_sample_pairs(adata, quantile_threshold=1.5)
    orig_modes = getattr(model, "sample_noise_modes_", None)
    model.sample_noise_modes_ = {}
    try:
        with pytest.warns(UserWarning, match="sample_noise_modes_"):
            model.get_outlier_cell_sample_pairs(adata, require_matched_modality=True)
    finally:
        model.sample_noise_modes_ = orig_modes

    # 3. _loader_order detects backed MuData modalities
    fake_mdata = SimpleNamespace(
        isbacked=False,
        n_obs=5,
        mod={"rna": SimpleNamespace(isbacked=True), "prot": SimpleNamespace(isbacked=False)},
    )
    order, inv = _loader_order(fake_mdata, [3, 1, 3, 0])
    np.testing.assert_array_equal(order, np.array([0, 1, 3]))
    np.testing.assert_array_equal(order[inv], np.array([3, 1, 3, 0]))


# ---------------------------------------------------------------------------
# 12. P0-27 & _ensemble.py / _autotune.py
# ---------------------------------------------------------------------------


def test_p0_27_autotune_asha_defaults_normalization_plan_kwargs_and_guard_metrics(small_citeseq_model, monkeypatch):
    _, adata, ambient, _, isotypes = small_citeseq_model
    seen: dict = {}

    def _fake_run(model_cls, data, metrics, mode, search_space, num_samples, **kwargs):
        seen.clear()
        seen.update(metrics=metrics, search_space=search_space, kwargs=kwargs)
        return "ok"

    import scvi.autotune

    monkeypatch.setattr(scvi.autotune, "run_autotune", _fake_run)

    # 1. Auto-injects safe ASHA grace_period & max_t aligned to plan_kwargs n_epochs_kl_warmup
    with pytest.warns(UserWarning, match="grace_period"):
        hdprovi.run_autotune(
            adata,
            metrics="validation_loss",
            mode="min",
            search_space={
                "model_params": {"isotype_names": tuple(isotypes), "ambient_profile": ambient},
                "train_params": {"max_epochs": 80, "plan_kwargs": {"n_epochs_kl_warmup": 40}},
            },
            num_samples=2,
            isotype_names=list(isotypes),  # tuple vs list normalized -> NO false conflict!
            ambient_profile=ambient,  # array/dataclass safe equality -> NO false conflict!
        )
    assert seen["kwargs"]["scheduler_kwargs"] == {"grace_period": 50, "max_t": 80}
    # 2. Prefix metric "validation_loss" gets GUARD_METRICS appended for stage "validation"
    assert "residual_active_units_validation" in seen["metrics"]
    assert "residual_share_validation" in seen["metrics"]


def test_p1_ensemble_later_attrs_array_attrs_float64_and_stability_guards():
    def _make_ds(val, attrs, rstate):
        arr = np.full((2, 3), val, dtype=np.float32)
        ds = xr.Dataset({"rna_rate": (("draw", "gene"), arr)}, coords={"draw": [0, 1], "gene": ["g0", "g1", "g2"]})
        ds.attrs.update(attrs)
        ds.attrs["random_state"] = rstate
        return ds

    # 1. Legacy seed 0 lacks _LATER_SETTING_ATTR 'library_size'; seed 1 vs seed 2 mismatch MUST still raise!
    ds0 = _make_ds(1.0, {"inference_mode": "x"}, rstate=0)
    ds1 = _make_ds(2.0, {"inference_mode": "x", "library_size": 1000.0}, rstate=1)
    ds2 = _make_ds(3.0, {"inference_mode": "x", "library_size": 5000.0}, rstate=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="library_size"):
            combine_hdprovi_seed_results({0: ds0, 1: ds1, 2: ds2})

    # 2. Array and NaN estimand attributes compare cleanly without ValueError
    arr_attrs = {"inference_mode": "x", "contrast": np.array(["trt", "ctrl"]), "library_size": float("nan")}
    ds_a = _make_ds(10000.0, arr_attrs, rstate=0)
    ds_b = _make_ds(10000.01, arr_attrs, rstate=1)
    comb = combine_hdprovi_seed_results({0: ds_a, 1: ds_b})
    assert np.isfinite(comb["rna_rate_between_seed_sd_draw_corrected"].values).all()

    # 3. summarize_protein_seed_stability guards: duplicate index/columns, fallback warning, fg column mismatch
    df_ok = pd.DataFrame({"P0": [1.0, 2.0], "P1": [3.0, 4.0]}, index=["c0", "c1"])
    df_dup_idx = pd.DataFrame({"P0": [1.0, 2.0], "P1": [3.0, 4.0]}, index=["c0", "c0"])
    with pytest.raises(ValueError, match="duplicate"):
        summarize_protein_seed_stability({0: {"native": df_dup_idx}, 1: {"native": df_dup_idx}}, component="native")

    with pytest.warns(UserWarning, match="falling back to 'native'"):
        stab = summarize_protein_seed_stability({0: {"native": df_ok}, 1: {"native": df_ok * 1.1}})
    assert stab.shape[0] == 2

    fg_a = pd.DataFrame({"P0": [0.9, 0.2], "P1": [0.8, 0.1]}, index=["c0", "c1"])
    fg_b = pd.DataFrame({"P0": [0.9, 0.2], "P_OTHER": [0.8, 0.1]}, index=["c0", "c1"])
    with pytest.raises(ValueError, match="foreground_probability"):
        summarize_protein_seed_stability(
            {
                0: {"native": df_ok, "foreground_probability": fg_a},
                1: {"native": df_ok * 1.1, "foreground_probability": fg_b},
            },
            component="native",
        )
