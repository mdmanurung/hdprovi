"""Comprehensive tests for hardened counterfactual machinery, EB-t DE, covariate transfer, OT pairing, and seed combiner."""

from __future__ import annotations

import time
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
import xarray as xr

from hdprovi import HDProVI, combine_hdprovi_seed_results, estimate_adt_ambient_per_sample
from hdprovi.model._v2_counterfactual import _compute_eb_moderated_t_arrays, _dirichlet_bootstrap_de_table
from tests.conftest import _build_multidonor_citeseq


@pytest.fixture(scope="module")
def cf_fixture():
    """Trained 8-donor multi-batch ambient_isotype model + WholeTranscriptomeDecoder."""
    import scvi

    scvi.settings.seed = 0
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
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.train(max_epochs=80, accelerator="cpu", batch_size=64, n_epochs_kl_warmup=20, enable_progress_bar=False)
    finally:
        torch.set_num_threads(n_threads)

    # Build a 60-gene full-transcriptome AnnData sharing the same cells for WT counterfactual tests.
    rng = np.random.default_rng(123)
    x_hvg = np.asarray(adata.layers["counts"], dtype=np.float32)
    x_extra = rng.poisson(2.0, size=(adata.n_obs, 20)).astype(np.float32)
    x_full = sp.csr_matrix(np.hstack([x_hvg, x_extra]))
    full_genes = list(adata.var_names) + [f"WT_EXTRA_{i}" for i in range(20)]
    adata_full = ad.AnnData(
        X=x_full,
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=pd.Index(full_genes, name="gene")),
    )
    wt = model.fit_whole_transcriptome_decoder(
        adata_full,
        min_cells=1,
        epochs=15,
        batch_size=128,
        accelerator="cpu",
        seed=0,
    )
    return {
        "model": model,
        "adata": adata,
        "wt": wt,
        "full_genes": full_genes,
        "truth": fx["truth"],
        "isotypes": fx["isotype_names"],
        "lanes": lanes,
        "adt_features": fx["adt_features"],
    }


def test_batch_averaged_geometric_mean_reference(cf_fixture):
    """Default transform_batch=None returns simplex-renormalized geometric mean across batches and keeps isotypes NaN."""
    model, adata, wt = cf_fixture["model"], cf_fixture["adata"], cf_fixture["wt"]
    kw = {"indices": np.arange(8), "target_samples": ["S_0", "S_4"], "n_draws": 2, "random_state": 5}
    ds_all = model.sample_counterfactual_expression(adata, transform_batch=None, **kw)
    ds_b0 = model.sample_counterfactual_expression(adata, transform_batch=0, **kw)
    ds_b1 = model.sample_counterfactual_expression(adata, transform_batch=1, **kw)

    assert ds_all.attrs["transform_batch"] == "all"
    assert ds_b0.attrs["transform_batch"] == 0
    assert ds_b1.attrs["transform_batch"] == 1
    assert not hasattr(HDProVI, "score_perturbation_response")

    # AM-GM simplex renormalization conserves library_size across multi-batch geometric mean
    lib_size = float(ds_all.attrs["library_size"])
    np.testing.assert_allclose(ds_all["rna_rate"].values.sum(axis=-1), lib_size, rtol=1e-5, atol=1e-3)
    s0 = np.maximum(ds_b0["rna_rate"].values / lib_size, 1e-12)
    s1 = np.maximum(ds_b1["rna_rate"].values / lib_size, 1e-12)
    geom_s = np.sqrt(s0 * s1)
    geom_rna = lib_size * (geom_s / np.maximum(geom_s.sum(axis=-1, keepdims=True), 1e-12))
    np.testing.assert_allclose(ds_all["rna_rate"].values, geom_rna, rtol=1e-4, atol=1e-5)

    # WholeTranscriptomeDecoder multi-batch geometric mean also conserves library_size
    ds_wt_all = model.sample_counterfactual_expression(adata, transform_batch=None, wt_decoder=wt, **kw)
    np.testing.assert_allclose(ds_wt_all["rna_rate"].values.sum(axis=-1), lib_size, rtol=1e-5, atol=1e-3)

    bio_prots = [p for p in ds_all.protein.values if p not in set(cf_fixture["isotypes"])]
    p0 = ds_b0["protein_native"].sel(protein=bio_prots).values
    p1 = ds_b1["protein_native"].sel(protein=bio_prots).values
    geom_p = np.sqrt(np.maximum(p0, 1e-12) * np.maximum(p1, 1e-12))
    np.testing.assert_allclose(ds_all["protein_native"].sel(protein=bio_prots).values, geom_p, rtol=1e-4, atol=1e-5)
    assert np.isnan(ds_all["protein_native"].sel(protein=cf_fixture["isotypes"]).values).all()


def test_admissibility_support_masking_across_counterfactual_methods(cf_fixture):
    """admissibility masks unsupported cell-target pairs in sampling, shifts, covariates, and DE."""
    model, adata = cf_fixture["model"], cf_fixture["adata"]
    n_cells = adata.n_obs
    n_samples = len(model.sample_order)
    mask = np.ones((n_cells, n_samples), dtype=bool)
    # Mark first 5 cells unsupported for S_4, and mark ALL cells unsupported for S_7
    s4_pos = list(model.sample_order).index("S_4")
    s7_pos = list(model.sample_order).index("S_7")
    mask[:5, s4_pos] = False
    mask[:, s7_pos] = False
    adm = xr.DataArray(
        mask,
        dims=("cell_name", "sample"),
        coords={"cell_name": list(adata.obs_names), "sample": list(model.sample_order)},
    )

    cf = model.sample_counterfactual_expression(
        adata, indices=np.arange(10), target_samples=["S_0", "S_4"], n_draws=2, admissibility=adm
    )
    assert "in_support" in cf.data_vars
    assert cf.attrs["support_fraction"] == pytest.approx(0.75)
    assert np.isnan(cf["rna_rate"].sel(target_sample="S_4").values[:, :5, :]).all()
    assert np.isfinite(cf["rna_rate"].sel(target_sample="S_4").values[:, 5:, :]).all()
    assert np.isfinite(cf["rna_rate"].sel(target_sample="S_0").values).all()

    # S_7 has 0 admissible cells -> warning + NaN handled gracefully in shifts & DE
    with pytest.warns(UserWarning, match="0 admissible cells"):
        shifts = model.attribute_sample_shifts(
            adata,
            group1="treated",
            group2="control",
            group_key="condition",
            admissibility=adm,
        )
    assert shifts["summary"].loc["__all__", "support_fraction"] < 1.0
    assert np.isfinite(shifts["rna"].to_numpy()).all()

    with pytest.warns(UserWarning, match="0 admissible cells"):
        de = model.differential_expression(
            adata,
            group1="treated",
            group2="control",
            group_key="condition",
            admissibility=adm,
            n_bootstrap=30,
            switched_off_proteins=[],
        )
    assert de["rna"].attrs["support_fraction"] < 1.0
    assert np.isfinite(de["rna"]["eb_t_stat"].to_numpy()).all()

    # Covariate effects with admissibility mask
    eff = model.get_sample_covariate_effects(
        adata,
        sample_cov_keys=["condition"],
        indices=np.arange(15),
        admissibility=adm,
        include_features=True,
    )
    assert np.isfinite(eff["beta"].values).all()


def test_whole_transcriptome_counterfactuals_and_target_subset(cf_fixture):
    """wt_decoder works across sampling, shifts, covariates, DE, distances, and covariate prediction."""
    model, adata, wt = cf_fixture["model"], cf_fixture["adata"], cf_fixture["wt"]
    n_full = len(cf_fixture["full_genes"])

    cf = model.sample_counterfactual_expression(
        adata, indices=np.arange(6), target_samples=["S_0", "S_4"], n_draws=2, wt_decoder=wt
    )
    assert cf["rna_rate"].shape == (2, 6, 2, n_full)
    assert cf.attrs["whole_transcriptome"] is True
    assert list(cf.gene.values) == cf_fixture["full_genes"]
    assert np.isfinite(cf["rna_rate"].values).all()

    shifts = model.attribute_sample_shifts(
        adata, group1="treated", group2="control", group_key="condition", wt_decoder=wt
    )
    assert shifts["rna"].shape[1] == n_full

    cov = model.get_sample_covariate_effects(
        adata, sample_cov_keys="condition", indices=np.arange(12), include_features=True, wt_decoder=wt
    )
    assert cov["rna_log2_beta"].shape[-1] == n_full
    assert cov.attrs["whole_transcriptome"] is True

    de = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        n_bootstrap=30,
        switched_off_proteins=[],
        wt_decoder=wt,
    )
    assert len(de["rna"]) == n_full
    assert de["rna"].attrs["whole_transcriptome"] is True

    # target_samples subset on get_local_sample_representation & get_local_sample_distances
    full_rep = model.get_local_sample_representation(adata, indices=np.arange(10))
    sub_rep = model.get_local_sample_representation(adata, indices=np.arange(10), target_samples=["S_0", "S_4"])
    np.testing.assert_allclose(sub_rep.values, full_rep.sel(sample=["S_0", "S_4"]).values, rtol=1e-5, atol=1e-6)

    full_dist = model.get_local_sample_distances(adata, indices=np.arange(10), space="latent")
    sub_dist = model.get_local_sample_distances(
        adata, indices=np.arange(10), target_samples=["S_0", "S_4"], space="latent"
    )
    np.testing.assert_allclose(
        sub_dist["cell"].values,
        full_dist["cell"].sel(sample_x=["S_0", "S_4"], sample_y=["S_0", "S_4"]).values,
        rtol=1e-5,
        atol=1e-6,
    )
    wt_dist = model.get_local_sample_distances(
        adata, indices=np.arange(10), target_samples=["S_0", "S_4"], space="rna", wt_decoder=wt
    )
    assert wt_dist["cell"].shape == (10, 2, 2)
    assert np.isfinite(wt_dist["cell"].values).all()


def test_donor_key_multi_capture_collapse_and_paired_longitudinal(cf_fixture):
    """donor_key collapses replicate captures per biological donor and auto-detects paired longitudinal donors."""
    model, adata = cf_fixture["model"], cf_fixture["adata"]

    # Case 1: Between-donor replicate captures (S_0 & S_1 -> D0, S_2 & S_3 -> D1, S_4 & S_5 -> D2, S_6 & S_7 -> D3)
    ad_rep = adata.copy()
    rep_map = {
        "S_0": "D0",
        "S_1": "D0",
        "S_2": "D1",
        "S_3": "D1",
        "S_4": "D2",
        "S_5": "D2",
        "S_6": "D3",
        "S_7": "D3",
    }
    ad_rep.obs["bio_donor"] = ad_rep.obs["sample"].astype(str).map(rep_map)

    shifts = model.attribute_sample_shifts(
        ad_rep, group1="treated", group2="control", group_key="condition", donor_key="bio_donor"
    )
    assert int(shifts["summary"].loc["__all__", "n_group1_samples"]) == 2
    assert int(shifts["summary"].loc["__all__", "n_group2_samples"]) == 2

    cov = model.get_sample_covariate_effects(ad_rep, sample_cov_keys="condition", donor_key="bio_donor")
    assert cov.attrs["n_samples"] == 8
    assert cov.attrs["n_units"] == 4

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        de = model.differential_expression(
            ad_rep,
            group1="treated",
            group2="control",
            group_key="condition",
            donor_key="bio_donor",
            n_bootstrap=30,
            switched_off_proteins=[],
        )
    assert de["rna"].attrs["group1_samples"] == ["D2", "D3"]
    assert de["rna"].attrs["group2_samples"] == ["D0", "D1"]
    assert de["rna"].attrs["paired_donors"] is False

    # Case 2: Paired longitudinal donors (S_0 & S_4 -> P0, S_1 & S_5 -> P1, S_2 & S_6 -> P2, S_3 & S_7 -> P3)
    ad_pair = adata.copy()
    pair_map = {
        "S_0": "P0",
        "S_4": "P0",
        "S_1": "P1",
        "S_5": "P1",
        "S_2": "P2",
        "S_6": "P2",
        "S_3": "P3",
        "S_7": "P3",
    }
    ad_pair.obs["paired_donor"] = ad_pair.obs["sample"].astype(str).map(pair_map)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        de_paired = model.differential_expression(
            ad_pair,
            group1="treated",
            group2="control",
            group_key="condition",
            donor_key="paired_donor",
            n_bootstrap=30,
            n_permutations=50,
            switched_off_proteins=[],
        )
    assert de_paired["rna"].attrs["paired_donors"] is True
    assert de_paired["rna"].attrs["permutation_scheme"] == "every distinct donor sign-flip"
    assert de_paired["rna"].attrs["n_permutations"] == 8  # 2^(4-1) = 8 exact sign-flips
    assert np.isfinite(de_paired["rna"]["eb_t_stat"].to_numpy()).all()
    # Longitudinal covariate design keeps all 8 (donor, condition) visits distinct
    cov_long = model.get_sample_covariate_effects(ad_pair, sample_cov_keys="condition", donor_key="paired_donor")
    assert cov_long.attrs["n_units"] == 8

    # Case 3: Mixed partially-paired design (some shared donors + unpaired donors) is refused with ValueError
    ad_mixed = adata.copy()
    mixed_map = {
        "S_0": "M0",
        "S_4": "M0",
        "S_1": "M1",
        "S_5": "M1",
        "S_2": "M2",
        "S_3": "M3",
        "S_6": "M4",
        "S_7": "M5",
    }
    ad_mixed.obs["mixed_donor"] = ad_mixed.obs["sample"].astype(str).map(mixed_map)
    with pytest.raises(ValueError, match="Mixed partially-paired"):
        model.differential_expression(
            ad_mixed,
            group1="treated",
            group2="control",
            group_key="condition",
            donor_key="mixed_donor",
            n_bootstrap=20,
            switched_off_proteins=[],
        )
    with pytest.raises(ValueError, match="Mixed partially-paired"):
        model.attribute_sample_shifts(
            ad_mixed,
            group1="treated",
            group2="control",
            group_key="condition",
            donor_key="mixed_donor",
        )

    # Case 4: Shared donor column in obs emits a warning when donor_key is omitted
    with pytest.warns(UserWarning, match="Pass donor_key='bio_donor'"):
        model.differential_expression(
            ad_rep,
            group1="treated",
            group2="control",
            group_key="condition",
            n_bootstrap=20,
            switched_off_proteins=[],
        )


def test_numeric_covariate_standardization_scale_invariance(cf_fixture):
    """Standardized ridge OLS is invariant to numeric covariate unit scaling in both effects and prediction."""
    model, adata = cf_fixture["model"], cf_fixture["adata"]
    idx = np.arange(16)

    eff_orig = model.get_sample_covariate_effects(
        adata, sample_cov_keys=["condition", "age"], indices=idx, include_features=True, cell_type_key="cell_type"
    )
    age_mid = float(adata.obs["age"].median())
    age_hi = float(adata.obs["age"].max()) + 100.0
    t_orig = pd.DataFrame(
        {"condition": ["control", "treated", "treated"], "age": [age_mid, age_mid, age_hi]},
        index=["c_mid", "t_mid", "t_ood"],
    )
    with pytest.warns(UserWarning, match="t_ood"):
        pred_orig = model.predict_covariate_counterfactual(
            adata,
            sample_cov_keys=["condition", "age"],
            target_covariates=t_orig,
            reference_mode="basal",
            indices=idx,
        )

    for scale in (1e-3, 1e3):
        ad_scaled = adata.copy()
        ad_scaled.obs["age"] = ad_scaled.obs["age"].astype(np.float64) * scale
        eff_s = model.get_sample_covariate_effects(
            ad_scaled,
            sample_cov_keys=["condition", "age"],
            indices=idx,
            include_features=True,
            cell_type_key="cell_type",
        )
        # Categorical slopes stay identical; numeric slope rescales by 1 / scale
        np.testing.assert_allclose(
            eff_s["beta"].sel(covariate="condition[treated]").values,
            eff_orig["beta"].sel(covariate="condition[treated]").values,
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            eff_s["beta"].sel(covariate="age").values * scale,
            eff_orig["beta"].sel(covariate="age").values,
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            eff_s["rna_log2_beta"].sel(covariate="age").values * scale,
            eff_orig["rna_log2_beta"].sel(covariate="age").values,
            rtol=1e-5,
            atol=1e-6,
        )
        # predict_covariate_counterfactual fits design from adata.obs and stays invariant to scale
        t_scaled = t_orig.copy()
        t_scaled["age"] = t_scaled["age"] * scale
        with pytest.warns(UserWarning, match="t_ood"):
            pred_s = model.predict_covariate_counterfactual(
                ad_scaled,
                sample_cov_keys=["condition", "age"],
                target_covariates=t_scaled,
                reference_mode="basal",
                indices=idx,
            )
        np.testing.assert_allclose(pred_s["z_cf"].values, pred_orig["z_cf"].values, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(pred_s["leverage"].values, pred_orig["leverage"].values, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(pred_s["is_extrapolation"].values, pred_orig["is_extrapolation"].values)

    # Direct float64 ridge scale invariance check to 1e-12
    from hdprovi.model._v2_counterfactual import (
        _build_covariate_design_matrix,
        _covariate_term_scales,
        _ridge_projection,
    )

    rng = np.random.default_rng(12)
    y = rng.normal(size=(8, 6))
    info_a = pd.DataFrame({"cond": ["A"] * 4 + ["B"] * 4, "dose": np.linspace(1e-3, 1e-2, 8)})
    info_b = info_a.copy()
    info_b["dose"] = info_b["dose"] * 1e6
    xa, _, spec_a = _build_covariate_design_matrix(info_a, ["cond", "dose"])
    xb, _, spec_b = _build_covariate_design_matrix(info_b, ["cond", "dose"])
    ba = (_ridge_projection(xa, 1e-2)[1:] / _covariate_term_scales(["cond", "dose"], spec_a)[:, None]) @ y
    bb = (_ridge_projection(xb, 1e-2)[1:] / _covariate_term_scales(["cond", "dose"], spec_b)[:, None]) @ y
    np.testing.assert_allclose(ba[0], bb[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ba[1], bb[1] * 1e6, rtol=1e-12, atol=1e-12)


def test_predict_covariate_counterfactual_synthesis_transfer_and_extrapolation_guard(cf_fixture):
    """predict_covariate_counterfactual handles basal synthesis, observed transfer, leverage guard, and query donors."""
    model, adata, wt = cf_fixture["model"], cf_fixture["adata"], cf_fixture["wt"]
    ctrl_age_mid = float(adata.obs.loc[adata.obs["condition"] == "control", "age"].median())
    trt_age_mid = float(adata.obs.loc[adata.obs["condition"] == "treated", "age"].median())
    age_ood = float(adata.obs["age"].max()) + 150.0

    targets = pd.DataFrame(
        {
            "condition": ["control", "treated", "treated"],
            "age": [ctrl_age_mid, trt_age_mid, age_ood],
        },
        index=["ctrl_mid", "trt_mid", "trt_ood"],
    )
    t_idx = np.flatnonzero((adata.obs["cell_type"] == "T_cell").to_numpy())[:12]
    with pytest.warns(UserWarning, match="trt_ood"):
        pred = model.predict_covariate_counterfactual(
            adata,
            sample_cov_keys=["condition", "age"],
            target_covariates=targets,
            reference_mode="basal",
            indices=t_idx,
            wt_decoder=wt,
        )
    assert pred["rna_rate"].shape == (12, 3, len(cf_fixture["full_genes"]))
    assert bool(pred["is_extrapolation"].sel(target_profile="ctrl_mid")) is False
    assert bool(pred["is_extrapolation"].sel(target_profile="trt_mid")) is False
    assert bool(pred["is_extrapolation"].sel(target_profile="trt_ood")) is True
    assert float(pred["leverage"].sel(target_profile="trt_ood")) > float(pred["leverage"].sel(target_profile="trt_mid"))
    # Treated synthesis increases planted T_cell markers P_0 and P_7 relative to control synthesis
    p0_ctrl = float(pred["protein_native"].sel(target_profile="ctrl_mid", protein="P_0").mean())
    p0_trt = float(pred["protein_native"].sel(target_profile="trt_mid", protein="P_0").mean())
    assert p0_trt > p0_ctrl * 1.3

    # reference_mode="observed": identity transfer to cell's own covariates reproduces z_obs exactly
    ctrl_t_idx = np.flatnonzero((adata.obs["cell_type"] == "T_cell") & (adata.obs["sample"] == "S_0"))[:6]
    s0_age = float(adata.obs.iloc[ctrl_t_idx[0]]["age"])
    pred_obs = model.predict_covariate_counterfactual(
        adata,
        sample_cov_keys=["condition", "age"],
        target_covariates=[
            {"condition": "control", "age": s0_age},
            {"condition": "treated", "age": s0_age},
        ],
        reference_mode="observed",
        indices=ctrl_t_idx,
    )
    z_obs = model.get_latent_representation(adata, indices=ctrl_t_idx, give_mean=True, give_z=True)
    np.testing.assert_allclose(pred_obs["z_cf"].isel(target_profile=0).values, z_obs, rtol=1e-4, atol=1e-4)
    p7_same = float(pred_obs["protein_native"].isel(target_profile=0).sel(protein="P_7").mean())
    p7_shift = float(pred_obs["protein_native"].isel(target_profile=1).sel(protein="P_7").mean())
    assert p7_shift > p7_same * 1.3

    # Unknown categorical level raises ValueError
    with pytest.raises(ValueError, match="unknown level"):
        model.predict_covariate_counterfactual(
            adata,
            sample_cov_keys=["condition"],
            target_covariates={"condition": "unseen_drug"},
            indices=ctrl_t_idx,
        )


def test_ot_counterfactual_pairing_unbalanced_and_balanced(cf_fixture, monkeypatch):
    """ot_counterfactual_pairing matches cell types, masks low-support unmatched cells, and warns on non-convergence."""
    model, adata = cf_fixture["model"], cf_fixture["adata"]

    # Create strong differential abundance skew: remove all Monocytes from control group
    keep = ~((adata.obs["condition"] == "control") & (adata.obs["cell_type"] == "Monocyte"))
    keep_idx = np.flatnonzero(keep.to_numpy())

    # Default reg_m=0.2 masks unmatched Monocytes via low_support while keeping matched T/B cells
    ot_unbal = model.ot_counterfactual_pairing(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        indices=keep_idx,
        reg=0.05,
        random_state=0,
    )
    assert ot_unbal["summary"]["reg_m"] == pytest.approx(0.2)
    assert ot_unbal["summary"]["converged"] is True
    g1_df = ot_unbal["group1_cells"]
    assert "low_support" in g1_df.columns
    g1_ct = adata.obs.loc[g1_df.index, "cell_type"].astype(str)
    matched_ct = adata.obs.loc[g1_df["matched_control_cell"], "cell_type"].astype(str).to_numpy()

    # T_cell and B_cell have matching controls -> high cell-type match accuracy & kept in support
    in_both = g1_ct.isin(["T_cell", "B_cell"]).to_numpy()
    assert float((g1_ct.to_numpy()[in_both] == matched_ct[in_both]).mean()) > 0.85
    mono_mask = (g1_ct == "Monocyte").to_numpy()
    mono_mass = float(g1_df.loc[mono_mask, "marginal_mass_ratio"].median())
    matched_mass = float(g1_df.loc[in_both, "marginal_mass_ratio"].median())
    assert mono_mass < matched_mass
    assert bool(g1_df.loc[mono_mask, "low_support"].mean() >= 0.8)
    assert bool((~g1_df.loc[in_both, "low_support"]).mean() >= 0.9)

    # Low-support cells are masked to NaN in ite_rna and ite_protein_native
    low_cells = g1_df.index[g1_df["low_support"]]
    assert low_cells.size > 0
    assert ot_unbal["ite_rna"].loc[low_cells].isna().all().all()
    assert ot_unbal["ite_protein_native"].loc[low_cells].isna().all().all()

    # Model-free paired ITEs on T cells recover positive native protein shift on P_0, P_7 and resist ambient P_2
    t_cells_g1 = g1_df.index[(g1_ct == "T_cell") & (~g1_df["low_support"])]
    ite_p = ot_unbal["ite_protein_native"].loc[t_cells_g1]
    assert float(ite_p["P_0"].mean()) > 0.4
    assert float(ite_p["P_7"].mean()) > 0.4
    assert abs(float(ite_p["P_2"].mean())) < float(ite_p["P_0"].mean())

    # Balanced Sinkhorn (reg_m=inf) preserves uniform marginals and keeps all cells in support
    ot_bal = model.ot_counterfactual_pairing(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        max_cells_per_group=80,
        reg=0.1,
        reg_m=float("inf"),
        random_state=0,
    )
    P = ot_bal["coupling"]
    np.testing.assert_allclose(P.sum(axis=1), np.full(P.shape[0], 1.0 / P.shape[0]), atol=1e-3)
    np.testing.assert_allclose(P.sum(axis=0), np.full(P.shape[1], 1.0 / P.shape[1]), atol=1e-3)
    assert not bool(ot_bal["group1_cells"]["low_support"].any())

    # Non-convergence emits a UserWarning
    import hdprovi.model._perturb_counterfactual as pc_mod

    orig_sinkhorn = pc_mod._unbalanced_sinkhorn_log
    monkeypatch.setattr(
        pc_mod,
        "_unbalanced_sinkhorn_log",
        lambda cost, *, reg, reg_m, **kw: orig_sinkhorn(cost, reg=reg, reg_m=reg_m, max_iter=1, tol=1e-30),
    )
    with pytest.warns(UserWarning, match="did not converge"):
        ot_nc = model.ot_counterfactual_pairing(
            adata,
            group1="treated",
            group2="control",
            group_key="condition",
            max_cells_per_group=40,
            reg=0.05,
            random_state=0,
        )
    assert ot_nc["summary"]["converged"] is False


def test_eb_moderated_t_calibration_delta_parity_and_fast_permutations():
    """Smyth EB moderated t-test exposes eb_lfc, enforces |eb_lfc|>=delta on permutations, and runs fast."""
    rng = np.random.default_rng(7)
    # 1. Null calibration at n=4 vs 4 across 500 Gaussian features (where bootstrap is anti-conservative)
    y_null = rng.normal(loc=5.0, scale=0.35, size=(8, 500))
    _, t_null, p_null, d0, s0_sq = _compute_eb_moderated_t_arrays(y_null[:4], y_null[4:])
    assert np.isfinite(d0) and d0 > 1.0
    assert np.isfinite(s0_sq) and 0.05 < s0_sq < 0.25
    assert float((p_null < 0.05).mean()) < 0.08  # well calibrated around 0.05

    # 2. Planted large signal (|eb_lfc| > delta) + small-but-consistent signal (|eb_lfc| < delta) + fast perms
    # Use 80 features with 200 perms so 10 tied signals attain BH FDR = 80 / (201 * 10) = 0.0398 <= 0.05.
    base = np.full((16, 80), 100.0, dtype=np.float64) * np.exp(rng.normal(0.0, 0.05, size=(16, 80)))
    base[:8, :5] *= 2.0**1.2  # large LFC ~ 1.2 >= delta=0.5 -> called DE
    base[:8, 5:10] *= 2.0**0.25  # tiny consistent LFC ~ 0.25 < delta=0.5 -> small FDR, blocked by |eb_lfc| >= delta
    names = [f"G_{i}" for i in range(80)]
    t0 = time.perf_counter()
    obs_df = _dirichlet_bootstrap_de_table(
        base[:8],
        base[8:],
        names,
        n_bootstrap=50,
        delta=0.5,
        fdr_target=0.05,
        pseudocount=0.5,
        rng=np.random.default_rng(0),
        sort=False,
    )
    from hdprovi.model._v2_counterfactual import _permutation_calibration

    calib, n_done, exact = _permutation_calibration(
        base,
        8,
        obs_df,
        n_permutations=200,
        n_bootstrap=50,
        delta=0.5,
        fdr_target=0.05,
        pseudocount=0.5,
        rng=np.random.default_rng(1),
        excluded_mask=None,
    )
    elapsed = time.perf_counter() - t0
    assert not exact and n_done == 200
    assert elapsed < 3.0, f"Vectorized EB-t permutations took too long: {elapsed:.2f}s"
    assert "eb_lfc" in obs_df.columns
    assert bool(obs_df.iloc[:5]["is_de_eb"].all()) is True
    assert bool(obs_df.iloc[5:10]["is_de_eb"].any()) is False
    # Tiny-LFC features achieve permutation_fdr <= 0.05, yet |eb_lfc| >= delta keeps is_de_permutation False
    assert bool((calib.iloc[5:10]["permutation_fdr"] <= 0.05).all()) is True
    assert bool(calib.iloc[:5]["is_de_permutation"].all()) is True
    assert bool(calib.iloc[5:10]["is_de_permutation"].any()) is False
    assert int(obs_df.iloc[10:]["is_de_eb"].sum()) <= 3


def test_seed_combiner_whole_transcriptome_attr_and_support_fraction_recompute(cf_fixture):
    """combine_hdprovi_seed_results guards whole_transcriptome parity and recomputes pooled support_fraction."""
    model, adata, wt = cf_fixture["model"], cf_fixture["adata"], cf_fixture["wt"]
    n_cells = adata.n_obs
    n_samples = len(model.sample_order)

    # Seed 0 supports 75% of (cell, target); seed 1 supports 50% -> pooled support_fraction = 0.625
    m0 = np.ones((n_cells, n_samples), dtype=bool)
    m0[:5, list(model.sample_order).index("S_4")] = False
    m1 = np.ones((n_cells, n_samples), dtype=bool)
    m1[:, list(model.sample_order).index("S_4")] = False
    adm0 = xr.DataArray(
        m0,
        dims=("cell_name", "sample"),
        coords={"cell_name": list(adata.obs_names), "sample": list(model.sample_order)},
    )
    adm1 = xr.DataArray(
        m1,
        dims=("cell_name", "sample"),
        coords={"cell_name": list(adata.obs_names), "sample": list(model.sample_order)},
    )

    kw = {"indices": np.arange(10), "target_samples": ["S_0", "S_4"], "n_draws": 2, "wt_decoder": wt}
    ds0 = model.sample_counterfactual_expression(adata, admissibility=adm0, random_state=1, **kw)
    ds1 = model.sample_counterfactual_expression(adata, admissibility=adm1, random_state=2, **kw)
    assert ds0.attrs["support_fraction"] == pytest.approx(0.75)
    assert ds1.attrs["support_fraction"] == pytest.approx(0.50)

    with pytest.warns(UserWarning, match="NaN in only some seeds"):
        comb = combine_hdprovi_seed_results({0: ds0, 1: ds1})
    assert comb.attrs["whole_transcriptome"] is True
    assert comb.attrs["transform_batch"] == "all"
    assert comb.attrs["support_fraction"] == pytest.approx(0.625)

    # Mismatched whole_transcriptome attribute raises ValueError even when shapes match
    bad = ds1.copy(deep=True)
    bad.attrs["whole_transcriptome"] = False
    with pytest.raises(ValueError, match="whole_transcriptome"):
        combine_hdprovi_seed_results({0: ds0, 1: bad})

    # Legacy dataset lacking whole_transcriptome emits an unverifiable warning instead of raising
    legacy = ds1.copy(deep=True)
    legacy.attrs.pop("whole_transcriptome")
    with pytest.warns(UserWarning, match="whole_transcriptome"):
        combine_hdprovi_seed_results({0: ds0, 1: legacy})
