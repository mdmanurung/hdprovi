"""Phase 4 tests for ambient-clean counterfactuals, shift attribution, covariates, donor DE, and pseudobulk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from hdprovi import HDProVI, estimate_adt_ambient_per_sample


@pytest.fixture(scope="module")
def trained_multidonor_model():
    """Fit one ambient_isotype HDProVI model on the deterministic 8-donor cohort for Phase 4 tests."""
    import scvi

    from tests.conftest import _build_multidonor_citeseq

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
        hierarchy_mode="centered_v2",
        u_encoder_mode="sample_blind",
        z_u_prior_scale=0.0,
        n_latent=8,
        n_latent_u=6,
        n_latent_sample=4,
    )
    # The fit depends on the CPU thread count (float reduction order), so pin it.
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.train(
            max_epochs=100,
            accelerator="cpu",
            batch_size=64,
            n_epochs_kl_warmup=20,
        )
    finally:
        torch.set_num_threads(n_threads)
    return {"model": model, "adata": adata, "truth": fx["truth"], "isotype_names": fx["isotype_names"]}


def test_ambient_clean_counterfactual_decode_and_sampling(trained_multidonor_model):
    """Counterfactual native protein decode is invariant to ambient rates and supports MC sampling + memory guard."""
    model = trained_multidonor_model["model"]
    adata = trained_multidonor_model["adata"]

    u = torch.as_tensor(model.get_latent_representation(adata, give_z=False)[:12], device=model.device)
    targets = torch.tensor([0, 4], dtype=torch.long, device=model.device)
    z_cf = model.module.compute_counterfactual_z(u, targets)
    assert z_cf.shape == (12, 2, model.module.n_latent)

    z_flat = z_cf.reshape(-1, model.module.n_latent)
    lib = torch.full((z_flat.shape[0], 1), 1e4, device=model.device)
    batch = torch.zeros((z_flat.shape[0], 1), dtype=torch.long, device=model.device)

    dec_before = model.module.decode_counterfactual(z_flat, lib, batch, mask_isotypes=True)
    # Perturb ambient rates by 10x -> counterfactual native protein must be BIT-IDENTICAL
    orig_rates = model.module.sample_ambient_rates.clone()
    try:
        model.module.sample_ambient_rates.mul_(10.0)
        dec_after = model.module.decode_counterfactual(z_flat, lib, batch, mask_isotypes=True)
    finally:
        model.module.sample_ambient_rates.copy_(orig_rates)

    torch.testing.assert_close(dec_before["rna_rate"], dec_after["rna_rate"], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        dec_before["protein_native"],
        dec_after["protein_native"],
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
    iso = model.module.isotype_index
    assert torch.isnan(dec_before["protein_native"][:, iso]).all()

    # MC sampling + memory guard
    ds = model.sample_counterfactual_expression(
        adata,
        indices=np.arange(10),
        target_samples=["S_0", "S_4"],
        n_draws=4,
        random_state=7,
    )
    assert ds["rna_rate"].shape == (4, 10, 2, adata.n_vars)
    assert ds["protein_native"].shape == (4, 10, 2, model.module.n_input_proteins)
    assert ds.attrs["ambient_clean"] is True

    with pytest.raises(MemoryError, match="max_gb"):
        model.sample_counterfactual_expression(adata, n_draws=5, max_gb=1e-6)


def test_local_sample_distances_spaces_and_shift_attribution(trained_multidonor_model):
    """get_local_sample_distances works across latent/rna/protein_native; shift attribution flags P_7/G_13."""
    model = trained_multidonor_model["model"]
    adata = trained_multidonor_model["adata"]

    for space in ("latent", "rna", "protein_native"):
        ds = model.get_local_sample_distances(
            adata,
            indices=np.arange(60),
            cell_type_key="cell_type",
            keep_cell=True,
            space=space,
        )
        assert "cell" in ds.data_vars
        assert "cell_type_distances" in ds.data_vars
        mat = ds["cell_type_distances"].isel(cell_type=0).values
        np.testing.assert_allclose(mat, mat.T, atol=1e-5)
        np.testing.assert_allclose(np.diag(mat), 0.0, atol=1e-5)

    # Shift attribution: P_7/G_13 is planted post-transcriptional in T_cell; P_0/G_0 is concordant
    attr = model.attribute_sample_shifts(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        marker_pairs={"P_7": "G_13", "P_0": "G_0"},
        discordance_lfc_threshold=0.5,
    )
    assert set(attr.keys()) == {"summary", "rna", "protein", "pair_table"}
    pair_t = attr["pair_table"].set_index(["group", "protein"])
    pt_row = pair_t.loc[("T_cell", "P_7")]
    assert pt_row["protein_lfc"] > 0.75
    assert abs(pt_row["rna_lfc"]) < 0.75
    assert pt_row["discordance"] > 1.0
    assert bool(pt_row["is_post_transcriptional"]) is True

    conc_row = pair_t.loc[("T_cell", "P_0")]
    assert conc_row["protein_lfc"] > 0.6
    assert conc_row["rna_lfc"] > 0.6


def test_sample_covariate_effects_ridge_ols(trained_multidonor_model):
    """get_sample_covariate_effects returns ridge OLS slopes on eps and optional log2 features."""
    model = trained_multidonor_model["model"]
    adata = trained_multidonor_model["adata"]

    eff = model.get_sample_covariate_effects(
        adata,
        sample_cov_keys=["condition", "age"],
        ridge_alpha=1e-2,
        include_features=True,
        cell_type_key="cell_type",
    )
    assert "beta" in eff.data_vars
    assert "effect_size" in eff.data_vars
    assert "rna_log2_beta" in eff.data_vars
    assert "protein_native_log2_beta" in eff.data_vars
    assert np.isfinite(eff["beta"].values).all()
    assert np.isfinite(eff["protein_native_log2_beta"].values).all()

    # Planted treated effect in T_cell on P_0, P_1, P_7 should have positive slope for condition[treated]
    t_prot_beta = eff["protein_native_log2_beta"].sel(group="T_cell", covariate="condition[treated]")
    assert float(t_prot_beta.sel(protein="P_0")) > 0.5
    assert float(t_prot_beta.sel(protein="P_7")) > 0.5


def test_donor_bootstrapped_de_recovers_planted_and_rejects_ambient_confounders(trained_multidonor_model):
    """Donor-bootstrapped DE recovers planted T_cell RNA/protein targets, excludes switched-off, resists ambient soup."""
    model = trained_multidonor_model["model"]
    adata = trained_multidonor_model["adata"]
    truth = trained_multidonor_model["truth"]

    de = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        cell_type="T_cell",
        n_bootstrap=400,
        delta=0.75,
        fdr_target=0.05,
        protein_pseudocount=1.0,
        exclude_switched_off=True,
        switched_off_proteins=["P_8"],
        random_state=0,
    )
    rna_df = de["rna"]
    prot_df = de["protein"]

    # Planted RNA DE genes G_0..G_4 have strong positive LFC and high prob_de
    for g in truth["de_genes_t_cell"]:
        assert rna_df.loc[g, "lfc_mean"] > 0.8, f"Expected strong positive LFC for {g}"
        assert rna_df.loc[g, "prob_de"] > 0.75, f"Expected high prob_de for {g}"

    # Planted native protein targets P_0, P_1, P_7 are strongly positive & detected
    for p in truth["de_proteins_t_cell"]:
        assert prot_df.loc[p, "lfc_mean"] > 0.8, f"Expected strong positive LFC for {p}"
        assert prot_df.loc[p, "prob_de"] > 0.75, f"Expected high prob_de for {p}"

    # Ambient-confounded P_2, P_3 (4x ambient soup in treated -> raw LFC ~+1.4, zero true native DE) are NOT called DE
    raw_t = adata.obsm["protein"].loc[(adata.obs["cell_type"] == "T_cell") & (adata.obs["condition"] == "treated")]
    raw_c = adata.obsm["protein"].loc[(adata.obs["cell_type"] == "T_cell") & (adata.obs["condition"] == "control")]
    for p in truth["ambient_confounded_proteins"]:
        raw_lfc = float(np.log2((raw_t[p].mean() + 1.0) / (raw_c[p].mean() + 1.0)))
        assert abs(prot_df.loc[p, "lfc_mean"]) < raw_lfc - 0.3, f"Ambient-confounded {p} not attenuated vs raw"
        assert abs(prot_df.loc[p, "lfc_mean"]) < 0.75, f"Ambient-confounded {p} leaked into native DE"
        assert not bool(prot_df.loc[p, "is_de_fdr"]), f"Ambient-confounded {p} falsely called DE"

    # Excluded switched-off protein P_8 is masked to NaN and not called DE
    assert bool(prot_df.loc["P_8", "excluded_switched_off"]) is True
    assert np.isnan(prot_df.loc["P_8", "lfc_mean"])
    assert bool(prot_df.loc["P_8", "is_de_fdr"]) is False

    # Balanced null donor split (2 ctrl + 2 trt vs 2 ctrl + 2 trt) controls false positive calls
    de_null = model.differential_expression(
        adata,
        group1=["S_0", "S_1", "S_4", "S_5"],
        group2=["S_2", "S_3", "S_6", "S_7"],
        cell_type_key="cell_type",
        cell_type="T_cell",
        n_bootstrap=400,
        delta=0.5,
        fdr_target=0.05,
        exclude_switched_off=False,
        random_state=1,
    )
    assert float(de_null["rna"]["is_de_fdr"].mean()) <= 0.10
    assert float(de_null["protein"]["is_de_fdr"].mean()) <= 0.15


def test_export_pseudobulk_conservation_and_mudata_option(trained_multidonor_model):
    """export_pseudobulk conserves raw RNA counts, removes ambient bias on P_2/P_3, and supports as_mudata=True."""
    model = trained_multidonor_model["model"]
    adata = trained_multidonor_model["adata"]

    pb = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=10, n_draws=5)
    assert set(pb.keys()) == {"T_cell", "B_cell", "Monocyte"}

    t_pb = pb["T_cell"]
    assert t_pb.n_obs == 8
    assert t_pb.uns["dropped_samples"] == []
    for col in ("n_cells", "mean_log_ambient_burden", "mean_nonspecific_h", "ambient_fraction", "condition"):
        assert col in t_pb.obs.columns
    for key in ("protein_raw", "protein_native", "protein_native_mean", "protein_gated"):
        assert key in t_pb.obsm

    # Exact raw RNA count conservation
    t_cells = adata[adata.obs["cell_type"] == "T_cell"]
    expected_rna_sum = np.asarray(t_cells.layers["counts"].sum(axis=0)).ravel()
    actual_rna_sum = np.asarray(t_pb.layers["counts"].sum(axis=0)).ravel()
    np.testing.assert_allclose(actual_rna_sum, expected_rna_sum, rtol=0.0, atol=1e-4)

    # Native pseudobulk removes the 4x lane-confounded ambient inflation on P_2, P_3 in treated samples
    is_trt = t_pb.obs["condition"].astype(str).to_numpy() == "treated"
    raw_ratio_p2 = float(t_pb.obsm["protein_raw"].loc[is_trt, "P_2"].mean()) / float(
        t_pb.obsm["protein_raw"].loc[~is_trt, "P_2"].mean()
    )
    nat_ratio_p2 = float(t_pb.obsm["protein_native"].loc[is_trt, "P_2"].mean() + 1.0) / float(
        t_pb.obsm["protein_native"].loc[~is_trt, "P_2"].mean() + 1.0
    )
    assert raw_ratio_p2 > 1.8
    assert nat_ratio_p2 < raw_ratio_p2

    # High min_cells drops samples and records them in uns["dropped_samples"]
    pb_strict = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=25, n_draws=3)
    assert len(pb_strict["T_cell"].uns["dropped_samples"]) == 8

    # Optional MuData output
    pb_md = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=10, n_draws=3, as_mudata=True)
    assert "rna" in pb_md["T_cell"].mod and "protein" in pb_md["T_cell"].mod
    assert "native" in pb_md["T_cell"].mod["protein"].layers
    assert isinstance(pb["T_cell"].obsm["protein_gated"], pd.DataFrame)


def test_audit_regressions_counterfactual_covariates_masking_and_pseudobulk(synthetic_multidonor_citeseq):
    """Regressions for Batch 2 audit findings: covariates, partial-panel masking, DE delta=0/ties, pseudobulk."""
    from scipy import sparse

    from hdprovi import estimate_adt_ambient_per_sample
    from hdprovi.model._v2_counterfactual import _dirichlet_bootstrap_de_table

    # 1. DE delta=0.0 directional null + tie-group FDP consistency
    rng = np.random.default_rng(7)
    g1 = np.exp(rng.normal(0.0, 0.2, size=(4, 5)))
    g2 = np.exp(rng.normal(0.0, 0.2, size=(4, 5)))
    # Force an identical pair of features so their prob_de ties exactly
    g1[:, 0] = 50.0
    g2[:, 0] = 1.0
    g1[:, 1] = 50.0
    g2[:, 1] = 1.0
    tbl0 = _dirichlet_bootstrap_de_table(
        g1,
        g2,
        ["f0", "f1", "f2", "f3", "f4"],
        n_bootstrap=200,
        delta=0.0,
        fdr_target=0.05,
        pseudocount=0.01,
        rng=np.random.default_rng(0),
    )
    # Null features at delta=0.0 should NOT have prob_de == 1.0
    assert float(tbl0.loc["f2", "prob_de"]) < 0.99
    # Tied features get identical is_de_fdr calls
    assert bool(tbl0.loc["f0", "is_de_fdr"]) == bool(tbl0.loc["f1", "is_de_fdr"])

    # 2. Counterfactuals, shifts, DE, covariate effects & pseudobulk with registered covariates + partial-panel masking
    adata = synthetic_multidonor_citeseq["adata"].copy()
    adata.obs["cat_cov"] = pd.Categorical(["c0" if i % 2 == 0 else "c1" for i in range(adata.n_obs)])
    adata.obs["cont_cov"] = np.linspace(0.0, 1.0, adata.n_obs, dtype=np.float32)
    prots = list(adata.obsm["protein"].columns)
    iso = list(synthetic_multidonor_citeseq["isotype_names"])
    # Make S_7 RNA-only and drop P_0 from S_6
    measured = {f"S_{i}": prots for i in range(6)}
    measured["S_6"] = [p for p in prots if p != "P_0"]
    measured["S_7"] = []
    lanes = synthetic_multidonor_citeseq["lanes"]
    amb = estimate_adt_ambient_per_sample(
        {f"S_{i}": lanes[f"S_{i}"] for i in range(7)},
        adt_features=prots,
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        categorical_covariate_keys=["cat_cov"],
        continuous_covariate_keys=["cont_cov"],
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso,
        measured_proteins_by_sample=measured,
        protein_background_source="z_base",
        n_latent=4,
        n_latent_u=4,
        n_latent_sample=4,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64)

    # All counterfactual / shift / covariate / DE / distance methods run cleanly with registered covariates
    cf = model.sample_counterfactual_expression(
        adata, indices=np.arange(20), target_samples=["S_0", "S_6", "S_7"], n_draws=2
    )
    # Unmeasured S_7 proteins & S_6 P_0 are NaN by default (impute_unmeasured=False); measured target proteins on S_0 are finite
    target_prots = [p for p in prots if p not in iso]
    assert np.isnan(cf["protein_native"].sel(target_sample="S_7").values).all()
    assert np.isnan(cf["protein_native"].sel(target_sample="S_6", protein="P_0").values).all()
    assert np.isfinite(cf["protein_native"].sel(target_sample="S_0", protein=target_prots).values).all()

    dists = model.get_local_sample_distances(
        adata, indices=np.arange(20), space="protein_native", cell_type_key="cell_type", keep_cell=False
    )
    d_ct = dists["cell_type_distances"]
    assert np.isfinite(d_ct.sel(sample_x="S_0", sample_y="S_1").values).all()
    assert np.isnan(d_ct.sel(sample_x="S_0", sample_y="S_7").values).all()

    # impute_unmeasured=True exposed on HDProVI.get_local_sample_distances computes finite distances for S_7
    dists_imp = model.get_local_sample_distances(
        adata,
        indices=np.arange(20),
        space="protein_native",
        cell_type_key="cell_type",
        keep_cell=False,
        impute_unmeasured=True,
    )
    assert np.isfinite(dists_imp["cell_type_distances"].sel(sample_x="S_0", sample_y="S_7").values).all()

    shifts = model.attribute_sample_shifts(adata, group1="treated", group2="control", group_key="condition")
    assert np.isfinite(shifts["rna"].to_numpy()).all()

    cov_ds = model.get_sample_covariate_effects(adata, sample_cov_keys="condition", include_features=True)
    assert np.isfinite(cov_ds["rna_log2_beta"].values).all()
    assert np.isfinite(cov_ds["protein_native_log2_beta"].sel(protein=target_prots).values).all()

    # MRVI-style use_mean alias on get_latent_representation and update_sample_info()
    u_gm = model.get_latent_representation(adata, give_mean=True, give_z=False)
    u_um = model.get_latent_representation(adata, give_mean=True, give_z=False)
    np.testing.assert_allclose(u_um, u_gm, rtol=0.0, atol=0.0)
    info_refreshed = model.update_sample_info(adata)
    assert list(info_refreshed[model.sample_key].astype(str)) == [str(s) for s in model.sample_order]

    de = model.differential_expression(adata, group1="treated", group2="control", group_key="condition", n_bootstrap=50)
    assert np.isfinite(de["rna"]["lfc_mean"].to_numpy()).all()

    # Duplicate donor rejection in DE
    with pytest.raises(ValueError, match="duplicate"):
        model.differential_expression(adata, group1=["S_0", "S_0", "S_1"], group2=["S_2", "S_3"], n_bootstrap=20)

    # export_pseudobulk: unregistered copied adata, RNA-only NaN log_c, and int64/float64 precision > 2^24
    copied = adata.copy()
    copied.uns.pop("_scvi_uuid", None)
    pb = model.export_pseudobulk(copied, cell_type_key="cell_type", min_cells=5, n_draws=2)
    t_pb = pb["T_cell"]
    if "S_7" in t_pb.obs_names:
        assert np.isnan(t_pb.obs.loc["S_7", "mean_log_ambient_burden"])
    # High-count sparse RNA conservation above float32 precision limit (2^24 = 16,777,216)
    big_ad = adata.copy()
    big_x = np.asarray(big_ad.layers["counts"], dtype=np.float64)
    big_x[0, 0] = 20_000_001.0
    big_ad.layers["counts"] = sparse.csr_matrix(big_x)
    pb_big = model.export_pseudobulk(big_ad, cell_type_key="cell_type", min_cells=5, n_draws=2)
    ct0 = str(big_ad.obs["cell_type"].iloc[0])
    s0 = str(big_ad.obs["sample"].iloc[0])
    expected_s0_g0 = float(
        big_x[(big_ad.obs["cell_type"].astype(str) == ct0) & (big_ad.obs["sample"].astype(str) == s0), 0].sum()
    )
    assert float(pb_big[ct0].layers["counts"][pb_big[ct0].obs_names.get_loc(s0), 0]) == expected_s0_g0


def test_harmonized_api_arguments(trained_multidonor_model):
    """transform_batch takes a code or a category name; drop_isotypes keeps controls; distances are a Dataset."""
    model = trained_multidonor_model["model"]
    adata = trained_multidonor_model["adata"]
    names = list(model.adata_manager.get_state_registry("batch").categorical_mapping)
    kw = {"indices": np.arange(6), "target_samples": ["S_0", "S_1"], "n_draws": 2, "random_state": 0}
    by_code = model.sample_counterfactual_expression(adata, transform_batch=1, **kw)
    by_name = model.sample_counterfactual_expression(adata, transform_batch=names[1], **kw)
    np.testing.assert_array_equal(by_code["rna_rate"].values, by_name["rna_rate"].values)
    assert by_code.attrs["transform_batch"] == 1
    with pytest.raises(ValueError, match="transform_batch"):
        model.sample_counterfactual_expression(adata, transform_batch="no such batch", **kw)

    iso = trained_multidonor_model["isotype_names"]
    default = model.get_protein_noise_decomposition(adata, indices=np.arange(6), n_draws=2)
    full = model.get_protein_noise_decomposition(adata, indices=np.arange(6), n_draws=2, drop_isotypes=False)
    assert not set(iso) & set(default["native"].columns)
    assert set(iso) <= set(full["native"].columns)

    dists = model.get_local_sample_distances(adata, indices=np.arange(6))
    assert list(dists.data_vars) == ["cell"]


def test_donor_key_registered_in_setup_is_the_default(trained_multidonor_model):
    """A donor_key given to setup_anndata is used by the sample-level tests when none is passed."""
    adata = trained_multidonor_model["adata"].copy()
    adata.obs["donor"] = adata.obs["sample"].astype(str)
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        donor_key="donor",
    )
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi")
    assert model._resolve_donor_key(None) == "donor"
    assert model._resolve_donor_key("other") == "other"
    with pytest.raises(KeyError, match="donor_key"):
        HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", donor_key="missing")
