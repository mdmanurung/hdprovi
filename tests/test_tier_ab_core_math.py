"""Unit tests for Tier A1 + B3/B4/B5 core model & math upgrades."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import scvi
import torch

from hdprovi import HDProVI, calibrate_protein_intervals, protein_native_intervals
from hdprovi.model._devicedata import DataSplitter
from hdprovi.model._protein_intervals import _native_count_draws
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq


@pytest.fixture(scope="module")
def trained_ambient_isotype():
    adata, _, empties = simulate_citeseq(seed=11, cells_per_donor=25, n_empty=600)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = 0
    torch.manual_seed(0)
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        n_latent=4,
        n_latent_u=4,
    )
    model.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)
    return model, adata


# ---------------------------------------------------------------------------
# 1. export_pseudobulk default native_posterior + protein_key toggle
# ---------------------------------------------------------------------------


def test_export_pseudobulk_defaults_to_native_posterior_and_supports_native(trained_ambient_isotype):
    model, adata = trained_ambient_isotype
    pb_default = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, n_draws=3)
    pb_prior = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, n_draws=3, protein_key="native")

    for grp, pb in pb_default.items():
        assert pb.uns["protein_key"] == "native_posterior"
        assert pb_prior[grp].uns["protein_key"] == "native"
        assert pb.obsm["protein_native"].shape == pb_prior[grp].obsm["protein_native"].shape
        assert np.all(np.isfinite(pb.obsm["protein_native"].to_numpy()))

    # Verify exact aggregation against decomposition with n_draws=1
    scvi.settings.seed = 0
    torch.manual_seed(0)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=1, impute_unmeasured=False)
    scvi.settings.seed = 0
    torch.manual_seed(0)
    pb_post = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, n_draws=1)
    grp = next(iter(pb_post))
    sample = pb_post[grp].obs_names[0]
    mask = (adata.obs["cell_type"].astype(str) == grp) & (adata.obs["donor"].astype(str) == sample)
    expected_sum = decomp["native_posterior"].loc[mask].sum(axis=0).to_numpy(dtype=np.float64)
    np.testing.assert_allclose(pb_post[grp].obsm["protein_native"].loc[sample].to_numpy(), expected_sum, rtol=1e-5)

    with pytest.raises(ValueError, match="protein_key"):
        model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, protein_key="invalid")


# ---------------------------------------------------------------------------
# 2. Batch-indexed prior scaling (N_{b(c)} vs n_obs_total)
# ---------------------------------------------------------------------------


def test_batch_indexed_prior_scaling_uses_batch_cell_counts():
    """Per-batch priors scale by 1/N_{b(c)} while global nuisance_lambda scales by 1/N_total."""
    adata, _, empties = simulate_citeseq(seed=13, cells_per_donor=30, n_empty=600)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    # Create strongly imbalanced batches: 12 cells in batch 0, rest in batch 1
    batches = np.array(["b1"] * adata.n_obs, dtype=object)
    batches[:12] = "b0"
    adata.obs["imb_batch"] = pd.Categorical(batches, categories=["b0", "b1"])
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="imb_batch")

    m_scaled = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        scale_global_priors_by_n_obs=True,
        efficiency_prior_mode="independent",
    )
    m_unscaled = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        scale_global_priors_by_n_obs=False,
        efficiency_prior_mode="independent",
    )
    n_b0 = 12.0
    n_b1 = float(adata.n_obs - 12)
    n_tot = float(adata.n_obs)

    # Check eta_pen (batch-indexed) scales by 1/N_b
    with torch.no_grad():
        for m in (m_scaled, m_unscaled):
            m.module.nuisance_eta.fill_(2.0)
            m.module.nuisance_eta[:, m.module.isotype_index] = 0.0
            m.module.nuisance_lambda.fill_(0.0)
            m.module.nonspecific_isotype_reg = 1.0
    b_idx = torch.tensor([0, 1], dtype=torch.long)
    p_sc = m_scaled.module._nonspecific_isotype_penalty(b_idx).detach().numpy()
    p_un = m_unscaled.module._nonspecific_isotype_penalty(b_idx).detach().numpy()
    np.testing.assert_allclose(p_sc[0], p_un[0] / n_b0, rtol=1e-5)
    np.testing.assert_allclose(p_sc[1], p_un[1] / n_b1, rtol=1e-5)

    # Check lam_pen (global) scales by 1/N_total
    with torch.no_grad():
        for m in (m_scaled, m_unscaled):
            m.module.nuisance_eta.fill_(0.0)
            m.module.nuisance_lambda.fill_(2.0)
            m.module.nuisance_lambda[:, m.module.isotype_index] = 0.0
    p_sc_lam = m_scaled.module._nonspecific_isotype_penalty(b_idx).detach().numpy()
    p_un_lam = m_unscaled.module._nonspecific_isotype_penalty(b_idx).detach().numpy()
    np.testing.assert_allclose(p_sc_lam, p_un_lam / n_tot, rtol=1e-5)

    # Check lkl_back_pro_full (per-batch efficiency prior) scales by 1/N_b
    with torch.no_grad():
        for m in (m_scaled, m_unscaled):
            m.module.background_mixing_reg = 0.0
            m.module.nonspecific_isotype_reg = 0.0
            m.module.log_per_batch_efficiency.fill_(0.5)
    idx = np.array([0, 20])  # cell 0 is in b0 (N=12), cell 20 is in b1 (N=N-12)
    tensors = next(iter(m_scaled._make_data_loader(adata=adata, indices=idx, batch_size=2)))
    inf_sc = m_scaled.module.inference(**m_scaled.module._get_inference_input(tensors))
    gen_sc = m_scaled.module.generative(**m_scaled.module._get_generative_input(tensors, inf_sc))
    _, kl_sc, _ = m_scaled.module._loss_with_mc_samples(tensors, inf_sc, gen_sc, pro_recons_weight=1.0, kl_weight=1.0)
    nkl_sc = m_scaled.module._nuisance_kl(inf_sc, batch_index=tensors["batch"])
    inf_un = m_unscaled.module.inference(**m_unscaled.module._get_inference_input(tensors))
    gen_un = m_unscaled.module.generative(**m_unscaled.module._get_generative_input(tensors, inf_un))
    _, kl_un, _ = m_unscaled.module._loss_with_mc_samples(tensors, inf_un, gen_un, pro_recons_weight=1.0, kl_weight=1.0)
    nkl_un = m_unscaled.module._nuisance_kl(inf_un, batch_index=tensors["batch"])
    eff_sc = (kl_sc["kl_div_back_pro"] - nkl_sc).detach().numpy()
    eff_un = (kl_un["kl_div_back_pro"] - nkl_un).detach().numpy()
    np.testing.assert_allclose(eff_sc[0], eff_un[0] / n_b0, rtol=1e-5)
    np.testing.assert_allclose(eff_sc[1], eff_un[1] / n_b1, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Wire v2.1 protein posterior options end-to-end
# ---------------------------------------------------------------------------


def test_v21_protein_options_wired_through_gate_and_intervals(trained_ambient_isotype):
    model, adata = trained_ambient_isotype
    gates = model.gate_proteins(
        adata,
        n_draws=3,
        native_posterior_mode="gamma_poisson",
        outlier_bg_prob=0.01,
    )
    assert all(str(dt) == "boolean" for dt in gates.dtypes)

    with pytest.raises(ValueError, match="native_posterior_mode"):
        model.gate_proteins(adata, n_draws=2, native_posterior_mode="bad")
    with pytest.raises(ValueError, match="outlier_bg_prob"):
        model.gate_proteins(adata, n_draws=2, outlier_bg_prob=0.5)

    iv_a = protein_native_intervals(
        model,
        adata,
        indices=np.arange(10),
        n_draws=20,
        random_state=4,
        native_posterior_mode="gamma_poisson",
        outlier_bg_prob=0.01,
    )
    iv_b = protein_native_intervals(
        model,
        adata,
        indices=np.arange(10),
        n_draws=20,
        random_state=4,
        native_posterior_mode="gamma_poisson",
        outlier_bg_prob=0.01,
    )
    for key in iv_a:
        pd.testing.assert_frame_equal(iv_a[key], iv_b[key])
    assert (iv_a["q0.025"].to_numpy() >= 0.0).all()
    assert (iv_a["q0.025"].to_numpy() <= iv_a["q0.5"].to_numpy()).all()
    assert (iv_a["q0.5"].to_numpy() <= iv_a["q0.975"].to_numpy()).all()

    with pytest.warns(UserWarning, match="noisy interval tails"):
        decomp_iv = model.get_protein_noise_decomposition(
            adata,
            indices=np.arange(10),
            n_draws=10,
            quantiles=(0.1, 0.9),
            native_posterior_mode="gamma_poisson",
            outlier_bg_prob=0.01,
        )
    assert "native_count_q0.1" in decomp_iv and "native_count_q0.9" in decomp_iv

    # Verify _native_count_draws rejects invalid arguments
    tensors = next(iter(model._make_data_loader(adata=adata, indices=np.arange(4), batch_size=4)))
    gen = torch.Generator().manual_seed(0)
    with pytest.raises(ValueError, match="native_posterior_mode"):
        _native_count_draws(model.module, tensors, 2, gen, native_posterior_mode="bad")
    with pytest.raises(ValueError, match="outlier_bg_prob"):
        _native_count_draws(model.module, tensors, 2, gen, outlier_bg_prob=0.7)


# ---------------------------------------------------------------------------
# 4. HDProVI.populate_adata
# ---------------------------------------------------------------------------


def test_populate_adata_writes_latents_protein_posteriors_and_qc(trained_ambient_isotype):
    model, adata = trained_ambient_isotype
    populated = model.populate_adata(
        adata,
        n_draws=3,
        native_posterior_mode="gamma_poisson",
        outlier_bg_prob=0.005,
        copy=True,
    )
    assert populated is not adata
    assert "X_hdprovi_u" not in adata.obsm
    assert populated.obsm["X_hdprovi_u"].shape == (adata.n_obs, 4)
    assert populated.obsm["X_hdprovi_z"].shape == (adata.n_obs, 4)
    assert isinstance(populated.obsm["native_posterior"], pd.DataFrame)
    assert isinstance(populated.obsm["positive_probability"], pd.DataFrame)
    assert populated.obsm["native_posterior"].shape[0] == adata.n_obs
    assert "hdprovi_qc" in populated.uns
    qc = populated.uns["hdprovi_qc"]
    assert qc["protein_noise_model"] == "ambient_isotype"
    assert qc["native_posterior_mode"] == "gamma_poisson"
    assert qc["outlier_bg_prob"] == pytest.approx(0.005)
    assert qc["n_obs"] == adata.n_obs

    # qc_key=None skips uns
    no_qc = model.populate_adata(adata, n_draws=2, qc_key=None, copy=True)
    assert "hdprovi_qc" not in no_qc.uns


# ---------------------------------------------------------------------------
# 5. get_rna_posterior prior-data conflict guard
# ---------------------------------------------------------------------------


def test_get_rna_posterior_flags_prior_data_conflict():
    adata, _, _ = simulate_citeseq(seed=5, cells_per_donor=20, n_empty=400)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    torch.manual_seed(0)
    model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi", n_latent=4)
    model.is_trained_ = True

    # Inject an extreme clonal outlier (6,739 counts) in cell 0, gene 0
    ad_out = adata.copy()
    X_mod = np.asarray(ad_out.X, dtype=np.float32).copy()
    X_mod[0, 0] = 6739.0
    ad_out.X = X_mod
    out = model.get_rna_posterior(ad_out, indices=np.arange(10), n_draws=3, random_state=0)
    assert {"mean", "lower", "upper", "log_mean", "log_sd", "prior_conflict"}.issubset(out.keys())
    pc = out["prior_conflict"]
    assert pc.dtypes.eq(bool).all()
    assert bool(pc.iloc[0, 0]) is True

    with pytest.raises(ValueError, match="prior_conflict_alpha"):
        model.get_rna_posterior(adata, indices=np.arange(5), n_draws=1, prior_conflict_alpha=0.0)
    with pytest.raises(ValueError, match="prior_conflict_alpha"):
        model.get_rna_posterior(adata, indices=np.arange(5), n_draws=1, prior_conflict_alpha=0.5)


# ---------------------------------------------------------------------------
# 6. device_cache toggle on DataSplitter and HDProVI.train()
# ---------------------------------------------------------------------------


def test_device_cache_toggle_disables_device_copy_and_trains():
    adata, _, _ = simulate_citeseq(seed=3, cells_per_donor=15, n_empty=200)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = 0
    model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi", n_latent=4)

    splitter = DataSplitter(model.adata_manager, device_cache=False)
    splitter.trainer = SimpleNamespace(strategy=SimpleNamespace(root_device=torch.device("cuda", 0)))
    with patch("hdprovi.model._devicedata._device_tensors") as mock_build:
        assert splitter._device_copy(object()) is None
        mock_build.assert_not_called()

    # End-to-end train() with device_cache=False works cleanly
    model.train(max_epochs=1, accelerator="cpu", device_cache=False, enable_progress_bar=False)
    assert model.is_trained_


# ---------------------------------------------------------------------------
# 7. Surgical query mapping expands persistent n_obs_per_sample buffer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["scale_global_priors_by_n_obs"])
def test_load_query_data_expands_n_obs_per_sample(tmp_path, flag):
    adata, _, _ = simulate_citeseq(seed=7, cells_per_donor=20, n_empty=200)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = 0
    torch.manual_seed(0)
    ref_model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="totalvi",
        n_latent=4,
        n_latent_u=4,
        **{flag: True},
    )
    ref_model.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)
    n_ref_samples = int(ref_model.module.n_obs_per_sample.shape[0])

    ref_dir = tmp_path / f"ref_{flag}"
    ref_model.save(ref_dir, overwrite=True)

    q = adata[:20].copy()
    q.obs_names = [f"q_{i}" for i in range(q.n_obs)]
    q.obs["donor"] = pd.Categorical(["Q_NEW"] * q.n_obs)
    q.uns.pop("_scvi_uuid", None)
    HDProVI.prepare_query_anndata(q, ref_dir)

    qm_disk = HDProVI.load_query_data(q, ref_dir)
    qm_mem = HDProVI.load_query_data(q, ref_model)

    assert qm_disk.module.n_obs_per_sample.shape == (n_ref_samples + 1,)
    assert torch.equal(
        qm_disk.module.n_obs_per_sample[:n_ref_samples].cpu(),
        ref_model.module.n_obs_per_sample.cpu(),
    )
    assert float(qm_disk.module.n_obs_per_sample[-1]) == 20.0
    assert torch.equal(
        qm_disk.module.n_obs_per_sample.cpu(),
        qm_mem.module.n_obs_per_sample.cpu(),
    )

    qm_disk.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)
    elbo = qm_disk.history["elbo_train"].to_numpy(dtype=np.float64)
    assert np.isfinite(elbo).all()


# ---------------------------------------------------------------------------
# 8. v2.1 statistical review fixes: populate_adata imputation, Beta-Binomial
#    count vs rate estimand, and export_pseudobulk protein_background
# ---------------------------------------------------------------------------


def test_populate_adata_imputes_unmeasured_proteins_from_prior():
    adata, _, empties = simulate_citeseq(seed=17, cells_per_donor=20, n_empty=400)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    all_prots = list(adata.obsm["protein"].columns)
    bio_prots = [p for p in all_prots if p not in ISOTYPES]
    donors = sorted(adata.obs["donor"].astype(str).unique())
    masked_donor = donors[0]
    masked_prot = bio_prots[0]
    kept_prots = [p for p in all_prots if p != masked_prot]
    meas_map = {d: (kept_prots if d == masked_donor else all_prots) for d in donors}

    # Zero the masked protein for masked_donor to prove zero observation leakage
    prot_df = adata.obsm["protein"].copy()
    is_masked_cell = (adata.obs["donor"].astype(str) == masked_donor).to_numpy()
    prot_df.loc[is_masked_cell, masked_prot] = 0.0
    adata.obsm["protein"] = prot_df

    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = 0
    torch.manual_seed(0)
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=list(ISOTYPES),
        measured_proteins_by_sample=meas_map,
        n_latent=4,
        n_latent_u=4,
    )
    model.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)

    # Default impute_unmeasured=False leaves unmeasured entries as NaN
    pop_no_imp = model.populate_adata(adata, n_draws=3, drop_isotypes=False, impute_unmeasured=False, copy=True)
    assert pop_no_imp.obsm["native_posterior"].loc[is_masked_cell, masked_prot].isna().all()
    assert pop_no_imp.obsm["positive_probability"].loc[is_masked_cell, masked_prot].isna().all()
    assert pop_no_imp.uns["hdprovi_qc"]["impute_unmeasured"] is False

    # impute_unmeasured=True fills unmeasured bio slots from prior native & foreground_probability
    captured: dict[str, pd.DataFrame] = {}
    orig_decomp = model.get_protein_noise_decomposition

    def _capture(*args, **kwargs):
        res = orig_decomp(*args, **kwargs)
        captured.update(res)
        return res

    with patch.object(model, "get_protein_noise_decomposition", side_effect=_capture):
        pop_imp = model.populate_adata(adata, n_draws=3, drop_isotypes=False, impute_unmeasured=True, copy=True)

    assert pop_imp.uns["hdprovi_qc"]["impute_unmeasured"] is True
    assert np.isfinite(pop_imp.obsm["native_posterior"].loc[is_masked_cell, masked_prot].to_numpy()).all()
    assert np.isfinite(pop_imp.obsm["positive_probability"].loc[is_masked_cell, masked_prot].to_numpy()).all()
    pd.testing.assert_series_equal(
        pop_imp.obsm["native_posterior"].loc[is_masked_cell, masked_prot],
        captured["native"].loc[is_masked_cell, masked_prot],
    )
    pd.testing.assert_series_equal(
        pop_imp.obsm["positive_probability"].loc[is_masked_cell, masked_prot],
        captured["foreground_probability"].loc[is_masked_cell, masked_prot],
    )
    # Isotype positive_probability stays NaN when drop_isotypes=False
    for iso in ISOTYPES:
        assert pop_imp.obsm["positive_probability"][iso].isna().all()


def test_protein_native_intervals_gamma_poisson_count_vs_rate_estimand(trained_ambient_isotype):
    model, adata = trained_ambient_isotype
    idx = np.arange(20)
    raw = adata.obsm["protein"].iloc[idx].to_numpy(dtype=np.float64)

    iv_cnt = protein_native_intervals(
        model,
        adata,
        indices=idx,
        n_draws=60,
        drop_isotypes=False,
        random_state=3,
        native_posterior_mode="gamma_poisson",
        estimand="count",
    )
    for frame in iv_cnt.values():
        assert frame.attrs["estimand"] == "count"
    lo_c = iv_cnt["q0.025"].to_numpy(dtype=np.float64)
    hi_c = iv_cnt["q0.975"].to_numpy(dtype=np.float64)
    assert (lo_c >= 0.0).all()
    assert (hi_c <= np.rint(raw) + 1e-6).all()
    # y == 0 entries stay identically 0, and isotypes stay identically 0
    assert (hi_c[raw == 0.0] == 0.0).all()
    for iso in ISOTYPES:
        assert (iv_cnt["q0.975"][iso].to_numpy() == 0.0).all()

    # Exact discrete draws under _native_count_draws are integer-valued and <= y
    tensors = next(iter(model._make_data_loader(adata=adata, indices=idx, batch_size=20)))
    gen = torch.Generator().manual_seed(0)
    draws = _native_count_draws(
        model.module, tensors, 20, gen, native_posterior_mode="gamma_poisson", estimand="count"
    ).numpy()
    assert np.allclose(draws, np.rint(draws))
    assert (draws >= 0.0).all()

    # calibrate_protein_intervals accepts estimand='count'
    cal = calibrate_protein_intervals(iv_cnt, list(adata.obs_names[idx[:5]]), target=0.90)
    assert "pooled_coverage" in cal

    # estimand='rate' tags attrs and is rejected by integer-offset calibrate_protein_intervals
    iv_rate = protein_native_intervals(
        model,
        adata,
        indices=idx,
        n_draws=40,
        drop_isotypes=True,
        random_state=3,
        native_posterior_mode="gamma_poisson",
        estimand="rate",
    )
    for frame in iv_rate.values():
        assert frame.attrs["estimand"] == "rate"
    assert (iv_rate["q0.025"].to_numpy(dtype=np.float64) >= 0.0).all()
    with pytest.raises(ValueError, match="estimand='count'"):
        calibrate_protein_intervals(iv_rate, list(adata.obs_names[idx[:5]]), target=0.90)

    with pytest.raises(ValueError, match="estimand"):
        protein_native_intervals(model, adata, indices=idx, n_draws=5, estimand="bad")
    with pytest.raises(ValueError, match="estimand"):
        _native_count_draws(model.module, tensors, 2, gen, estimand="bad")


def test_export_pseudobulk_includes_protein_background(trained_ambient_isotype):
    model, adata = trained_ambient_isotype
    scvi.settings.seed = 0
    torch.manual_seed(0)
    pb = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, n_draws=3)
    scvi.settings.seed = 0
    torch.manual_seed(0)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=3, impute_unmeasured=False)
    bg_cells = decomp["ambient"] + decomp["nonspecific"]

    for grp, obj in pb.items():
        assert "protein_background" in obj.obsm
        bg_df = obj.obsm["protein_background"]
        assert list(bg_df.columns) == list(obj.obsm["protein_native"].columns)
        for sid in bg_df.index:
            mask = (adata.obs["cell_type"].astype(str) == grp) & (adata.obs["donor"].astype(str) == str(sid))
            expected = bg_cells.loc[mask, bg_df.columns].sum(axis=0)
            pd.testing.assert_series_equal(
                bg_df.loc[sid], expected, check_names=False, check_dtype=False, rtol=1e-4, atol=1e-4
            )

    pb_md = model.export_pseudobulk(adata, cell_type_key="cell_type", min_cells=5, n_draws=3, as_mudata=True)
    for obj in pb_md.values():
        assert "background" in obj.mod["protein"].layers
        np.testing.assert_allclose(
            obj.mod["protein"].layers["background"],
            obj.mod["rna"].obsm["protein_background"].to_numpy(dtype=np.float32),
            rtol=1e-5,
            atol=1e-5,
        )
