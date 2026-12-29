"""Unit tests for v2.1 model fixes: RNA-only ambient fallback, masked global priors, and GP posterior."""

from __future__ import annotations

import numpy as np
import pytest
import scvi
import torch
from scvi import REGISTRY_KEYS

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq


def _make_batch_cohort():
    adata, _, empties = simulate_citeseq(seed=7, cells_per_donor=30, n_empty=600)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    return adata, profile


def test_bug1a_rna_only_cell_fallback_uses_empty_droplet_scale():
    """In batch mode, an RNA-only donor receives ambient burden exp(prior_loc + batch_log_scale), not exp(0)."""
    adata, profile = _make_batch_cohort()
    donors = sorted(adata.obs["donor"].astype(str).unique())
    rna_only_donor = donors[0]
    prot_cols = list(adata.obsm["protein"].columns)
    measured = {d: ([] if d == rna_only_donor else prot_cols) for d in donors}
    scvi.settings.seed = 0
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        measured_proteins_by_sample=measured,
    )
    expected_log_scale = float(model.module.batch_ambient_log_scale[0].item())
    assert expected_log_scale > 0.5  # empty droplets carry >> 1 UMI
    expected_total = float(np.exp(expected_log_scale))

    rna_mask = (model.adata.obs["donor"].astype(str) == rna_only_donor).to_numpy()
    rna_idx = np.flatnonzero(rna_mask)[:8]
    tensors = next(iter(model._make_data_loader(adata=model.adata, indices=rna_idx, batch_size=8)))
    inf_out = model.module.inference(**model.module._get_inference_input(tensors))
    np.testing.assert_allclose(inf_out["log_c"].detach().cpu().numpy(), expected_log_scale, rtol=1e-4)
    gen_out = model.module.generative(**model.module._get_generative_input(tensors, inf_out))
    amb_totals = gen_out["py_"]["ambient_mean"].sum(dim=-1).detach().cpu().numpy()
    np.testing.assert_allclose(amb_totals, expected_total, rtol=1e-4)


def test_bug2_masked_proteins_contribute_zero_efficiency_prior_and_n_obs_scaling():
    """RNA-only donors add zero efficiency prior gradient, and scale_global_priors_by_n_obs normalizes by N."""
    adata, profile = _make_batch_cohort()
    donors = sorted(adata.obs["donor"].astype(str).unique())
    rna_only_donor = donors[0]
    prot_cols = list(adata.obsm["protein"].columns)
    measured = {d: ([] if d == rna_only_donor else prot_cols) for d in donors}

    scvi.settings.seed = 0
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        measured_proteins_by_sample=measured,
    )
    rna_idx = np.flatnonzero((model.adata.obs["donor"].astype(str) == rna_only_donor).to_numpy())[:8]
    tensors = next(iter(model._make_data_loader(adata=model.adata, indices=rna_idx, batch_size=8)))
    inf_out = model.module.inference(**model.module._get_inference_input(tensors))
    gen_out = model.module.generative(**model.module._get_generative_input(tensors, inf_out))
    _, kl_local, _ = model.module._loss_with_mc_samples(tensors, inf_out, gen_out, pro_recons_weight=1.0, kl_weight=1.0)
    # RNA-only donor has zero measured proteins, so kl_div_back_pro must be identically 0.0
    np.testing.assert_allclose(kl_local["kl_div_back_pro"].detach().cpu().numpy(), 0.0, atol=1e-7)

    # Global prior scaling: _nonspecific_isotype_penalty scales by 1 / n_obs when enabled
    from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

    adata_s, profile_s = _make_batch_cohort()
    m_scaled = HDProVI(
        adata_s,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile_s,
        isotype_names=ISOTYPES,
    )
    adata_u, profile_u = _make_batch_cohort()
    tok = _LOADING_CHECKPOINT.set(True)
    try:
        m_unscaled = HDProVI(
            adata_u,
            sample_key="donor",
            protein_noise_model="ambient_isotype",
            ambient_profile=profile_u,
            isotype_names=ISOTYPES,
            scale_global_priors_by_n_obs=False,
        )
    finally:
        _LOADING_CHECKPOINT.reset(tok)
    with torch.no_grad():
        m_scaled.module.nuisance_eta.fill_(2.0)
        m_unscaled.module.nuisance_eta.fill_(2.0)
        m_scaled.module.nuisance_eta[:, m_scaled.module.isotype_index] = 0.0
        m_unscaled.module.nuisance_eta[:, m_unscaled.module.isotype_index] = 0.0
        m_scaled.module.nonspecific_isotype_reg = 1.0
        m_unscaled.module.nonspecific_isotype_reg = 1.0
    b_idx = torch.zeros(4, dtype=torch.long)
    p_scaled = m_scaled.module._nonspecific_isotype_penalty(b_idx)
    p_unscaled = m_unscaled.module._nonspecific_isotype_penalty(b_idx)
    n_obs_b0 = float(m_scaled.module.n_obs_per_batch[0].item())
    np.testing.assert_allclose(p_scaled.detach().numpy(), p_unscaled.detach().numpy() / n_obs_b0, rtol=1e-5)


def test_gamma_poisson_native_posterior_properties():
    """Gamma-Poisson native_posterior responds to observed counts, stays finite, and matches default API."""
    adata, profile = _make_batch_cohort()
    scvi.settings.seed = 0
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
    )
    model.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)
    d_gp = model.get_protein_noise_decomposition(n_draws=5)
    d_prior = model._protein_decomposition(model.adata, None, 5, 256, native_posterior_mode="prior_mean")
    assert set(d_prior) == set(d_gp)
    assert np.all(np.isfinite(d_gp["native_posterior"].to_numpy()))
    assert (d_gp["native_posterior"].to_numpy() >= 0.0).all()

    tensors = next(iter(model._make_data_loader(adata=model.adata, indices=np.arange(4), batch_size=4)))
    y_hi = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].clone()
    y_hi[:, 0] = 500.0
    y_lo = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].clone()
    y_lo[:, 0] = 0.0
    scvi.settings.seed = 0
    out_lo = model.module.protein_components(
        {**tensors, REGISTRY_KEYS.PROTEIN_EXP_KEY: y_lo},
        n_samples=1,
        native_posterior_mode="gamma_poisson",
        outlier_bg_prob=0.0,
    )
    scvi.settings.seed = 0
    out_hi = model.module.protein_components(
        {**tensors, REGISTRY_KEYS.PROTEIN_EXP_KEY: y_hi},
        n_samples=1,
        native_posterior_mode="gamma_poisson",
        outlier_bg_prob=0.0,
    )
    assert torch.all(out_hi["native_posterior"][:, 0] >= out_lo["native_posterior"][:, 0])

    with pytest.raises(ValueError, match="native_posterior_mode"):
        model.module.protein_components(tensors, native_posterior_mode="invalid")


def test_outlier_bg_prob_rejects_off_target_aggregates_while_keeping_on_target():
    """Mixing a heavy-tailed aggregate term into background suppresses off-target spikes but keeps on-target calls."""
    from hdprovi.module._hdprovae import HDProVAE

    y = torch.tensor([80.0, 80.0])
    mu_bg = torch.tensor([1.0, 1.0])
    mu_fg = torch.tensor([80.0, 80.0])
    theta = torch.tensor([5.0, 5.0])
    pi_bg = torch.tensor([0.999, 0.10])  # off-target (p_fg=0.001), on-target (p_fg=0.90)

    p_std = HDProVAE._bayes_posterior_positivity(y, mu_bg, mu_fg, pi_bg, theta, outlier_bg_prob=0.0)
    p_rob = HDProVAE._bayes_posterior_positivity(y, mu_bg, mu_fg, pi_bg, theta, outlier_bg_prob=0.005)
    assert float(p_std[0]) > 0.99
    assert float(p_rob[0]) < 0.50
    assert float(p_rob[1]) > 0.99

    with pytest.raises(ValueError, match="outlier_bg_prob"):
        HDProVAE._bayes_posterior_positivity(y, mu_bg, mu_fg, pi_bg, theta, outlier_bg_prob=0.6)
