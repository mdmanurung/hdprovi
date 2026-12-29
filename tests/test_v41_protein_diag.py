"""Tests for v4.1 core inference, protein noise, conformal intervals, and diagnostics upgrades."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import scvi
import torch

import hdprovi
from hdprovi import HDProVI, calibrate_protein_intervals, protein_native_intervals
from hdprovi.diagnostics import (
    check_ambient_isotype_calibration,
    check_donor_ppc,
    check_latent_disentanglement,
    run_diagnostics,
)
from hdprovi.diagnostics._latent import _knn_label_entropy
from hdprovi.preprocessing import estimate_adt_ambient, estimate_rna_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq


def _make_sim_model(
    *,
    seed: int = 0,
    cells_per_donor: int = 30,
    protein_noise_model: str = "ambient_isotype",
    n_latent: int = 8,
    n_latent_u: int = 4,
    with_rna_ambient: bool = False,
    with_unstained: bool = False,
    train_epochs: int = 0,
    panel_key: str | None = None,
    measured_proteins_by_sample: dict[str, list[str]] | None = None,
):
    adata, _, empties = simulate_citeseq(seed=seed, cells_per_donor=cells_per_donor, n_empty=400)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    if with_unstained:
        unst = np.zeros(adata.n_obs, dtype=bool)
        unst[:20] = True
        adata.obs["is_unstained"] = unst
    if panel_key is not None:
        adata.obs[panel_key] = np.where(np.arange(adata.n_obs) % 2 == 0, "p0", "p1")
        prot = adata.obsm["protein"].copy()
        prot.loc[adata.obs[panel_key] == "p1", prot.columns[0]] = 0.0
        adata.obsm["protein"] = prot

    rna_profile = None
    if with_rna_ambient:
        rng = np.random.default_rng(seed + 11)
        n_genes = adata.n_vars
        emp_x = rng.poisson(0.15, size=(300, n_genes)).astype(np.float64)
        cell_x = np.asarray(adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X, dtype=np.float64)
        raw_x = np.vstack([cell_x, emp_x])
        raw_bcs = list(adata.obs_names) + [f"emp_{i}" for i in range(300)]
        rna_profile = estimate_rna_ambient(
            raw_x,
            raw_bcs,
            adata.obs_names,
            adata.var_names,
            min_empty_counts=1,
            max_empty_counts=1000,
        )

    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein",
        sample_key="donor",
        batch_key="batch",
        panel_key=panel_key,
        unstained_key="is_unstained" if with_unstained else None,
    )
    kwargs = {}
    if protein_noise_model != "totalvi":
        kwargs["ambient_profile"] = profile
    if protein_noise_model == "ambient_isotype":
        kwargs["isotype_names"] = ISOTYPES
    if rna_profile is not None:
        kwargs["rna_ambient_profile"] = rna_profile
    if measured_proteins_by_sample is not None:
        kwargs["measured_proteins_by_sample"] = measured_proteins_by_sample

    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = HDProVI(
            adata,
            sample_key="donor",
            n_latent=n_latent,
            n_latent_u=n_latent_u,
            protein_noise_model=protein_noise_model,
            **kwargs,
        )
    if train_epochs > 0:
        model.train(max_epochs=train_epochs, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    else:
        model.is_trained_ = True
    return model, adata, profile, rna_profile


# ---------------------------------------------------------------------------
# 1. Dead-encoder skip, RNA-decoder skip, _panel_protein_mask, autotune u
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["ambient_isotype", "ambient", "totalvi"])
def test_eval_skips_dead_encoder_preserves_state_dict_and_priors(mode, monkeypatch):
    model, adata, _, _ = _make_sim_model(protein_noise_model=mode)
    # Dead encoder has requires_grad=False when use_observed_lib_size=True, without removing keys from state_dict.
    assert model.module.use_observed_lib_size is True
    assert all(not p.requires_grad for p in model.module.encoder.parameters())
    assert any(k.startswith("encoder.") for k in model.module.state_dict())

    # Capture reference u/z before monkeypatching encoder.
    u_ref = model.get_latent_representation(adata, give_z=False)
    z_ref = model.get_latent_representation(adata, give_z=True)

    def _boom(*args, **kwargs):
        raise AssertionError("Dead TOTALVAE.encoder should not run in eval() when use_observed_lib_size=True.")

    monkeypatch.setattr(model.module.encoder, "forward", _boom)

    u_got = model.get_latent_representation(adata, give_z=False)
    z_got = model.get_latent_representation(adata, give_z=True)
    np.testing.assert_array_equal(u_got, u_ref)
    np.testing.assert_array_equal(z_got, z_ref)

    decomp = model.get_protein_noise_decomposition(adata, n_draws=3)
    assert np.isfinite(decomp["native"].to_numpy()).all()
    bg = model.get_protein_background_mean(adata, n_draws=3)
    assert np.isfinite(bg).all()
    elbo = float(model.get_elbo(adata))
    assert np.isfinite(elbo)

    # Check back_mean_prior preserved for non-ambient_isotype with n_samples=1 and n_samples=3.
    model.module.eval()
    dl = model._make_data_loader(adata=adata, batch_size=16)
    tensors = next(iter(dl))
    for ns in (1, 3):
        inf_out = model.module.inference(**model.module._get_inference_input(tensors), n_samples=ns)
        if mode == "ambient_isotype":
            assert inf_out["back_mean_prior"] is None
        else:
            assert inf_out["back_mean_prior"] is not None
        expected_shape = (16, 1) if ns == 1 else (ns, 16, 1)
        assert tuple(inf_out["library_gene"].shape) == expected_shape


@pytest.mark.parametrize("mode", ["ambient_isotype", "ambient", "totalvi"])
@pytest.mark.parametrize("with_rna_ambient", [False, True])
def test_protein_components_skips_rna_decoder_with_zero_diff(mode, with_rna_ambient, monkeypatch):
    model, adata, _, _ = _make_sim_model(protein_noise_model=mode, with_rna_ambient=with_rna_ambient)
    model.module.eval()
    dl = model._make_data_loader(adata=adata, batch_size=32)
    tensors = next(iter(dl))

    # Full forward (with RNA decoder active) vs protein_components (skip_rna_decoder=True).
    torch.manual_seed(123)
    inf_out = model.module.inference(**model.module._get_inference_input(tensors), n_samples=4)
    gen_full = model.module.generative(**model.module._get_generative_input(tensors, inf_out))
    ref = model.module._protein_components_from_generative(tensors, gen_full, n_samples=4)

    def _no_rna(*args, **kwargs):
        raise AssertionError("RNA decoder should be skipped during protein-only calls.")

    monkeypatch.setattr(model.module.decoder.px_decoder, "forward", _no_rna)
    monkeypatch.setattr(model.module.decoder.px_scale_decoder, "forward", _no_rna)

    torch.manual_seed(123)
    got = model.module.protein_components(tensors, n_samples=4)
    for key in ref:
        torch.testing.assert_close(got[key], ref[key], rtol=0.0, atol=0.0, equal_nan=True)

    # High-level protein-only methods also avoid touching the RNA decoder.
    decomp = model.get_protein_noise_decomposition(adata, n_draws=3)
    assert np.isfinite(decomp["native"].to_numpy()).all()
    bg = model.get_protein_background_mean(adata, n_draws=3)
    assert np.isfinite(bg).all()
    ivs = protein_native_intervals(model, adata, n_draws=3)
    assert np.isfinite(ivs["q0.5"].to_numpy()).all()


def test_panel_protein_mask_buffer_is_on_device_and_masks_encoder_and_loss():
    model, adata, _, _ = _make_sim_model(protein_noise_model="totalvi", panel_key="panel_col")
    mod = model.module
    assert mod._panel_protein_mask is not None
    assert mod._panel_protein_mask.dtype == torch.bool
    assert "_panel_protein_mask" not in mod.state_dict()
    assert mod._panel_protein_mask.shape[1] == mod.n_input_proteins

    # Perturbing unmeasured protein 0 in panel p1 must NOT change latent u or loss.
    p1_rows = (adata.obs["panel_col"] == "p1").to_numpy()
    u_before = model.get_latent_representation(adata, give_z=False)
    dl = model._make_data_loader(adata=adata, batch_size=adata.n_obs)
    tensors = next(iter(dl))
    mod.eval()
    torch.manual_seed(7)
    _, _, loss_before = mod.forward(tensors)

    adata_pert = adata.copy()
    prot_pert = adata_pert.obsm["protein"].copy()
    prot_pert.loc[p1_rows, prot_pert.columns[0]] = 9999.0
    adata_pert.obsm["protein"] = prot_pert
    # Transfer without re-registering so panel_protein_mask stays the trained one.
    u_after = model.get_latent_representation(adata_pert, give_z=False)
    np.testing.assert_allclose(u_after, u_before, rtol=0.0, atol=1e-6)

    tensors_pert = {k: v.clone() for k, v in tensors.items()}
    p1_code = int(list(model.adata_manager.get_state_registry("panel").categorical_mapping).index("p1"))
    is_p1 = tensors_pert["panel"].reshape(-1) == p1_code
    tensors_pert[scvi.REGISTRY_KEYS.PROTEIN_EXP_KEY][is_p1, 0] = 9999.0
    torch.manual_seed(7)
    _, _, loss_after = mod.forward(tensors_pert)
    torch.testing.assert_close(loss_after.loss, loss_before.loss, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("mode", ["ambient_isotype", "totalvi"])
def test_autotune_payload_emits_u_and_forwards_rna_ambient_and_warns_asha(mode, monkeypatch):
    model, adata, _, rna_prof = _make_sim_model(
        protein_noise_model=mode, n_latent=8, n_latent_u=4, with_rna_ambient=True
    )
    mod = model.module
    mod.extra_payload_autotune = True
    if mode == "totalvi":
        # Exercise the super().loss() branch as well as the custom loss branch.
        mod.rna_ambient = False
        mod.efficiency_prior_mode = "independent"
        mod.scale_global_priors_by_n_obs = False
    dl = model._make_data_loader(adata=adata, batch_size=32)
    tensors = next(iter(dl))
    inf_out, _, loss_out = mod.forward(tensors)
    assert "z" in loss_out.extra_metrics
    assert loss_out.extra_metrics["z"].shape == (32, 4)
    assert torch.equal(loss_out.extra_metrics["z"], inf_out["u"])

    # Test run_autotune wrapper forwarding rna_ambient_profile + ASHA grace_period warning.
    seen: dict = {}

    def _fake_run(model_cls, data, metrics, mode_arg, search_space, num_samples, **kwargs):
        seen.update(search_space=search_space, kwargs=kwargs)
        return "ok"

    import sys
    import types

    fake_scvi_autotune = types.SimpleNamespace(run_autotune=_fake_run)
    monkeypatch.setitem(sys.modules, "scvi.autotune", fake_scvi_autotune)
    monkeypatch.setattr(scvi, "autotune", fake_scvi_autotune, raising=False)

    with pytest.warns(UserWarning, match="grace_period"):
        out = hdprovi.run_autotune(
            adata,
            metrics="elbo_validation",
            mode="min",
            search_space={"model_params": {"n_latent": [4, 8]}},
            num_samples=2,
            rna_ambient_profile=rna_prof,
        )
    assert out == "ok"
    assert seen["search_space"]["model_params"]["rna_ambient_profile"] is rna_prof

    # No ASHA warning when scheduler="fifo" or grace_period >= kl_warmup.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hdprovi.run_autotune(
            adata,
            metrics="elbo_validation",
            mode="min",
            search_space={"model_params": {}, "train_params": {"max_epochs": 60}},
            num_samples=1,
            scheduler="asha",
            scheduler_kwargs={"grace_period": 40},
        )
        hdprovi.run_autotune(
            adata,
            metrics="elbo_validation",
            mode="min",
            search_space={"model_params": {}},
            num_samples=1,
            scheduler="fifo",
        )
    assert not any("grace_period" in str(w.message) for w in caught)


# ---------------------------------------------------------------------------
# 2. Masked-batch hierarchical efficiency centering (P2)
# ---------------------------------------------------------------------------


def test_masked_batch_efficiency_centering_2batch_cite_plus_rna_only_and_partial_panel():
    # 2-batch cohort: batch 0 = first half of donors (CITE-seq), batch 1 = second half (RNA-only).
    adata, _, empties = simulate_citeseq(seed=2, cells_per_donor=30, n_empty=400)
    prots = list(adata.obsm["protein"].columns)
    donors = sorted(adata.obs["donor"].astype(str).unique())
    half = len(donors) // 2
    adata.obs["batch"] = pd.Categorical(np.where(adata.obs["donor"].astype(str).isin(donors[:half]), "b0", "b1"))
    measured_2b = {d: (prots if i < half else []) for i, d in enumerate(donors)}
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        measured_proteins_by_sample=measured_2b,
        n_latent=6,
        n_latent_u=4,
    )
    mod = model.module
    assert mod._all_batch_proteins_measured is False
    assert mod.n_obs_per_batch_protein is not None
    assert float(mod.n_obs_per_batch_protein[1].sum().item()) == 0.0
    assert float(mod.n_obs_per_batch_protein[0].min().item()) == float(half * 30)

    # Perturb raw log_per_batch_efficiency arbitrarily -> |M_p| == 1 forces log e_{pb} == 0 everywhere!
    with torch.no_grad():
        mod.log_per_batch_efficiency[:, 0].fill_(1.2)
        mod.log_per_batch_efficiency[:, 1].fill_(-1.2)
    eff_log = mod._effective_log_per_batch_efficiency()
    torch.testing.assert_close(eff_log, torch.zeros_like(eff_log), rtol=0.0, atol=0.0)

    # Now test 3-batch cohort: b0, b1 CITE-seq (b1 missing first 2 proteins), b2 RNA-only.
    adata3, _, _ = simulate_citeseq(seed=3, cells_per_donor=25, n_empty=400)
    donors3 = sorted(adata3.obs["donor"].astype(str).unique())
    batch_map = {d: ("b0" if i < 3 else ("b1" if i < 6 else "b2")) for i, d in enumerate(donors3)}
    adata3.obs["batch"] = pd.Categorical(adata3.obs["donor"].astype(str).map(batch_map))
    prots3 = list(adata3.obsm["protein"].columns)
    measured_3b = {
        d: (prots3 if batch_map[d] == "b0" else (prots3[2:] if batch_map[d] == "b1" else [])) for d in donors3
    }
    HDProVI.setup_anndata(adata3, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model3 = HDProVI(
        adata3,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        measured_proteins_by_sample=measured_3b,
        n_latent=6,
        n_latent_u=4,
    )
    mod3 = model3.module
    with torch.no_grad():
        torch.manual_seed(0)
        mod3.log_per_batch_efficiency.normal_(0.0, 1.0)
    eff3 = mod3._effective_log_per_batch_efficiency()
    # Proteins 0, 1 measured ONLY in b0 -> |M_p| == 1 -> identically 0 across all batches.
    torch.testing.assert_close(eff3[:2, :], torch.zeros_like(eff3[:2, :]), rtol=0.0, atol=0.0)
    # Proteins 2..P measured in {b0, b1} only -> zero-sum over {b0, b1}, zero on unmeasured b2.
    torch.testing.assert_close(eff3[2:, 2], torch.zeros_like(eff3[2:, 2]), rtol=0.0, atol=0.0)
    assert float((eff3[2:, 0] + eff3[2:, 1]).abs().max().item()) < 1e-6

    # Changing unmeasured b2 raw efficiency must not shift measured b0/b1 effective efficiencies.
    eff3_before = eff3.clone()
    with torch.no_grad():
        mod3.log_per_batch_efficiency[:, 2].add_(5.0)
    eff3_after = mod3._effective_log_per_batch_efficiency()
    torch.testing.assert_close(eff3_after, eff3_before, rtol=0.0, atol=0.0)

    # Full-panel model retains exact fast path (_all_batch_proteins_measured is True, n_obs_per_batch_protein is None).
    model_full, _, _, _ = _make_sim_model(protein_noise_model="ambient_isotype")
    assert model_full.module._all_batch_proteins_measured is True
    assert model_full.module.n_obs_per_batch_protein is None


def test_masked_batch_prior_scales_by_measured_cell_counts():
    # Mixed batch b0 has 60 CITE cells (d0, d1) + 60 RNA-only cells (d2, d3); b1 has 120 CITE cells (d4..d7).
    adata, _, empties = simulate_citeseq(seed=4, cells_per_donor=30, n_empty=400)
    donors = sorted(adata.obs["donor"].astype(str).unique())
    half = len(donors) // 2
    prots = list(adata.obsm["protein"].columns)
    adata.obs["batch"] = pd.Categorical(np.where(adata.obs["donor"].astype(str).isin(donors[:half]), "b0", "b1"))
    measured = {d: ([] if half // 2 <= i < half else prots) for i, d in enumerate(donors)}
    n_b0_meas = float((half // 2) * 30)
    n_b1_meas = float((len(donors) - half) * 30)
    n_tot_meas = n_b0_meas + n_b1_meas
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        measured_proteins_by_sample=measured,
        n_latent=6,
        n_latent_u=4,
    )
    mod = model.module
    assert mod._all_batch_proteins_measured is False
    assert float(mod.n_obs_per_batch_protein[0, 0].item()) == n_b0_meas
    assert float(mod.n_obs_per_batch_protein[1, 0].item()) == n_b1_meas

    with torch.no_grad():
        mod.background_mixing_reg = 0.0
        mod.nonspecific_isotype_reg = 0.0
        mod.log_per_batch_efficiency[:, 0].fill_(0.6)
        mod.log_per_batch_efficiency[:, 1].fill_(0.2)

    # Pick one CITE cell in b0 and one CITE cell in b1 and verify exact analytical prior weight.
    idx_b0 = int(np.flatnonzero(adata.obs["donor"].astype(str).to_numpy() == donors[0])[0])
    idx_b1 = int(np.flatnonzero(adata.obs["donor"].astype(str).to_numpy() == donors[half])[0])
    tensors = next(iter(model._make_data_loader(adata=adata, indices=[idx_b0, idx_b1], batch_size=2)))
    inf_out = mod.inference(**mod._get_inference_input(tensors))
    gen_out = mod.generative(**mod._get_generative_input(tensors, inf_out))
    _, kl_local, _ = mod._loss_with_mc_samples(tensors, inf_out, gen_out, pro_recons_weight=1.0, kl_weight=1.0)
    nkl = mod._nuisance_kl(inf_out, batch_index=tensors["batch"])
    got = (kl_local["kl_div_back_pro"] - nkl).detach().numpy()

    import math

    sigma_w = 0.5
    mu_e = 0.4
    mu_var = 1.0 + (sigma_w**2) / 2.0
    dev = 0.5 * (0.2 / sigma_w) ** 2 + math.log(sigma_w * math.sqrt(2.0 * math.pi))
    mean_t = 0.5 * (mu_e**2) / mu_var + 0.5 * math.log(2.0 * math.pi * mu_var)
    n_p = len(prots)
    exp_b0 = n_p * (dev / n_b0_meas + mean_t / n_tot_meas)
    exp_b1 = n_p * (dev / n_b1_meas + mean_t / n_tot_meas)
    np.testing.assert_allclose(got, [exp_b0, exp_b1], rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Protein background getter efficiency + vectorization + single-pass quantiles (P4)
# ---------------------------------------------------------------------------


def test_protein_background_mean_uses_efficiency_and_masks_unmeasured():
    adata, _, empties = simulate_citeseq(seed=5, cells_per_donor=30, n_empty=400)
    donors = sorted(adata.obs["donor"].astype(str).unique())
    prots = list(adata.obsm["protein"].columns)
    measured = {d: ([] if d == donors[-1] else prots) for d in donors}
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="donor",
        protein_noise_model="ambient_isotype",
        ambient_profile=profile,
        isotype_names=ISOTYPES,
        measured_proteins_by_sample=measured,
        n_latent=6,
        n_latent_u=4,
    )
    model.is_trained_ = True
    with torch.no_grad():
        model.module.log_per_batch_efficiency[:, 0].fill_(0.7)
        model.module.log_per_batch_efficiency[:, 1].fill_(-0.7)

    scvi.settings.seed = 42
    bg = model.get_protein_background_mean(adata, batch_size=64, n_draws=10)
    scvi.settings.seed = 42
    decomp = model.get_protein_noise_decomposition(adata, batch_size=64, n_draws=10, drop_isotypes=False)
    expected = (decomp["ambient"] + decomp["nonspecific"]).to_numpy(dtype=np.float64)

    rna_only = (adata.obs["donor"].astype(str) == donors[-1]).to_numpy()
    assert np.isnan(bg[rna_only]).all()
    assert np.isfinite(bg[~rna_only]).all()
    np.testing.assert_allclose(bg[~rna_only], expected[~rna_only], rtol=1e-5, atol=1e-5)


def test_decomposition_with_quantiles_runs_single_forward_pass(monkeypatch):
    model, adata, _, _ = _make_sim_model(protein_noise_model="ambient_isotype")
    calls = 0
    orig_inf = model.module.inference

    def _counting_inf(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_inf(*args, **kwargs)

    monkeypatch.setattr(model.module, "inference", _counting_inf)
    with pytest.warns(UserWarning, match="noisy interval tails"):
        out = model.get_protein_noise_decomposition(
            adata,
            batch_size=adata.n_obs,
            n_draws=15,
            quantiles=(0.05, 0.5, 0.95),
            random_state=3,
        )
    assert calls == 1
    assert out["native_count_q0.05"].attrs.get("estimand") == "count"
    assert (out["native_count_q0.05"].to_numpy() <= out["native_count_q0.5"].to_numpy()).all()
    assert (out["native_count_q0.5"].to_numpy() <= out["native_count_q0.95"].to_numpy()).all()
    raw = adata.obsm["protein"][out["native"].columns].to_numpy(dtype=float)
    assert (out["native_count_q0.95"].to_numpy() <= raw + 1e-6).all()


# ---------------------------------------------------------------------------
# 4. Per-protein split-conformal calibration + [0, y] cap (P5)
# ---------------------------------------------------------------------------


def test_per_protein_split_conformal_calibration_and_observed_cap():
    rng = np.random.default_rng(0)
    n_ctrl = 40
    n_eval = 20
    cells = [f"c{i}" for i in range(n_ctrl + n_eval)]
    prots = ["Cal_0", "Cal_1", "CD18", "HLA_ABC"]
    lo = pd.DataFrame(0.0, index=cells, columns=prots)
    hi = pd.DataFrame(4.0, index=cells, columns=prots)
    # Pan-positive biased proteins requiring offsets > 20 (32 and 29).
    lo.loc[cells[:n_ctrl], "CD18"] = 32.0
    lo.loc[cells[:n_ctrl], "HLA_ABC"] = 29.0
    hi.loc[:, "CD18"] = 40.0
    hi.loc[:, "HLA_ABC"] = 35.0

    obs = pd.DataFrame(rng.integers(5, 80, size=(len(cells), len(prots))), index=cells, columns=prots)
    # Force y=0 on some cells so [0, y] cap produces exact [0, 0].
    obs.iloc[0, :] = 0
    obs.iloc[n_ctrl, :] = 0
    lo.iloc[0, :] = 0.0
    hi.iloc[0, :] = 0.0
    lo.iloc[n_ctrl, :] = 0.0
    hi.iloc[n_ctrl, :] = 0.0

    controls = cells[:n_ctrl]
    intervals = {"q0.025": lo, "q0.975": hi}

    # Default per_protein=True leaves max_offset=None (unbounded) -> CD18=32, HLA_ABC=29, calibrated prots=0.
    res = calibrate_protein_intervals(intervals, controls, target=0.95, per_protein=True, observed_counts=obs)
    assert isinstance(res["offset"], pd.Series)
    assert int(res["offset"]["Cal_0"]) == 0
    assert int(res["offset"]["Cal_1"]) == 0
    assert int(res["offset"]["CD18"]) == 32
    assert int(res["offset"]["HLA_ABC"]) == 29
    assert (res["proteins"]["status"] == "calibrated").all()
    assert (res["upper"].to_numpy() <= obs.to_numpy()).all()
    assert (res["lower"].to_numpy() >= 0.0).all()
    assert (res["lower"].to_numpy() <= res["upper"].to_numpy()).all()
    # Zero observed counts must remain exact [0, 0] after clamping.
    assert (res["upper"].iloc[0] == 0.0).all()
    assert (res["upper"].iloc[n_ctrl] == 0.0).all()

    # Explicit max_offset=20 caps CD18/HLA_ABC as uncalibrated with pd.NA offset.
    res_capped = calibrate_protein_intervals(intervals, controls, target=0.95, per_protein=True, max_offset=20)
    assert pd.isna(res_capped["offset"]["CD18"])
    assert pd.isna(res_capped["offset"]["HLA_ABC"])
    assert res_capped["proteins"].loc["CD18", "status"] == "uncalibrated"
    assert res_capped["proteins"].loc["Cal_0", "status"] == "calibrated"

    # Rate intervals remain rejected even with per_protein=True.
    rate_lo = lo.copy()
    rate_lo.attrs["estimand"] = "rate"
    with pytest.raises(ValueError, match="estimand='count'"):
        calibrate_protein_intervals({"q0.025": rate_lo, "q0.975": hi}, controls, per_protein=True)


# ---------------------------------------------------------------------------
# 5. Vectorized diagnostics + single-pass run_diagnostics + unstained filter (P6)
# ---------------------------------------------------------------------------


def test_vectorized_knn_entropy_gate_proteins_and_donor_ppc_exact_parity():
    from sklearn.neighbors import NearestNeighbors

    rng = np.random.default_rng(7)
    feats = rng.normal(size=(300, 10))
    labels = rng.integers(0, 6, size=300)

    # Brute-force reference for _knn_label_entropy.
    k = 15
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(feats)
    idx = nn.kneighbors(feats, return_distance=False)[:, 1:]
    ent = []
    for i in range(len(feats)):
        _, cnts = np.unique(labels[idx[i]], return_counts=True)
        p = cnts / cnts.sum()
        ent.append(-float(np.sum(p * np.log(p))))
    ref_entropy = float(np.mean(ent) / np.log(6))
    got_entropy = _knn_label_entropy(feats, labels, k=k)
    assert abs(got_entropy - ref_entropy) < 1e-12

    # gate_proteins nullable BooleanArray parity with unmeasured NaNs.
    model, adata, _, _ = _make_sim_model(protein_noise_model="ambient_isotype")
    gates = model.gate_proteins(adata, n_draws=3)
    assert all(str(dt) == "boolean" for dt in gates.dtypes)

    # check_donor_ppc matches brute-force stratum averages cleanly.
    decomp = model.get_protein_noise_decomposition(adata, n_draws=3)
    rep = check_donor_ppc(model, adata, group_key="cell_type", decomp=decomp, min_cells=2)
    ppc = rep.tables["donor_ppc"]
    assert len(ppc) > 0
    raw = adata.obsm["protein"]
    row0 = ppc.iloc[0]
    donor_s, ct_s = row0["stratum"].split("::")
    mask = (adata.obs["donor"].astype(str) == donor_s) & (adata.obs["cell_type"].astype(str) == ct_s)
    prot = row0["protein"]
    assert row0["n_cells"] == int(mask.sum())
    assert row0["observed_mean"] == pytest.approx(
        float(raw.loc[mask, prot].to_numpy(dtype=np.float64).mean()), abs=1e-12
    )
    assert row0["predicted_mean"] == pytest.approx(
        float(decomp["observed"].loc[mask, prot].to_numpy(dtype=np.float64).mean()), abs=1e-12
    )

    # check_latent_disentanglement runs silhouette cleanly.
    lat_rep = check_latent_disentanglement(model, adata, cell_type_key="cell_type")
    assert np.isfinite(lat_rep.metrics["cell_type_silhouette_u"])
    assert np.isfinite(lat_rep.metrics["knn_sample_entropy_u"])


def test_run_diagnostics_single_decomposition_pass_and_unstained_filter(monkeypatch):
    model, adata, _, _ = _make_sim_model(protein_noise_model="ambient_isotype", with_unstained=True)
    # 1. Verify run_diagnostics calls _protein_decomposition exactly ONCE (no second pass for isotypes).
    decomp_calls = 0
    orig_decomp = model._protein_decomposition

    def _spy_decomp(*args, **kwargs):
        nonlocal decomp_calls
        decomp_calls += 1
        return orig_decomp(*args, **kwargs)

    monkeypatch.setattr(model, "_protein_decomposition", _spy_decomp)
    report = run_diagnostics(model, adata, cell_type_key="cell_type", n_draws=3, include_ppc=True)
    assert decomp_calls == 1
    assert "max_isotype_native_mean" in report.metrics
    assert report.metrics["max_isotype_native_mean"] < 1e-6

    # 2. Verify check_ambient_isotype_calibration excludes unstained_mask cells identically.
    full_decomp = model.get_protein_noise_decomposition(adata, n_draws=3, drop_isotypes=False)
    # Inflate ambient/raw on unstained cells to make any unstained leak obvious.
    stained = ~adata.obs["is_unstained"].to_numpy(dtype=bool)
    inflated = {k: v.copy() for k, v in full_decomp.items()}
    inflated["ambient"].loc[~stained] = 5000.0
    inflated["observed"].loc[~stained] = 5000.0
    inflated["native"].loc[~stained] = 0.0

    cal_full = check_ambient_isotype_calibration(model, adata, decomp=inflated)
    # Build stained-only subset with identical decomposition slice -> metrics must match to 0.0.
    adata_stained = adata[stained].copy()
    stained_decomp = {k: v.loc[stained].copy() for k, v in inflated.items()}
    cal_stained = check_ambient_isotype_calibration(model, adata_stained, decomp=stained_decomp)

    assert cal_full.metrics["median_ambient_fraction"] == pytest.approx(
        cal_stained.metrics["median_ambient_fraction"], abs=1e-12
    )
    assert cal_full.metrics["ambient_profile_spearman"] == pytest.approx(
        cal_stained.metrics["ambient_profile_spearman"], abs=1e-12
    )
    pd.testing.assert_frame_equal(
        cal_full.tables["ambient_calibration"],
        cal_stained.tables["ambient_calibration"],
        atol=1e-12,
        rtol=0.0,
    )
