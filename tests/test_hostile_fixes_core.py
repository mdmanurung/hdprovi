"""Regression tests for Batch 1 hostile-review fixes (Core VAE, Components, TrainingPlan, DeviceData)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from scvi import REGISTRY_KEYS
from scvi.module.base import LossOutput

from hdprovi import HDProVAE, HDProVI
from hdprovi.model._devicedata import DataSplitter, _device_tensors, _DeviceTorchDataset
from hdprovi.model._trainingplan import HDProVITrainingPlan, _record_loss_output_streams
from hdprovi.module._components import (
    AmbientNuisanceEncoder,
    AttentionBlock,
    ConditionalNormalization,
    EncoderUZ,
    _append_covariates,
    build_u_prior,
    init_u_prior,
    kl_u,
)
from tests._simulate_adt import simulate_citeseq

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _small_module(*, n_genes=16, n_prots=6, n_sample=3, n_batch=2, **kwargs) -> HDProVAE:
    torch.manual_seed(0)
    return HDProVAE(
        n_input_genes=n_genes,
        n_input_proteins=n_prots,
        n_sample=n_sample,
        n_batch=n_batch,
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        **kwargs,
    )


def _dummy_tensors(n_cells=8, n_genes=16, n_prots=6, n_sample=3, n_batch=2, *, y_dtype=torch.float32):
    torch.manual_seed(1)
    return {
        REGISTRY_KEYS.X_KEY: torch.randint(0, 10, (n_cells, n_genes), dtype=torch.float32),
        REGISTRY_KEYS.PROTEIN_EXP_KEY: torch.randint(0, 20, (n_cells, n_prots)).to(y_dtype),
        REGISTRY_KEYS.BATCH_KEY: torch.arange(n_cells, dtype=torch.int64).remainder(n_batch).unsqueeze(-1),
        REGISTRY_KEYS.LABELS_KEY: torch.zeros((n_cells, 1), dtype=torch.int64),
        REGISTRY_KEYS.SAMPLE_KEY: torch.arange(n_cells, dtype=torch.int64).remainder(n_sample).unsqueeze(-1),
    }


# ---------------------------------------------------------------------------
# P0-1: EncoderUZ stop_gradients keeps z_base connected when n_latent_u != n_latent
# ---------------------------------------------------------------------------


def test_p0_1_encoder_uz_stop_gradients_keeps_z_base_connected():
    torch.manual_seed(0)
    enc = EncoderUZ(n_latent=8, n_sample=3, n_latent_u=4, stop_gradients=True)
    u = torch.randn(5, 4, requires_grad=True)
    s = torch.tensor([0, 1, 2, 0, 1])

    z_base, eps, _ = enc(u, s)
    # z_base must propagate gradients to u even when stop_gradients=True and n_latent_u != n_latent
    z_base.sum().backward(retain_graph=True)
    assert u.grad is not None and float(u.grad.abs().sum().item()) > 0.0

    # eps must remain detached from u under stop_gradients=True
    u.grad = None
    eps.sum().backward()
    assert u.grad is None or float(u.grad.abs().sum().item()) == 0.0

    # AttentionBlock docstring accurately describes stop_gradients_mlp
    assert "query_proj" in (AttentionBlock.__doc__ or "")


# ---------------------------------------------------------------------------
# P0-2: Draw-matched foreground-to-native fraction in gamma_poisson for totalvi & ambient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["totalvi", "ambient"])
def test_p0_2_gamma_poisson_draw_matched_fraction_prevents_blowup(mode):
    mod = _small_module()
    if mode == "ambient":
        prof = np.ones((1, 6), dtype=np.float32) / 6.0
        mod.configure_protein_noise("ambient", ambient_profile=prof)
    tensors = _dummy_tensors(n_cells=4)
    y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY]
    # Construct an extreme lower-tail stochastic draw (rate_back=0.05, rate_fore=0.15)
    # while deterministic LogNormal mean back_alpha=2, back_beta=3 => native_mean ~ 1000 >> rate_fore.
    py_ = {
        "back_alpha": torch.full((4, 6), 2.0),
        "back_beta": torch.full((4, 6), 3.0),
        "fore_scale": torch.full((4, 6), 3.0),
        "mixing": torch.full((4, 6), -2.0),
        "r": torch.full((6,), 10.0),
        "rate_back": torch.full((4, 6), 0.05),
        "rate_fore": torch.full((4, 6), 0.15),
    }
    if mode == "ambient":
        py_["ambient_mean"] = torch.full((4, 6), 0.01)
        py_["nonspecific_mean"] = torch.full((4, 6), 500.0)
        py_["native_mean"] = torch.full((4, 6), 1000.0)
    gen_out = {"py_": py_, "per_batch_efficiency": torch.ones((4, 6))}
    res = mod._protein_components_from_generative(
        tensors, gen_out, n_samples=1, native_posterior_mode="gamma_poisson", outlier_bg_prob=0.0
    )
    # Under draw-matched fraction (0.15 - 0.05) / 0.15 = 2/3 <= 1, native_posterior must NOT blow up >> y.
    expected_frac = (0.15 - 0.05) / 0.15
    mu_fg = 0.15
    theta = 10.0
    post_fg_rate = (theta + y) / (theta / mu_fg + 1.0)
    expected = torch.nan_to_num(res["positive_probability"], nan=0.0) * expected_frac * post_fg_rate
    torch.testing.assert_close(res["native_posterior"], expected, rtol=1e-5, atol=1e-5)
    assert torch.all(res["native_posterior"] <= post_fg_rate + 1e-6)


# ---------------------------------------------------------------------------
# P0-3: rna_ambient + use_size_factor_key count-scale mixture
# ---------------------------------------------------------------------------


def test_p0_3_rna_ambient_with_size_factor_key_uses_count_scale_mixture():
    mod = _small_module(use_size_factor_key=True)
    prof = np.ones((2, 16), dtype=np.float32) / 16.0
    mod.configure_rna_ambient(
        profile=prof,
        log_total=np.array([1.0, 1.5], dtype=np.float32),
        log_lib_med=np.array([4.0, 4.0], dtype=np.float32),
    )
    mod.eval()
    tensors = _dummy_tensors(n_cells=4)
    size_factor = torch.full((4, 1), 3.5)
    tensors[REGISTRY_KEYS.SIZE_FACTOR_KEY] = size_factor

    inf = mod.inference(**mod._get_inference_input(tensors))
    gen_in = mod._get_generative_input(tensors, inf)
    gen = mod.generative(**gen_in)
    px_ = gen["px_"]

    lib = inf["library_gene"]
    rho = px_["rho"]
    amb_b = mod.rna_profile[inf["rna_amb_index"]]
    expected_native = (1.0 - rho) * (size_factor * px_["scale"])
    expected_amb = rho * lib * amb_b
    expected_rate = expected_native + expected_amb

    torch.testing.assert_close(px_["native_rate"], expected_native, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(px_["ambient_rate"], expected_amb, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(px_["rate"], expected_rate, rtol=1e-5, atol=1e-5)
    # Must differ from the old buggy library_gene * lerp(softplus_scale, amb_b, rho)
    buggy = lib * torch.lerp(px_["scale"], amb_b, rho)
    assert not torch.allclose(px_["rate"], buggy, rtol=1e-2)


# ---------------------------------------------------------------------------
# P0-4: Guard sample_index is None and unify sample ambient_indexing to absolute log_c
# ---------------------------------------------------------------------------


def test_p0_4_sample_ambient_guards_none_and_uses_absolute_log_c():
    mod = _small_module(n_sample=3, n_batch=2)
    rates = np.array(
        [
            [0.5, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.1, 0.5, 0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.5, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    log_scales = np.array([1.5, 3.0, 4.5], dtype=np.float32)
    sp_mask = np.array([[True] * 6, [True] * 6, [False] * 6], dtype=bool)
    mod.configure_protein_noise(
        "ambient_isotype",
        isotype_mask=np.array([False, False, False, False, True, True]),
        sample_ambient_rates=rates,
        sample_ambient_log_scale=log_scales,
        sample_protein_mask=sp_mask,
    )
    tensors = _dummy_tensors(n_cells=6, n_sample=3, n_batch=2)
    inf = mod.inference(**mod._get_inference_input(tensors))
    gen_in = mod._get_generative_input(tensors, inf)

    # 1. Missing sample_index raises ValueError (not AttributeError) in generative and _nuisance_kl
    gen_in_no_s = {**gen_in, "sample_index": None}
    with pytest.raises(ValueError, match="sample_index"):
        mod.generative(**gen_in_no_s)
    with pytest.raises(ValueError, match="sample_index"):
        mod._nuisance_kl(inf, batch_index=tensors[REGISTRY_KEYS.BATCH_KEY], sample_index=None)

    # 2. Unified absolute log_c: generative uses exp(log_c) * sample_ambient_rates[s] (no + amb_log_scale)
    gen = mod.generative(**gen_in)
    s_idx = tensors[REGISTRY_KEYS.SAMPLE_KEY].reshape(-1)
    expected_amb = torch.exp(inf["log_c"].clamp(max=20.0)) * mod.sample_ambient_rates[s_idx]
    torch.testing.assert_close(gen["py_"]["ambient_mean"], expected_amb, rtol=1e-5, atol=1e-5)

    # 3. RNA-only sample (sample 2) fallback sets log_c = prior_loc + sample_ambient_log_scale[2]
    is_s2 = s_idx == 2
    torch.testing.assert_close(
        inf["log_c"][is_s2],
        torch.full_like(inf["log_c"][is_s2], mod.ambient_burden_prior_loc + 4.5),
        rtol=1e-5,
        atol=1e-5,
    )

    # 4. _nuisance_kl centers prior on prior_loc + sample_ambient_log_scale[s]
    qc = inf["qc"]
    prior_loc = torch.full_like(qc.loc, mod.ambient_burden_prior_loc) + mod.sample_ambient_log_scale[s_idx].unsqueeze(
        -1
    )
    expected_kl_c = torch.distributions.kl_divergence(
        qc, torch.distributions.Normal(prior_loc, torch.full_like(qc.scale, mod.ambient_burden_prior_scale))
    ).sum(dim=-1)
    expected_kl_h = torch.distributions.kl_divergence(
        inf["qh"], torch.distributions.Normal(torch.zeros_like(inf["qh"].loc), torch.ones_like(inf["qh"].scale))
    ).sum(dim=-1)
    expected_nkl = torch.where(is_s2, torch.zeros_like(expected_kl_c), expected_kl_c + expected_kl_h)
    got_nkl = mod._nuisance_kl(
        inf,
        batch_index=tensors[REGISTRY_KEYS.BATCH_KEY],
        sample_index=tensors[REGISTRY_KEYS.SAMPLE_KEY],
    )
    torch.testing.assert_close(got_nkl, expected_nkl, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# P0-7: CUDA metric stream record_stream ownership in _trainingplan.py
# ---------------------------------------------------------------------------


def test_p0_7_metric_stream_records_epoch_sums_and_train_metrics_states():
    mod = _small_module()
    plan = HDProVITrainingPlan(mod)

    class _FakeCudaTensor(torch.Tensor):
        recorded: list = []

        @property
        def is_cuda(self) -> bool:
            return True

        def record_stream(self, stream):
            self.recorded.append((id(self), stream))

    def _make_fake(val=1.0):
        t = torch.tensor(val).as_subclass(_FakeCudaTensor)
        t.recorded = []
        return t

    t_sum = _make_fake(5.0)
    t_elbo = _make_fake(2.0)
    t_loss = _make_fake(3.0)
    t_extra = _make_fake(0.5)
    plan._epoch_sums["train"]["train_loss"] = [t_sum, 4]
    plan.rec_loss_train.elbo_component = t_elbo

    fake_current = SimpleNamespace(waited=[])
    fake_current.wait_stream = lambda s: fake_current.waited.append(s)
    fake_metric_stream = object()
    plan._metric_stream = fake_metric_stream

    with patch("torch.cuda.current_stream", return_value=fake_current):
        plan._join_metric_stream()

    assert fake_current.waited == [fake_metric_stream]
    assert any(s is fake_current for _, s in t_sum.recorded)
    assert any(s is fake_current for _, s in t_elbo.recorded)

    # Symmetric: before _metric_stream consumes eager tensors and scvi_loss
    loss_out = SimpleNamespace(
        loss=t_loss,
        reconstruction_loss_sum=t_elbo,
        kl_local_sum=None,
        kl_global_sum=None,
        extra_metrics={"residual_share": t_extra},
    )
    plan._record_train_metric_streams(fake_metric_stream)
    _record_loss_output_streams(loss_out, fake_metric_stream)
    assert any(s is fake_metric_stream for _, s in t_sum.recorded)
    assert any(s is fake_metric_stream for _, s in t_elbo.recorded)
    assert any(s is fake_metric_stream for _, s in t_loss.recorded)
    assert any(s is fake_metric_stream for _, s in t_extra.recorded)


# ---------------------------------------------------------------------------
# P0-8: configure_query_surgery validation, frozen Dropout eval, cached slices
# ---------------------------------------------------------------------------


def test_p0_8_query_surgery_validation_frozen_dropout_and_slice_caching():
    mod = _small_module(n_sample=4, n_batch=2, dropout_rate_encoder=0.2, dropout_rate_decoder=0.2)

    with pytest.raises(ValueError, match="n_ref_samples"):
        mod.configure_query_surgery(n_ref_samples=-1)
    with pytest.raises(ValueError, match="n_ref_samples"):
        mod.configure_query_surgery(n_ref_samples=5)
    with pytest.raises(ValueError, match="n_ref_samples"):
        mod.configure_query_surgery(n_ref_samples=True)

    mod.configure_query_surgery(n_ref_samples=2, freeze_encoder=True, freeze_decoder=True)
    # Switching to train(True) must keep frozen BatchNorm AND Dropout modules in eval mode!
    mod.train(True)
    frozen_dropouts = [
        m
        for part in (mod.encoder, mod.qu, mod.decoder, mod.qz)
        for m in part.modules()
        if isinstance(m, nn.modules.dropout._DropoutNd)
    ]
    assert len(frozen_dropouts) > 0
    assert all(not d.training for d in frozen_dropouts)

    # Cached reference slices stay on parameter device/dtype without repeated conversions
    saved_before = [s for _, _, s in mod._frozen_reference_slices]
    mod.restore_frozen_reference_rows()
    saved_after = [s for _, _, s in mod._frozen_reference_slices]
    assert all(a is b for a, b in zip(saved_before, saved_after, strict=True))

    # When dtype changes, slice re-syncs once and caches the new tensor
    mod.double()
    mod.restore_frozen_reference_rows()
    assert all(s.dtype == torch.float64 for _, _, s in mod._frozen_reference_slices)
    cached_f64 = [s for _, _, s in mod._frozen_reference_slices]
    mod.restore_frozen_reference_rows()
    assert all(a is b for a, b in zip(cached_f64, [s for _, _, s in mod._frozen_reference_slices], strict=True))


# ---------------------------------------------------------------------------
# P1: _components.py fixes
# ---------------------------------------------------------------------------


def test_p1_components_u_prior_clamp_dtype_and_validation():
    holder = nn.Module()
    with pytest.raises(ValueError, match="u_prior_type"):
        init_u_prior(holder, n_latent_u=4, u_prior_type="invalid")

    init_u_prior(holder, n_latent_u=4, u_prior_mixture_k=3, u_prior_type="mog")
    with torch.no_grad():
        holder.u_prior_scales[0].fill_(-100.0)
        holder.u_prior_scales[1].fill_(100.0)
    u64 = torch.randn(5, 4, dtype=torch.float64)
    prior = build_u_prior(holder, u64)
    assert prior.component_distribution.base_dist.loc.dtype == torch.float64
    scales = prior.component_distribution.base_dist.scale
    assert torch.all(scales >= float(np.exp(-6.0)) - 1e-6)
    assert torch.all(scales <= float(np.exp(6.0)) + 1e-3)
    assert torch.isfinite(prior.log_prob(u64)).all()

    qu64 = torch.distributions.Normal(torch.zeros_like(u64), torch.ones_like(u64))
    assert torch.isfinite(kl_u(holder, qu64, u64)).all()

    # Standard prior branch works cleanly
    init_u_prior(holder, n_latent_u=4, u_prior_type="standard")
    assert torch.isfinite(kl_u(holder, qu64, u64)).all()


def test_p1_components_conditional_norm_append_covariates_and_nuisance_encoder():
    # ConditionalNormalization restores self.training even on exception
    cn = ConditionalNormalization(n_features=4, n_conditions=3, normalization_type="batch")
    cn.train(True)
    x = torch.randn(6, 4)
    cond = torch.tensor([0, 1, 2, 0, 1, 2])
    out = cn(x, cond, training=False)
    assert out.shape == (6, 4)
    assert cn.training is True
    with pytest.raises(RuntimeError):
        cn(torch.randn(6, 99), cond, training=False)
    assert cn.training is True

    # _append_covariates works for batch_size=1 with 1D batch_index and enforces strict zip
    x1 = torch.randn(1, 5)
    b1 = torch.tensor([1])
    cat1 = torch.tensor([[0, 2]])
    out_cov = _append_covariates(
        x1,
        batch_index=b1,
        cont_covs=None,
        cat_covs=cat1,
        n_batch=2,
        n_continuous_cov=0,
        n_cats_per_cov=[2, 3],
        encode_covariates=True,
    )
    assert out_cov.shape == (1, 5 + 2 + 2 + 3)

    with pytest.raises(ValueError):
        _append_covariates(
            x1,
            batch_index=b1,
            cont_covs=None,
            cat_covs=cat1,
            n_batch=2,
            n_continuous_cov=0,
            n_cats_per_cov=[2],  # mismatch vs 2 columns in cat1
            encode_covariates=True,
        )

    # AmbientNuisanceEncoder validates isotype_index is not None when n_isotypes > 0
    ane = AmbientNuisanceEncoder(n_proteins=6, n_isotypes=2, n_nuisance=1)
    with pytest.raises(ValueError, match="isotype_index"):
        ane(torch.rand(4, 6), isotype_index=None)


# ---------------------------------------------------------------------------
# P1: _hdprovae.py fixes
# ---------------------------------------------------------------------------


def test_p1_hdprovae_direct_init_n_panel_and_inference_edge_cases():
    # Direct HDProVAE without explicit n_panel works on scvi==1.5.3
    mod = HDProVAE(20, 6, n_sample=3)
    assert mod.n_panel == 0
    assert mod._n_sample == 3

    # _get_inference_input accepts full_forward_pass and raises NotImplementedError for minified data
    mod2 = _small_module()
    tensors = _dummy_tensors()
    inf_in = mod2._get_inference_input(tensors, full_forward_pass=True)
    assert "sample_index" in inf_in
    mod2.minified_data_type = "latent_posterior_parameters"
    with pytest.raises(NotImplementedError, match="minified"):
        mod2._get_inference_input(tensors)
    mod2.minified_data_type = None

    # sample_index is None raises ValueError
    with pytest.raises(ValueError, match="sample_index"):
        mod2._regular_inference(
            tensors[REGISTRY_KEYS.X_KEY],
            tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY],
            batch_index=tensors[REGISTRY_KEYS.BATCH_KEY],
            panel_index=tensors[REGISTRY_KEYS.BATCH_KEY],
            sample_index=None,
        )

    # protein_dropout_rate with int64 y does not crash on the observed-library replay path
    mod_drop = _small_module(protein_dropout_rate=0.5, use_batch_norm="none")
    mod_drop.train(True)
    t_int = _dummy_tensors(y_dtype=torch.int64)
    out_drop = mod_drop.inference(**mod_drop._get_inference_input(t_int))
    assert torch.isfinite(out_drop["z"]).all()

    # use_observed_lib_size=False with float32 batch_index and batch_size=1 1D index
    mod_lib = _small_module(
        use_observed_lib_size=False,
        use_batch_norm="none",
        library_log_means=np.zeros((1, 2), dtype=np.float32),
        library_log_vars=np.ones((1, 2), dtype=np.float32),
    )
    mod_lib.eval()
    t1 = _dummy_tensors(n_cells=1)
    t1[REGISTRY_KEYS.BATCH_KEY] = torch.tensor([1.0], dtype=torch.float32)  # 1D float32
    t1[REGISTRY_KEYS.SAMPLE_KEY] = torch.tensor([0], dtype=torch.int64)
    inf1 = mod_lib._regular_inference(
        t1[REGISTRY_KEYS.X_KEY],
        t1[REGISTRY_KEYS.PROTEIN_EXP_KEY],
        batch_index=t1[REGISTRY_KEYS.BATCH_KEY].long().unsqueeze(-1),
        panel_index=torch.tensor([[1]], dtype=torch.int64),
        sample_index=t1[REGISTRY_KEYS.SAMPLE_KEY],
    )
    gen1 = mod_lib.generative(
        inf1["z"],
        inf1["library_gene"],
        t1[REGISTRY_KEYS.BATCH_KEY].long().unsqueeze(-1),
        t1[REGISTRY_KEYS.LABELS_KEY],
    )
    # _loss_with_mc_samples handles float32 1D batch_index and includes "x" in extra_metrics
    mod_lib.extra_payload_autotune = True
    t1_loss = {**t1, REGISTRY_KEYS.BATCH_KEY: torch.tensor([1.0], dtype=torch.float32)}
    reconst, kl_loc, extra = mod_lib._loss_with_mc_samples(t1_loss, inf1, gen1, 1.0, 1.0)
    assert torch.isfinite(kl_loc["kl_div_l_gene"]).all()
    assert "x" in extra and torch.equal(extra["x"], t1_loss[REGISTRY_KEYS.X_KEY])

    # Also verify _observed_library_inference + generative handle batch_size=1 1D panel_index/batch_index
    mod_obs = _small_module(use_batch_norm="none")
    mod_obs.eval()
    inf_obs = mod_obs._regular_inference(
        t1[REGISTRY_KEYS.X_KEY],
        t1[REGISTRY_KEYS.PROTEIN_EXP_KEY],
        batch_index=torch.tensor([1], dtype=torch.int64),
        panel_index=torch.tensor([1], dtype=torch.int64),
        sample_index=t1[REGISTRY_KEYS.SAMPLE_KEY],
    )
    gen_obs = mod_obs.generative(
        inf_obs["z"],
        inf_obs["library_gene"],
        torch.tensor([[1]], dtype=torch.int64),
        t1[REGISTRY_KEYS.LABELS_KEY],
    )
    assert gen_obs["per_batch_efficiency"].shape == (1, 6)


def test_p1_hdprovae_nonspecific_penalty_sign_flip_and_masking():
    mod = _small_module(n_sample=2, n_batch=2, scale_global_priors_by_n_obs=False)
    prof = np.ones((1, 6), dtype=np.float32) / 6.0
    iso_mask = np.array([False, False, False, False, True, True])
    mod.configure_protein_noise(
        "ambient_isotype",
        ambient_profile=prof,
        isotype_mask=iso_mask,
        nonspecific_nonnegative=False,
        nonspecific_isotype_reg=1.0,
    )
    # Sign-flip symmetry cannot evade penalty when nonspecific_nonnegative=False
    with torch.no_grad():
        mod.nuisance_eta.zero_()
        mod.nuisance_lambda.fill_(2.0)
        mod.nuisance_lambda[:, mod.isotype_index] = 0.0
    b_idx = torch.tensor([0, 1], dtype=torch.long)
    pen_pos = mod._nonspecific_isotype_penalty(b_idx)
    with torch.no_grad():
        mod.nuisance_lambda.fill_(-2.0)
        mod.nuisance_lambda[:, mod.isotype_index] = 0.0
    pen_neg = mod._nonspecific_isotype_penalty(b_idx)
    torch.testing.assert_close(pen_neg, pen_pos, rtol=1e-6, atol=1e-6)
    assert float(pen_neg.min().item()) > 0.0

    # Masking: batch 1 is RNA-only (no measured proteins), protein 0 is unmeasured everywhere
    batch_mask = torch.tensor(
        [
            [False, False],  # P0 unmeasured everywhere
            [True, False],
            [True, False],
            [True, False],
            [True, False],  # Iso 4
            [True, False],  # Iso 5
        ],
        dtype=torch.bool,
    )
    mod.register_buffer("_batch_protein_mask", batch_mask, persistent=True)
    with torch.no_grad():
        mod.nuisance_eta.zero_()
        mod.nuisance_lambda.zero_()
        mod.nuisance_eta[1, :] = 10.0  # batch 1 unmeasured -> must contribute 0
        mod.nuisance_eta[0, 0] = 10.0  # P0 unmeasured -> must contribute 0
        mod.nuisance_lambda[:, 0] = 10.0  # P0 unmeasured -> must contribute 0
    pen_masked = mod._nonspecific_isotype_penalty(b_idx)
    torch.testing.assert_close(pen_masked, torch.zeros_like(pen_masked), atol=1e-7, rtol=0.0)


def test_p1_hdprovae_persistent_buffers_and_legacy_state_dict():
    mod = _small_module(n_sample=2, n_batch=2)
    mod._setup_hierarchy(
        n_sample=2,
        n_obs_per_batch=torch.tensor([10.0, 20.0]),
        n_obs_per_batch_protein=torch.tensor([[10.0] * 6, [0.0] * 6]),
    )
    sd = mod.state_dict()
    assert "n_obs_per_batch" in sd
    assert "n_obs_per_batch_protein" in sd
    assert "_batch_protein_mask" in sd

    # Legacy checkpoint missing all three optional buffers loads cleanly with strict=True
    legacy = {
        k: v for k, v in sd.items() if k not in {"n_obs_per_batch", "n_obs_per_batch_protein", "_batch_protein_mask"}
    }
    mod.load_state_dict(legacy, strict=True)

    # Refresh _all_proteins_measured during _load_from_state_dict
    mod.sample_protein_mask.fill_(False)
    mod._all_proteins_measured = True
    mod.load_state_dict(sd, strict=True)
    assert mod._all_proteins_measured is False


def test_p1_hdprovae_nan_safety_nanmean_eval_mode_and_clamping():
    mod = _small_module(n_sample=3, n_batch=2, dropout_rate_encoder=0.3, dropout_rate_decoder=0.3)
    prof = np.ones((1, 6), dtype=np.float32) / 6.0
    # Mark sample 0's protein 0 as unmeasured with NaN in y (real partial-panel NaN input)
    sp_mask = np.ones((3, 6), dtype=bool)
    sp_mask[0, 0] = False
    mod.configure_protein_noise(
        "ambient_isotype",
        ambient_profile=prof,
        isotype_mask=np.array([False, False, False, False, True, True]),
        sample_protein_mask=sp_mask,
    )
    tensors = _dummy_tensors(n_cells=4, n_sample=3, n_batch=2)
    tensors_nan = {**tensors, REGISTRY_KEYS.PROTEIN_EXP_KEY: tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].clone()}
    tensors_nan[REGISTRY_KEYS.PROTEIN_EXP_KEY][0, 0] = float("nan")

    # 1. protein_components sanitizes NaN in y and runs in eval mode (restoring train mode)
    mod.train(True)
    seen_train: list[bool] = []
    handle = mod.decoder.register_forward_pre_hook(lambda m, _a: seen_train.append(m.training))
    try:
        comp = mod.protein_components(tensors_nan, n_samples=2)
    finally:
        handle.remove()
    assert seen_train and not any(seen_train)
    assert mod.training is True
    assert torch.isfinite(comp["native_posterior"][0, 0])

    # 2. torch.nanmean for MC positive_probability: 1 flat draw out of 3 does not poison average
    py_mc = {
        "back_alpha": torch.zeros((3, 2, 6)),
        "back_beta": torch.ones((3, 2, 6)),
        "fore_scale": torch.full((3, 2, 6), 5.0),
        "mixing": torch.zeros((3, 2, 6)),
        "r": torch.full((6,), 10.0),
        "rate_back": torch.full((3, 2, 6), 2.0),
        "rate_fore": torch.full((3, 2, 6), 20.0),
        "ambient_mean": torch.full((3, 2, 6), 1.0),
        "nonspecific_mean": torch.full((3, 2, 6), 1.0),
        "native_mean": torch.full((3, 2, 6), 18.0),
    }
    # Make draw 0 flat for col 0, and ALL draws flat for col 5
    py_mc["rate_fore"][0, :, 0] = 2.0
    py_mc["rate_fore"][:, :, 5] = 2.0
    t2 = _dummy_tensors(n_cells=2, n_sample=3, n_batch=2)
    res_mc = mod._protein_components_from_generative(
        t2, {"py_": py_mc, "per_batch_efficiency": torch.ones((3, 2, 6))}, n_samples=3
    )
    assert torch.isfinite(res_mc["positive_probability"][:, 0]).all()
    assert torch.isnan(res_mc["positive_probability"][:, 5]).all()

    # 3. compute_counterfactual_z, decode_counterfactual, _deterministic_decode run in eval mode and restore train(True)
    mod.train(True)
    u = torch.randn(4, 4)
    z_cf = mod.compute_counterfactual_z(u, torch.tensor([0, 1]))
    assert z_cf.shape == (4, 2, 6) and mod.training is True

    lib = torch.full((4, 1), 100.0)
    b = torch.zeros((4, 1), dtype=torch.int64)
    # Two calls while in train(True) must be deterministic (dropout off in eval mode!)
    dec1 = mod.decode_counterfactual(z_cf[:, 0, :], lib, b)
    dec2 = mod.decode_counterfactual(z_cf[:, 0, :], lib, b)
    torch.testing.assert_close(dec1["rna_rate"], dec2["rna_rate"], rtol=0.0, atol=0.0)
    assert mod.training is True

    det1 = mod._deterministic_decode(z_cf[:, 0, :], lib, b)
    det2 = mod._deterministic_decode(z_cf[:, 0, :], lib, b)
    torch.testing.assert_close(det1["rna_rate"], det2["rna_rate"], rtol=0.0, atol=0.0)
    assert mod.training is True

    # 4. Clamping back_alpha + 0.5 * back_beta^2 prevents inf/NaN when back_beta is huge
    mod_tot = _small_module(n_sample=2, n_batch=2)
    py_huge = {
        "back_alpha": torch.full((2, 6), 10.0),
        "back_beta": torch.full((2, 6), 20.0),  # 10 + 0.5 * 400 = 210 -> exp(210) would overflow float32!
        "fore_scale": torch.full((2, 6), 2.0),
        "mixing": torch.zeros((2, 6)),
        "r": torch.full((6,), 10.0),
        "rate_back": torch.full((2, 6), 5.0),
        "rate_fore": torch.full((2, 6), 10.0),
    }
    res_huge = mod_tot._protein_components_from_generative(
        t2, {"py_": py_huge, "per_batch_efficiency": torch.ones((2, 6))}, n_samples=1
    )
    assert torch.isfinite(res_huge["nonspecific"]).all()
    assert torch.isfinite(res_huge["native"]).all()


def test_p1_hdprovae_configure_mode_cleanup_isotype_shape_and_rna_ambient():
    mod = _small_module(n_sample=3, n_batch=2, gene_dispersion="gene-cell")
    assert not hasattr(mod, "px_r")

    # Wrong-shape isotype_mask raises ValueError even in totalvi and ambient modes
    for mode in ("totalvi", "ambient", "ambient_isotype"):
        kw = {"ambient_profile": np.ones((1, 6), dtype=np.float32) / 6.0} if mode != "totalvi" else {}
        with pytest.raises(ValueError, match="isotype_mask"):
            mod.configure_protein_noise(mode, isotype_mask=np.ones(5, dtype=bool), **kw)

    # Switching modes cleans up stale attributes
    prof = np.ones((1, 6), dtype=np.float32) / 6.0
    mod.configure_protein_noise(
        "ambient_isotype",
        ambient_profile=prof,
        isotype_mask=np.array([False, False, False, False, True, True]),
    )
    assert hasattr(mod, "nuisance_eta") and hasattr(mod, "nuisance_lambda") and hasattr(mod, "isotype_index")
    mod.configure_protein_noise("ambient", ambient_profile=prof)
    assert not hasattr(mod, "nuisance_eta")
    assert not hasattr(mod, "nuisance_lambda")
    assert not hasattr(mod, "isotype_index")
    mod.configure_protein_noise("totalvi")
    assert not hasattr(mod, "nuisance_encoder")
    assert not hasattr(mod, "ambient_profile")
    assert not hasattr(mod, "target_mask")

    # configure_rna_ambient validates prof.shape[0] and works without px_r (gene_dispersion='gene-cell')
    bad_rna_prof = np.ones((5, 16), dtype=np.float32) / 16.0
    with pytest.raises(ValueError, match="row"):
        mod.configure_rna_ambient(
            bad_rna_prof,
            log_total=np.zeros(5, dtype=np.float32),
            log_lib_med=np.zeros(5, dtype=np.float32),
            by_sample=False,
        )
    # Valid batch-indexed RNA ambient configures cleanly even without px_r (gene_dispersion='gene-cell')
    rna_prof = np.vstack([np.linspace(1, 16, 16), np.linspace(16, 1, 16)]).astype(np.float32)
    mod.configure_rna_ambient(
        rna_prof,
        log_total=np.array([1.0, 2.0], dtype=np.float32),
        log_lib_med=np.array([3.0, 3.0], dtype=np.float32),
        by_sample=False,
    )
    assert mod.rna_ambient is True and mod.rna_profile.device == mod._module_device()

    # Valid batch-indexed RNA ambient honors transform_batch in generative()
    mod_rna = _small_module(n_sample=3, n_batch=2)
    mod_rna.configure_rna_ambient(
        rna_prof,
        log_total=np.array([1.0, 2.0], dtype=np.float32),
        log_lib_med=np.array([3.0, 3.0], dtype=np.float32),
        by_sample=False,
    )
    mod_rna.eval()
    tensors = _dummy_tensors(n_cells=4, n_sample=3, n_batch=2)
    inf = mod_rna.inference(**mod_rna._get_inference_input(tensors))
    gen_in = mod_rna._get_generative_input(tensors, inf)
    gen_b0 = mod_rna.generative(**gen_in, transform_batch=0)
    gen_b1 = mod_rna.generative(**gen_in, transform_batch=1)
    # Ambient rates must follow transform_batch profile rows 0 vs 1
    torch.testing.assert_close(
        gen_b0["px_"]["ambient_rate"] / gen_b0["px_"]["ambient_rate"].sum(dim=-1, keepdim=True),
        mod_rna.rna_profile[0].unsqueeze(0).expand(4, -1),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        gen_b1["px_"]["ambient_rate"] / gen_b1["px_"]["ambient_rate"].sum(dim=-1, keepdim=True),
        mod_rna.rna_profile[1].unsqueeze(0).expand(4, -1),
        rtol=1e-5,
        atol=1e-5,
    )
    # Also verify sample_index fallback when rna_amb_index is omitted in by_sample=True mode
    mod_rna_s = _small_module(n_sample=3, n_batch=2)
    rna_prof_s = np.vstack([np.linspace(1, 16, 16), np.linspace(16, 1, 16), np.ones(16)]).astype(np.float32)
    mod_rna_s.configure_rna_ambient(
        rna_prof_s,
        log_total=np.array([1.0, 1.5, 2.0], dtype=np.float32),
        log_lib_med=np.array([3.0, 3.0, 3.0], dtype=np.float32),
        by_sample=True,
    )
    mod_rna_s.eval()
    inf_s = mod_rna_s.inference(**mod_rna_s._get_inference_input(tensors))
    gen_in_s = {**mod_rna_s._get_generative_input(tensors, inf_s), "rna_amb_index": None}
    gen_s = mod_rna_s.generative(**gen_in_s)
    s_idx = tensors[REGISTRY_KEYS.SAMPLE_KEY].reshape(-1)
    torch.testing.assert_close(
        gen_s["px_"]["ambient_rate"] / gen_s["px_"]["ambient_rate"].sum(dim=-1, keepdim=True),
        mod_rna_s.rna_profile[s_idx],
        rtol=1e-5,
        atol=1e-5,
    )

    # Stale docstrings fixed
    assert "u_prior_mixture`" not in (HDProVAE.loss.__doc__ or "")
    assert "native_posterior" in (HDProVAE.protein_components.__doc__ or "")
    assert "both" in (HDProVAE.protein_components.__doc__ or "").lower()
    assert "ambient_isotype" in (HDProVAE.decode_counterfactual.__doc__ or "")


# ---------------------------------------------------------------------------
# P1: _trainingplan.py fixes
# ---------------------------------------------------------------------------


def test_p1_trainingplan_sync_mode_klw_validation_skip_and_adversarial_out_of_place():
    mod = _small_module(use_batch_norm="both")
    plan = HDProVITrainingPlan(
        mod,
        n_epochs_kl_warmup=None,
        n_steps_kl_warmup=10,
        max_kl_weight=1,  # int!
        min_kl_weight=0,
    )

    # 1. _step_kl_weight coerces int max_kl_weight to float (and uses static.fill_ when graphed)
    static_kl = torch.tensor(0.0, dtype=torch.float32)
    plan._step_graph = (None, None, None, {"kl_weight": static_kl}, None, None, None)
    with patch.object(type(plan), "global_step", new=10):
        got_klw = plan._step_kl_weight()
    assert got_klw is static_kl
    assert got_klw.dtype == torch.float32
    assert float(got_klw.item()) == pytest.approx(1.0)
    plan._step_graph = None
    with patch.object(type(plan), "global_step", new=10):
        got_eager = plan._step_kl_weight()
    assert got_eager.dtype == torch.float32

    # 2. _kl_warmup_complete uses self.loss_kwargs["kl_weight"], not post-step global_step
    plan.loss_kwargs["kl_weight"] = torch.tensor(0.9)
    with patch.object(type(plan), "global_step", new=10):
        assert plan._kl_warmup_complete() is False
    plan.loss_kwargs["kl_weight"] = torch.tensor(1.0)
    assert plan._kl_warmup_complete() is True

    # 3. validation_step skips dead TOTALVAE.encoder under default use_batch_norm="both"
    mod.eval()
    tensors = _dummy_tensors(n_cells=6)
    plan._val_graph = False
    with (
        patch.object(mod.encoder, "forward", side_effect=AssertionError("dead encoder must be skipped in val")),
        patch.object(
            type(plan),
            "trainer",
            new=SimpleNamespace(world_size=1, precision="32-true", strategy=None, callbacks=[]),
        ),
    ):
        plan.validation_step(tensors, 0)
    assert plan._elbo_updated["validation"] is True

    # 4. _capture_step restores sync debug mode even on non-RuntimeError (e.g. ValueError)
    debug_state = {"mode": 0}

    def _fake_set(mode):
        debug_state["mode"] = mode

    class _DummyStream:
        def __init__(self, _dev):
            pass

        def wait_stream(self, _other):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    dummy_stream = _DummyStream(None)
    with (
        patch("torch.cuda.get_sync_debug_mode", side_effect=lambda: debug_state["mode"]),
        patch("hdprovi.model._trainingplan._set_sync_debug_mode", side_effect=_fake_set),
        patch("torch.cuda.Stream", return_value=dummy_stream),
        patch("torch.cuda.current_stream", return_value=dummy_stream),
        patch("torch.cuda.stream", return_value=dummy_stream),
        patch("torch.cuda.get_rng_state", return_value=torch.zeros(4, dtype=torch.uint8)),
        patch("torch.cuda.set_rng_state"),
        patch.object(plan, "forward", side_effect=ValueError("boom")),
    ):
        with pytest.raises(ValueError, match="boom"):
            plan._capture_step(tensors, layout=())
    assert debug_state["mode"] == 0

    # 5. Adversarial training_step does NOT mutate scvi_loss.loss / orig_loss in place
    mod_adv = _small_module()
    plan_adv = HDProVITrainingPlan(mod_adv, adversarial_classifier=True, scale_adversarial_loss=1.0)
    opt1 = torch.optim.SGD(mod_adv.parameters(), lr=1e-3)
    opt2 = torch.optim.SGD(plan_adv.adversarial_classifier.parameters(), lr=1e-3)
    raw_loss = torch.tensor(5.0, requires_grad=True)
    fake_scvi_loss = LossOutput(
        loss=raw_loss,
        reconstruction_loss=torch.full((6,), 3.0),
        kl_local=torch.full((6,), 2.0),
        kl_global=torch.tensor(0.0),
    )
    fake_inf = {"z": torch.randn(6, 6, requires_grad=True)}
    with (
        patch.object(plan_adv, "_per_epoch_logging", return_value=True),
        patch.object(plan_adv, "_graphed_step", return_value=None),
        patch.object(plan_adv, "optimizers", return_value=[opt1, opt2]),
        patch.object(plan_adv, "forward", return_value=(fake_inf, {}, fake_scvi_loss)),
        patch.object(plan_adv, "manual_backward"),
        patch.object(plan_adv, "log"),
        patch.object(plan_adv, "_step_logs_reach_logger", return_value=False),
    ):
        returned = plan_adv.training_step(tensors, 0)
    assert float(returned.item()) == pytest.approx(5.0)
    assert float(fake_scvi_loss.loss.item()) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# P1: _devicedata.py fixes
# ---------------------------------------------------------------------------


def test_p1_devicedata_getitem_oom_iter_ndarray_and_trainer_none():
    # 1. _DeviceTorchDataset.__getitem__ supports slices, bool masks, torch bool masks, negative ints
    n_obs = 6
    x_cpu = torch.arange(n_obs * 3, dtype=torch.float32).reshape(n_obs, 3)
    p_cpu_t = torch.arange(n_obs * 2, dtype=torch.float32).reshape(n_obs, 2).t().contiguous()
    ds = _DeviceTorchDataset(
        host_dataset=list(range(n_obs)),
        tensors={"X": x_cpu, "protein": p_cpu_t},
        transposed={"X": False, "protein": True},
        device=torch.device("cpu"),
    )

    sl = ds[1:4]
    torch.testing.assert_close(sl["X"], x_cpu[1:4])
    torch.testing.assert_close(sl["protein"], p_cpu_t.t()[1:4])

    mask_np = np.array([True, False, True, False, False, True])
    bm = ds[mask_np]
    torch.testing.assert_close(bm["X"], x_cpu[[0, 2, 5]])
    torch.testing.assert_close(bm["protein"], p_cpu_t.t()[[0, 2, 5]])

    bm_t = ds[torch.tensor([False, True, False, True, False, False])]
    torch.testing.assert_close(bm_t["X"], x_cpu[[1, 3]])

    neg = ds[-1]
    torch.testing.assert_close(neg["X"], x_cpu[[5]])

    with pytest.raises(IndexError):
        _ = ds[np.array([True, False])]
    with pytest.raises(TypeError):
        _ = ds[True]

    # 2. _device_tensors catches torch.cuda.OutOfMemoryError and returns None cleanly
    class _FakeHostDataset:
        keys_and_dtypes = {"X": np.float32}
        data = {"X": np.zeros((4, 3), dtype=np.float32)}

        def __len__(self):
            return 4

        def __getitem__(self, idx):
            return {"X": self.data["X"][idx]}

    with (
        patch("torch.cuda.mem_get_info", return_value=(10**9, 10**9)),
        patch("torch.empty", side_effect=torch.cuda.OutOfMemoryError("OOM")),
        patch("torch.cuda.is_available", return_value=False),
    ):
        assert _device_tensors(_FakeHostDataset(), torch.device("cpu")) is None

    # 3. DataSplitter does not permanently cache None when trainer is None, and skips when iter_ndarray=True
    adata, _, _ = simulate_citeseq(seed=0, cells_per_donor=10, n_empty=100)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi", n_latent=4)

    splitter = DataSplitter(model.adata_manager, device_cache=True)
    assert getattr(splitter, "trainer", None) is None
    assert splitter._device_copy(object()) is None
    assert not hasattr(splitter, "_device_cache")

    # After attaching CUDA trainer, _device_tensors IS invoked
    splitter.trainer = SimpleNamespace(strategy=SimpleNamespace(root_device=torch.device("cuda", 0)))
    with patch("hdprovi.model._devicedata._device_tensors", return_value=({"X": x_cpu}, {"X": False})) as mock_build:
        cache = splitter._device_copy(object())
        assert cache is not None
        mock_build.assert_called_once()

    # iter_ndarray=True skips device cache
    splitter_nd = DataSplitter(model.adata_manager, device_cache=True, iter_ndarray=True)
    splitter_nd.trainer = SimpleNamespace(strategy=SimpleNamespace(root_device=torch.device("cuda", 0)))
    with patch("hdprovi.model._devicedata._device_tensors") as mock_build_nd:
        assert splitter_nd._device_copy(object()) is None
        mock_build_nd.assert_not_called()
