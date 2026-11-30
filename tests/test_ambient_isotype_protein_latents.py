"""protein_noise_model='ambient_isotype' with the protein latents w and z_p (EXPERIMENTAL, G197)."""

from __future__ import annotations

import numpy as np
import pytest
import scvi
import torch

from mrtotalvi import MrTotalVI
from mrtotalvi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

N_LAT = 4
N_EXTRA = 3  # differs from n_latent so a shape mix-up fails loudly
TRAIN = {"train_size": 0.7, "batch_size": 64, "accelerator": "cpu", "enable_progress_bar": False}

# Design 1 (w) and Design 2 (z_p) settings, each in the combinations the task lists.
CASES = {
    "w_fore_mixing": {"n_latent_protein_residual": N_EXTRA, "protein_residual_heads": "fore_mixing"},
    "w_all": {"n_latent_protein_residual": N_EXTRA, "protein_residual_heads": "all"},
    "zp_replace_standard": {
        "n_latent_protein_only": N_EXTRA,
        "protein_latent_combination": "replace",
        "protein_latent_heads": "all",
        "protein_latent_prior": "standard",
    },
    "zp_concat_standard": {
        "n_latent_protein_only": N_EXTRA,
        "protein_latent_combination": "concat",
        "protein_latent_heads": "fore_mixing",
        "protein_latent_prior": "standard",
    },
    "zp_replace_mog": {
        "n_latent_protein_only": N_EXTRA,
        "protein_latent_combination": "replace",
        "protein_latent_heads": "all",
        "protein_latent_prior": "mog",
    },
    "zp_concat_mog": {
        "n_latent_protein_only": N_EXTRA,
        "protein_latent_combination": "concat",
        "protein_latent_heads": "all",
        "protein_latent_prior": "mog",
    },
}


@pytest.fixture(scope="module")
def sim():
    adata, truth, empties = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    return adata, profile


def _model(sim, **kwargs):
    adata, profile = sim
    adata = adata.copy()
    MrTotalVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    kwargs.setdefault("protein_noise_model", "ambient_isotype")
    kwargs.setdefault("isotype_names", ISOTYPES)
    return MrTotalVI(adata, sample_key="donor", ambient_profile=profile, n_latent=N_LAT, **kwargs)


def _fit(sim, case, max_epochs=2):
    scvi.settings.seed = 0
    model = _model(sim, **CASES[case])
    model.train(max_epochs=max_epochs, check_val_every_n_epoch=1, early_stopping=False, **TRAIN)
    return model


def _protein_names(model):
    return list(model.protein_state_registry.column_names)


def _latent_name(case):
    return "w" if case.startswith("w_") else "zp"


def _decode(model, latent_value, n_cells=16):
    """Decode the cell's own z with the given w or z_p; everything else (c, h, z) is fixed."""
    module = model.module.eval()
    tensors = next(iter(model._make_data_loader(adata=model.adata, batch_size=n_cells)))
    with torch.no_grad():
        torch.manual_seed(0)
        inference = module.inference(**module._get_inference_input(tensors))
        inputs = module._get_generative_input(tensors, inference)
        inputs["w" if "w" in inputs else "zp"] = latent_value
        return module.generative(**inputs)["py_"], inference


@pytest.mark.parametrize("case", CASES)
def test_constructs_and_trains(sim, case):
    model = _fit(sim, case)
    module = model.module
    assert module.protein_noise_model == "ambient_isotype"
    name = _latent_name(case)
    assert any(key.startswith("qw" if name == "w" else "qzp") for key in module.state_dict())
    # The nuisance encoders for c and h are built and do not read w or z_p.
    assert any(key.startswith("nuisance_encoder") for key in module.state_dict())
    history = model.history
    assert np.isfinite(history["elbo_train"].to_numpy(dtype=float)).all()
    prefix = "kl_w_train" if name == "w" else "kl_zp"
    assert any(str(key).startswith(prefix) for key in history), prefix


@pytest.mark.parametrize("case", CASES)
def test_latent_changes_the_ambient_isotype_decoder_output(sim, case):
    model = _model(sim, **CASES[case])
    name = _latent_name(case)
    with torch.no_grad():
        # Move the otherwise-zero final layers off their init so the heads can respond to the latent.
        for param in model.module.decoder.parameters():
            param.add_(0.05 * torch.randn_like(param))
    zeros = torch.zeros(16, N_EXTRA)
    big = 3.0 * torch.ones(16, N_EXTRA)
    a, _ = _decode(model, zeros)
    b, _ = _decode(model, big)
    # Foreground scale and mixing are read in both head settings.
    assert not torch.equal(a["fore_scale"], b["fore_scale"]), name
    assert not torch.equal(a["mixing"], b["mixing"]), name
    heads = CASES[case].get("protein_residual_heads", CASES[case].get("protein_latent_heads"))
    if heads == "all":
        # The background head alpha scales the native signal, so it reads the latent too.
        assert not torch.equal(a["back_alpha"], b["back_alpha"])
    else:
        assert torch.equal(a["back_alpha"], b["back_alpha"])


@pytest.mark.parametrize("case", ["w_all", "zp_concat_standard"])
def test_native_component_moves_with_the_latent(sim, case):
    model = _model(sim, **CASES[case])
    with torch.no_grad():
        for param in model.module.decoder.parameters():
            param.add_(0.05 * torch.randn_like(param))
    a, _ = _decode(model, torch.zeros(16, N_EXTRA))
    b, _ = _decode(model, 3.0 * torch.ones(16, N_EXTRA))
    assert not torch.equal(a["native_mean"], b["native_mean"])
    # The nuisance (h) and ambient (c) terms never read the latent.
    assert torch.equal(a["nonspecific_mean"], b["nonspecific_mean"])
    assert torch.equal(a["ambient_mean"], b["ambient_mean"])


@pytest.mark.parametrize("case", CASES)
def test_noise_decomposition_shapes_and_isotype_handling(sim, case):
    model = _fit(sim, case, max_epochs=1)
    n_cells, n_pro = model.adata.n_obs, len(_protein_names(model)) - len(ISOTYPES)
    for n_samples in (1, 3):
        out = model.get_protein_noise_decomposition(n_samples=n_samples)
        assert set(out) >= {"native", "ambient", "nonspecific", "observed", "foreground_probability"}
        for frame in out.values():
            assert frame.shape == (n_cells, n_pro)
            assert np.isfinite(frame.to_numpy()).all()
    assert not set(ISOTYPES) & set(out["native"].columns)


@pytest.mark.parametrize("case", CASES)
def test_factual_readout_uses_the_cells_own_latent(sim, case):
    model = _fit(sim, case, max_epochs=1)
    name = _latent_name(case)
    tensors = next(iter(model._make_data_loader(adata=model.adata, batch_size=16)))
    module = model.module.eval()
    with torch.no_grad():
        inference = module.inference(**module._get_inference_input(tensors))
    assert inference["w" if name == "w" else "zp"].shape == (16, N_EXTRA)
    rna, protein = model.get_normalized_expression(return_numpy=True, n_samples=2)
    names = _protein_names(model)
    assert protein.shape == (model.adata.n_obs, len(names))
    assert np.isnan(protein[:, [i for i, n in enumerate(names) if n in ISOTYPES]]).all()


@pytest.mark.parametrize("case", ["w_fore_mixing", "zp_replace_standard"])
def test_counterfactual_and_posterior_readouts_stay_closed(sim, case):
    model = _model(sim, **CASES[case])
    model.is_trained_ = True
    with pytest.raises(NotImplementedError, match="ADR-0011"):
        model.module._deterministic_decoder_parameters(
            torch.zeros(2, N_LAT), torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.long)
        )
    with pytest.raises(NotImplementedError, match="totalvi"):
        model.get_protein_noise_decomposition(readout="posterior")


@pytest.mark.parametrize("case", ["w_all", "zp_replace_mog"])
def test_save_load_round_trip(sim, case, tmp_path):
    model = _fit(sim, case, max_epochs=1)
    model.save(tmp_path / "m", overwrite=True)
    loaded = MrTotalVI.load(tmp_path / "m", adata=model.adata, accelerator="cpu")
    assert loaded.module.protein_noise_model == "ambient_isotype"
    for key in CASES[case]:
        assert loaded.init_params_["non_kwargs"][key] == CASES[case][key]
    for (k1, v1), (k2, v2) in zip(model.module.state_dict().items(), loaded.module.state_dict().items(), strict=True):
        assert k1 == k2
        assert torch.equal(v1.cpu(), v2.cpu())
    torch.manual_seed(1)
    a = model.get_protein_noise_decomposition(n_samples=1)["native"].to_numpy()
    torch.manual_seed(1)
    b = loaded.get_protein_noise_decomposition(n_samples=1)["native"].to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-5)


@pytest.mark.parametrize(
    "extra",
    [
        {"n_latent_protein_residual": N_EXTRA},
        {"n_latent_protein_only": N_EXTRA},
    ],
)
def test_ambient_mode_stays_unimplemented(sim, extra):
    with pytest.raises(NotImplementedError, match="ambient_isotype"):
        _model(sim, protein_noise_model="ambient", isotype_names=None, **extra)


@pytest.mark.parametrize(
    "extra",
    [
        {"n_latent_protein_residual": N_EXTRA, "protein_background_source": "z_base"},
        {"n_latent_protein_residual": N_EXTRA, "protein_encoder_input": "ambient_zscore"},
    ],
)
def test_residual_with_non_default_source_or_encoder_stays_blocked(sim, extra):
    with pytest.raises(NotImplementedError, match="n_latent_protein_residual"):
        _model(sim, **extra)


def test_zp_z_base_needs_a_background_head_that_ignores_z_p(sim):
    with pytest.raises(ValueError, match="protein_background_source"):
        _model(sim, **CASES["zp_replace_standard"], protein_background_source="z_base")
    model = _model(sim, **CASES["zp_concat_standard"], protein_background_source="z_base")
    assert model.module.protein_background_source == "z_base"
