"""protein_noise_model='auto' (ADR-0015): ambient_isotype when both inputs are given, else totalvi with a warning."""

from __future__ import annotations

import warnings

import pytest
import scvi

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

TRAIN = {"train_size": 0.7, "batch_size": 64, "max_epochs": 2, "accelerator": "cpu", "enable_progress_bar": False}


@pytest.fixture(scope="module")
def sim():
    adata, _, empties = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    return adata, profile


def _model(sim, **kwargs):
    adata = sim[0].copy()
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    return HDProVI(adata, sample_key="donor", n_latent=4, **kwargs)


def test_auto_is_the_default_and_picks_ambient_isotype_with_both_inputs(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _model(sim, ambient_profile=sim[1], isotype_names=ISOTYPES)
    assert model.module.protein_noise_model == "ambient_isotype"
    assert model.init_params_["non_kwargs"]["protein_noise_model"] == "ambient_isotype"


def test_auto_falls_back_to_totalvi_and_names_what_is_missing(sim):
    with pytest.warns(UserWarning, match=r"ambient_profile and isotype_names are not given"):
        model = _model(sim)
    assert model.module.protein_noise_model == "totalvi"
    assert model.init_params_["non_kwargs"]["protein_noise_model"] == "totalvi"
    with pytest.warns(UserWarning, match=r"isotype_names is not given"):
        assert _model(sim, ambient_profile=sim[1]).module.protein_noise_model == "totalvi"
    with pytest.warns(UserWarning, match=r"ambient_profile is not given"):
        assert _model(sim, isotype_names=ISOTYPES).module.protein_noise_model == "totalvi"


@pytest.mark.parametrize("mode", ["totalvi", "ambient", "ambient_isotype"])
def test_explicit_modes_do_not_warn_and_are_not_changed(sim, mode):
    kwargs = {} if mode == "totalvi" else {"ambient_profile": sim[1]}
    if mode == "ambient_isotype":
        kwargs["isotype_names"] = ISOTYPES
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _model(sim, protein_noise_model=mode, **kwargs)
    assert model.module.protein_noise_model == mode


def test_resolved_mode_survives_save_and_load(sim, tmp_path):
    scvi.settings.seed = 0
    model = _model(sim, ambient_profile=sim[1], isotype_names=ISOTYPES)
    model.train(**TRAIN)
    model.save(tmp_path / "m", overwrite=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = HDProVI.load(tmp_path / "m", adata=model.adata, accelerator="cpu")
    assert loaded.module.protein_noise_model == "ambient_isotype"
    assert not [w for w in caught if "protein_noise_model" in str(w.message)]
