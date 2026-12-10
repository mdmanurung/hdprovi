"""protein_noise_model defaults to 'ambient_isotype' (ADR-0016) and raises when its inputs are missing."""

from __future__ import annotations

import warnings

import pytest
import scvi

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

pytestmark = pytest.mark.package_default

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


def test_default_is_ambient_isotype_and_does_not_warn(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _model(sim, ambient_profile=sim[1], isotype_names=ISOTYPES)
    assert model.module.protein_noise_model == "ambient_isotype"
    assert model.init_params_["non_kwargs"]["protein_noise_model"] == "ambient_isotype"


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"isotype_names": ISOTYPES}, {"ambient_profile": "profile"}],
    ids=["no inputs", "no profile", "no isotype names"],
)
def test_default_raises_and_names_the_fix_when_an_input_is_missing(sim, kwargs):
    kwargs = {k: (sim[1] if v == "profile" else v) for k, v in kwargs.items()}
    with pytest.raises(ValueError, match=r"protein_noise_model='totalvi'"):
        _model(sim, **kwargs)


def test_auto_is_not_a_value(sim):
    with pytest.raises(ValueError):
        _model(sim, protein_noise_model="auto")


def test_explicit_totalvi_needs_no_inputs(sim):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = _model(sim, protein_noise_model="totalvi")
    assert model.module.protein_noise_model == "totalvi"


def test_saved_value_survives_save_and_load(sim, tmp_path):
    scvi.settings.seed = 0
    model = _model(sim, ambient_profile=sim[1], isotype_names=ISOTYPES)
    model.train(**TRAIN)
    model.save(tmp_path / "m", overwrite=True)
    loaded = HDProVI.load(tmp_path / "m", adata=model.adata, accelerator="cpu")
    assert loaded.module.protein_noise_model == "ambient_isotype"
