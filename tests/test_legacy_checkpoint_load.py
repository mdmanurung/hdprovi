"""Checkpoints saved as MrTotalVI (before the rename) still load as HDProVI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from hdprovi import HDProVI
from tests.test_hdprovi_v2 import _make_adata

ORACLE_CHECKPOINT = Path(__file__).with_name("legacy_oracle") / "d8c8e997" / "mrtotalvi" / "checkpoint"


def _trained_model(tmp_path, name):
    adata = _make_adata(n_samples=3)
    model = HDProVI(adata, sample_key="sample", n_latent=3, n_latent_u=2)
    model.train(max_epochs=1, accelerator="cpu", batch_size=64, early_stopping=False)
    path = tmp_path / name
    model.save(path, save_anndata=False)
    return model, adata, path


def _set_model_name(path, name):
    saved = torch.load(path / "model.pt", weights_only=False)
    saved["attr_dict"]["registry_"]["model_name"] = name
    torch.save(saved, path / "model.pt")


def _model_name(path):
    return torch.load(path / "model.pt", weights_only=False)["attr_dict"]["registry_"]["model_name"]


def test_oracle_checkpoint_from_the_old_package_loads():
    model = HDProVI.load(ORACLE_CHECKPOINT, accelerator="cpu")
    assert isinstance(model, HDProVI)


def test_renamed_checkpoint_loads_bitwise_identical(tmp_path):
    original, adata, path = _trained_model(tmp_path, "orig")
    _set_model_name(path, "MrTotalVI")
    reloaded = HDProVI.load(path, adata=adata, accelerator="cpu")

    original_state = original.module.state_dict()
    reloaded_state = reloaded.module.state_dict()
    assert original_state.keys() == reloaded_state.keys()
    assert all(torch.equal(original_state[key], reloaded_state[key]) for key in original_state)
    assert np.array_equal(
        original.get_latent_representation(give_mean=True),
        reloaded.get_latent_representation(give_mean=True),
    )

    # Saving the reloaded model writes the new class name.
    resaved = tmp_path / "resaved"
    reloaded.save(resaved, save_anndata=False)
    assert _model_name(resaved) == "HDProVI"


def test_other_class_names_are_still_rejected(tmp_path):
    _, adata, path = _trained_model(tmp_path, "totalvi")
    _set_model_name(path, "TOTALVI")
    with pytest.raises(ValueError, match="different class"):
        HDProVI.load(path, adata=adata, accelerator="cpu")


def test_caller_allowed_list_is_kept_and_not_mutated(tmp_path):
    _, adata, path = _trained_model(tmp_path, "allowed")
    allowed = ["SomethingElse"]

    _set_model_name(path, "MrTotalVI")
    assert isinstance(
        HDProVI.load(path, adata=adata, accelerator="cpu", allowed_classes_names_list=allowed),
        HDProVI,
    )
    _set_model_name(path, "SomethingElse")
    assert isinstance(
        HDProVI.load(path, adata=adata, accelerator="cpu", allowed_classes_names_list=allowed),
        HDProVI,
    )
    assert allowed == ["SomethingElse"]


def test_checkpoint_with_a_pickled_old_ambient_profile_loads(tmp_path):
    """A checkpoint saved by the old package pickles mrtotalvi._ambient.AmbientProfile; load must resolve it."""
    import importlib
    import sys

    from hdprovi import _ambient
    from hdprovi.preprocessing import estimate_adt_ambient
    from tests._simulate_adt import simulate_citeseq

    adata, _, empties = simulate_citeseq(seed=0, cells_per_donor=20, n_empty=400)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(adata, sample_key="donor", n_latent=4, protein_noise_model="ambient", ambient_profile=profile)
    model.is_trained_ = True
    # Save under the old module path: the pickle names mrtotalvi._ambient while the alias exists, and the alias is removed again.
    sys.modules["mrtotalvi"] = importlib.import_module("hdprovi")
    sys.modules["mrtotalvi._ambient"] = _ambient
    _ambient.AmbientProfile.__module__ = "mrtotalvi._ambient"
    try:
        model.save(tmp_path / "old", save_anndata=False)
    finally:
        _ambient.AmbientProfile.__module__ = "hdprovi._ambient"
        del sys.modules["mrtotalvi"], sys.modules["mrtotalvi._ambient"]
    with pytest.raises(ModuleNotFoundError, match="mrtotalvi"):
        torch.load(tmp_path / "old" / "model.pt", weights_only=False)
    # A checkout folder named like the old package can leave an empty namespace module behind; compare against it.
    leftover = {name for name in sys.modules if name.split(".")[0] == "mrtotalvi"}

    reloaded = HDProVI.load(tmp_path / "old", adata=adata, accelerator="cpu")
    assert isinstance(reloaded, HDProVI)
    assert {
        name for name in sys.modules if name.split(".")[0] == "mrtotalvi"
    } == leftover  # the alias lives only inside load
