"""The package's own default model: one run from setup to load, and outputs frozen in tests/data."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import scvi
import torch

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

pytestmark = pytest.mark.package_default

GOLDEN = Path(__file__).parent / "data" / "default_model_golden.npz"
# Wide enough for another CPU or torch patch release, narrow enough to catch a changed decoder term.
RTOL = 0.02


@pytest.fixture(scope="module")
def data():
    adata, _, empties = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    return adata, profile


def _fit(data, **train):
    adata, profile = data
    scvi.settings.seed = 0
    model = HDProVI(adata, sample_key="donor", ambient_profile=profile, isotype_names=ISOTYPES)
    model.train(accelerator="cpu", enable_progress_bar=False, **train)
    return model


def _outputs(model):
    scvi.settings.seed = 0
    parts = model.get_protein_noise_decomposition(n_draws=5)
    out = {key: parts[key].mean(axis=0).to_numpy() for key in ("native", "native_posterior", "ambient", "nonspecific")}
    # mean pairwise distances do not depend on the sign or rotation of a latent axis
    for name, give_z in (("u", False), ("z", True)):
        latent = model.get_latent_representation(give_z=give_z)
        out[name] = np.atleast_1d(np.linalg.norm(latent[:, None] - latent[None], axis=-1).mean())
    out["elbo"] = np.atleast_1d(float(model.get_elbo()))
    return out


def test_default_model_matches_frozen_outputs(data):
    """Two epochs of the default model. Rewrite the file with HDPROVI_UPDATE_GOLDEN=1 after an intended change."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        got = _outputs(_fit(data, max_epochs=2))
    finally:
        torch.set_num_threads(threads)
    if os.environ.get("HDPROVI_UPDATE_GOLDEN"):
        np.savez(GOLDEN, **got)
    want = np.load(GOLDEN)
    assert set(want.files) == set(got)
    for key in want.files:
        np.testing.assert_allclose(got[key], want[key], rtol=RTOL, atol=1e-3, err_msg=key)


def test_default_arguments_run_from_setup_to_load(data, tmp_path):
    """Only required arguments; no KL warm-up warning."""
    with pytest.warns(UserWarning) as caught:
        model = _fit(data)
        model.differential_expression(
            group1=[model.sample_order[0], model.sample_order[1]],
            group2=[model.sample_order[2], model.sample_order[3]],
            n_bootstrap=20,
        )
    messages = [str(w.message) for w in caught]
    assert not any("KL warm-up needs" in m for m in messages)
    assert any("donors. With fewer than 8 per group" in m for m in messages)
    assert any("tested on data sets above 5000 cells" in m for m in messages)
    assert model.trainer.max_epochs == 150
    assert float(model.history["kl_weight"].iloc[-1, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="max_gb"):
        model.get_feature_correlation_matrix(max_gb=1e-6)
    model.save(tmp_path / "m", overwrite=True)
    loaded = HDProVI.load(tmp_path / "m", adata=model.adata, accelerator="cpu")
    np.testing.assert_allclose(loaded.get_latent_representation(), model.get_latent_representation(), rtol=1e-5)
