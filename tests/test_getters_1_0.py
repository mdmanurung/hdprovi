"""Getter behaviour fixed before 1.0.0: the latent default and five inherited-getter faults."""

from __future__ import annotations

import numpy as np
import pytest
import scvi

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import simulate_citeseq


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


def _fit(sim, **kwargs):
    adata, profile = sim
    adata = adata.copy()
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    if kwargs.get("protein_noise_model", "totalvi") != "totalvi":
        kwargs["ambient_profile"] = profile
    model = HDProVI(adata, sample_key="donor", n_latent=8, n_latent_u=4, **kwargs)
    model.train(max_epochs=1, accelerator="cpu")
    return model, adata


@pytest.fixture(scope="module")
def totalvi(sim):
    return _fit(sim)


@pytest.fixture(scope="module")
def ambient(sim):
    return _fit(sim, protein_noise_model="ambient")


def test_latent_representation_returns_u_by_default(totalvi):
    model, _ = totalvi
    default = model.get_latent_representation()
    assert default.shape[1] == 4
    np.testing.assert_allclose(default, model.get_latent_representation(give_z=False))


@pytest.mark.parametrize("give_mean", [True, False])
def test_latent_library_size_is_the_observed_library(totalvi, give_mean):
    model, adata = totalvi
    got = model.get_latent_library_size(give_mean=give_mean)
    np.testing.assert_allclose(got.ravel(), np.asarray(adata.X.sum(axis=1)).ravel(), rtol=1e-5)


def test_library_size_none_is_the_default_scale(totalvi):
    model, _ = totalvi
    scvi.settings.seed = 0
    rna_none, _ = model.get_normalized_expression(library_size=None)
    scvi.settings.seed = 0
    rna_one, _ = model.get_normalized_expression(library_size=1)
    np.testing.assert_allclose(rna_none, rna_one)


def test_feature_correlation_accepts_one_draw(totalvi):
    model, adata = totalvi
    corr = model.get_feature_correlation_matrix(n_samples=1)
    assert corr.shape[0] == adata.n_vars + adata.obsm["protein"].shape[1]


def test_ambient_denoised_samples_hold_native_counts_only(ambient, monkeypatch):
    model, adata = ambient
    original = model.module.generative

    def without_native(*args, **kwargs):
        out = original(*args, **kwargs)
        out["py_"]["native_mean"] = out["py_"]["native_mean"] * 0.0
        return out

    monkeypatch.setattr(model.module, "generative", without_native)
    samples = model._get_denoised_samples(adata=adata, n_samples=3)
    assert np.all(samples[:, adata.n_vars :, :] == 0)
    assert samples[:, : adata.n_vars, :].sum() > 0


def test_protein_background_mean_averages_draws(totalvi):
    model, adata = totalvi

    def spread(n_samples):
        runs = []
        for seed in range(4):
            scvi.settings.seed = seed
            runs.append(model.get_protein_background_mean(adata, None, 128, n_samples=n_samples))
        return np.stack(runs).std(axis=0).mean()

    assert spread(50) < 0.5 * spread(1)


def test_differential_abundance_accepts_the_sample_key_as_covariate(totalvi):
    model, adata = totalvi
    with pytest.warns(UserWarning, match="discrete"):
        out = model.differential_abundance(sample_cov_keys=["donor"])
    assert "donor_log_probs" in out
