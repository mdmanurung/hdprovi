"""get_rna_posterior: the Gamma posterior of the RNA rate given the decoder and the cell's count."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hdprovi import HDProVI
from tests._simulate_adt import simulate_citeseq


@pytest.fixture(scope="module")
def fitted():
    adata, _, _ = simulate_citeseq(seed=0, cells_per_donor=30, n_empty=800)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    torch.manual_seed(0)
    model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi", n_latent=4)
    model.is_trained_ = True
    return model, adata


def test_mean_lies_between_decoder_and_count(fitted):
    model, adata = fitted
    out = model.get_rna_posterior(n_draws=1, random_state=3)
    x = np.asarray(adata.X)
    # The posterior mean is a weighted average of the count and the decoder's mean, so it moves with the count
    high, low = x > np.quantile(x, 0.95, axis=0), x == 0
    decoded = model.get_normalized_expression(n_samples=25, library_size=1)[0].to_numpy() * x.sum(1, keepdims=True)
    assert (out["mean"].to_numpy()[high & (x > 3 * decoded)] < x[high & (x > 3 * decoded)]).all()
    assert (out["mean"].to_numpy()[low] > 0).all()
    gap = out["mean"].to_numpy() - decoded
    assert gap[high].mean() > 0 > gap[low].mean()


def test_matches_the_closed_form(fitted):
    """With one latent draw the output is one Gamma law, computed here from the module outputs."""
    model, adata = fitted
    module = model.module.eval()
    out = model.get_rna_posterior(indices=np.arange(20), n_draws=1, random_state=5, batch_size=20)
    torch.manual_seed(5)  # before the loader, which draws a number of its own
    tensors = next(iter(model._make_data_loader(adata=adata, indices=np.arange(20), batch_size=20)))
    with torch.inference_mode():
        inf = module.inference(**module._get_inference_input(tensors), n_samples=1)
        px = module.generative(**module._get_generative_input(tensors, inf))["px_"]
    x, theta, mean = tensors["X"].numpy(), px["r"].numpy(), px["rate"].numpy()
    weight = mean / (theta + mean)  # weight of the count against the decoder's mean
    np.testing.assert_allclose(out["mean"].to_numpy(), weight * x + (1 - weight) * mean, rtol=1e-4)


def test_interval_and_log_moments_are_consistent(fitted):
    model, _ = fitted
    wide = model.get_rna_posterior(n_draws=5, credible_mass=0.95)
    narrow = model.get_rna_posterior(n_draws=5, credible_mass=0.5)
    assert (wide["lower"] <= narrow["lower"]).all(axis=None)
    assert (wide["upper"] >= narrow["upper"]).all(axis=None)
    assert (wide["log_sd"] > 0).all(axis=None)
    # Jensen: the mean of the log lies below the log of the mean
    assert (wide["log_mean"] < np.log(wide["mean"]) + 1e-5).all(axis=None)


def test_interval_covers_rates_drawn_from_the_model(fitted):
    """Rates drawn from the prior, then counted, fall in the interval at the stated rate."""
    model, adata = fitted
    prior = model.get_normalized_expression(n_samples=25, library_size=1)[0].to_numpy()
    theta = torch.exp(model.module.px_r).detach().numpy()
    rng = np.random.default_rng(0)
    mean = prior * np.asarray(adata.X).sum(1, keepdims=True)
    rate = rng.gamma(theta, mean / theta)
    x = rng.poisson(rate)
    shape, inv = theta + x, theta / mean + 1
    from scipy.stats import gamma

    lo, hi = gamma.ppf([0.05, 0.95], shape[..., None], scale=1 / inv[..., None]).transpose(2, 0, 1)
    assert 0.88 < ((rate >= lo) & (rate <= hi)).mean() < 0.92


def test_library_size_genes_order_and_random_state(fitted):
    model, adata = fitted
    genes = [adata.var_names[5], adata.var_names[1]]
    cells = np.array([7, 2, 11])
    state = torch.get_rng_state()
    out = model.get_rna_posterior(indices=cells, gene_list=genes, n_draws=2)
    assert torch.equal(state, torch.get_rng_state())
    again = model.get_rna_posterior(indices=cells, gene_list=genes, n_draws=2)
    assert list(out["mean"].columns) == genes
    assert list(out["mean"].index) == list(adata.obs_names[cells])
    np.testing.assert_array_equal(out["upper"], again["upper"])
    scaled = model.get_rna_posterior(indices=cells, gene_list=genes, n_draws=2, library_size=1e4)
    total = np.asarray(adata.X)[cells].sum(1, keepdims=True)
    for key in ("mean", "lower", "upper"):
        np.testing.assert_allclose(scaled[key], out[key] * 1e4 / total, rtol=1e-4)
    np.testing.assert_allclose(scaled["log_mean"], out["log_mean"] + np.log(1e4 / total), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "kwargs", [{"n_draws": 0}, {"credible_mass": 1.0}, {"library_size": 0}, {"gene_list": ["not_a_gene"]}]
)
def test_bad_arguments_raise(fitted, kwargs):
    with pytest.raises(ValueError):
        fitted[0].get_rna_posterior(**kwargs)


def test_zinb_raises():
    adata, _, _ = simulate_citeseq(seed=0, cells_per_donor=10, n_empty=100)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor")
    model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi", gene_likelihood="zinb", n_latent=4)
    model.is_trained_ = True
    with pytest.raises(NotImplementedError, match="nb"):
        model.get_rna_posterior()
