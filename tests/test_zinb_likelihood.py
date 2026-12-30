"""Regression tests for ZINB counterfactual decoding and posterior predictive sampling."""

from __future__ import annotations

import torch

from hdprovi import HDProVI
from tests.test_hdprovi_v2 import _make_adata


def _make_model(gene_likelihood: str):
    adata = _make_adata(n_samples=3)
    model = HDProVI(
        adata,
        sample_key="sample",
        n_latent=3,
        n_latent_u=2,
        gene_likelihood=gene_likelihood,
    )
    model.is_trained_ = True
    return model, adata


def _fix_dropout(model, logit: float) -> None:
    head = model.module.decoder.px_dropout_decoder_gene
    for layer in head.modules():
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.constant_(layer.bias, logit)


def test_zinb_sampler_draws_match_expected_count():
    """HDProVAE.sample draws ZINB, so the draw mean follows (1 - p_zero) * rate."""
    model, adata = _make_model("zinb")
    _fix_dropout(model, 0.0)
    module = model.module
    module.eval()
    tensors = next(iter(model._make_data_loader(adata=adata, indices=[0, 1], batch_size=2)))
    n_samples = 4000
    torch.manual_seed(0)
    _, generative = module.forward(tensors, inference_kwargs={"n_samples": n_samples}, compute_loss=False)
    expected = (0.5 * generative["px_"]["rate"]).sum().item() / n_samples
    torch.manual_seed(0)
    rna, _ = module.sample(tensors, n_samples=n_samples)
    observed = rna.sum().item() / n_samples
    assert abs(observed - expected) < 0.05 * expected
