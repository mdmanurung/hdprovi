"""Unsupported inherited paths must fail loudly, not silently or obscurely."""

from __future__ import annotations

import pytest
import scvi

from hdprovi import HDProVI

SETUP = {
    "protein_expression_obsm_key": "protein_expression",
    "sample_key": "sample",
    "batch_key": "batch",
}


def _adata(n_samples: int = 4):
    adata = scvi.data.synthetic_iid()
    adata.obs["sample"] = [f"s{i % n_samples}" for i in range(adata.n_obs)]
    return adata


def _trained(tmp_path=None):
    adata = _adata()
    HDProVI.setup_anndata(adata, **SETUP)
    model = HDProVI(adata, sample_key="sample", n_latent=10)
    model.train(max_epochs=1, accelerator="cpu")
    return model, adata


def test_minify_adata_is_rejected():
    # Before the fix: KeyError 'X_latent_qzm' from scvi internals.
    model, _ = _trained()
    with pytest.raises(NotImplementedError, match=r"docs/guides/mudata_and_query\.md"):
        model.minify_adata()


def test_gene_label_dispersion_is_rejected_at_construction():
    # Before the fix this built, then training raised
    # AttributeError "'NoneType' object has no attribute 'squeeze'".
    adata = _adata()
    HDProVI.setup_anndata(adata, **SETUP)
    with pytest.raises(ValueError, match="gene-label"):
        HDProVI(adata, sample_key="sample", gene_dispersion="gene-label")


def test_protein_label_dispersion_is_rejected_at_construction():
    # Before the fix this built a (n_proteins, 0) dispersion, then the first forward
    # pass raised AttributeError "'NoneType' object has no attribute 'squeeze'".
    adata = _adata()
    HDProVI.setup_anndata(adata, **SETUP)
    with pytest.raises(ValueError, match="protein-label"):
        HDProVI(adata, sample_key="sample", protein_dispersion="protein-label")


def test_get_likelihood_parameters_names_the_supported_calls():
    with pytest.raises(NotImplementedError, match="get_protein_noise_decomposition"):
        HDProVI.get_likelihood_parameters(None)
