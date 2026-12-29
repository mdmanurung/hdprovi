"""Regression tests for ambient_burden_prior configuration."""

from __future__ import annotations

import pytest

from hdprovi import HDProVI, estimate_adt_ambient_per_sample


def _cohort():
    from tests.conftest import _build_multidonor_citeseq

    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    ambient = estimate_adt_ambient_per_sample(
        {s: fx["lanes"][s] for s in sorted(fx["lanes"])},
        adt_features=fx["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    return fx, adata, ambient


def _model(adata, ambient, fx, **kwargs):
    return HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=fx["isotype_names"],
        n_latent=8,
        n_latent_u=6,
        n_latent_sample=4,
        **kwargs,
    )


def test_burden_prior_default_and_opt_in_are_stored():
    """Default ambient_burden_prior has width 2.0; opt-in width is preserved."""
    fx, adata, ambient = _cohort()
    model = _model(adata, ambient, fx)
    assert model.module.ambient_burden_prior_scale == pytest.approx(2.0)

    opt_in = _model(adata, ambient, fx, ambient_burden_prior=(0.0, 0.25))
    assert opt_in.module.ambient_burden_prior_scale == pytest.approx(0.25)
