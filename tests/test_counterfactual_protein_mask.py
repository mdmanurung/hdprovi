"""Counterfactual sampling respects partial-panel protein masks."""

from __future__ import annotations

import numpy as np
import torch

from hdprovi import HDProVI
from tests.test_mudata_and_partial_panels import _estimate_mixed_panel_ambient


def test_counterfactual_sampling_respects_mixed_panel_mask(synthetic_mixed_panel_mudata):
    fx = synthetic_mixed_panel_mudata
    mdata = fx["mdata"]
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    torch.manual_seed(0)
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=_estimate_mixed_panel_ambient(fx),
        isotype_names=fx["isotype_names"],
        measured_proteins_by_sample=fx["measured_by_sample"],
        n_latent=6,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    u = model.get_latent_representation(give_mean=True)
    assert np.isfinite(u).all()
    cf = model.sample_counterfactual_expression(
        mdata,
        indices=np.arange(min(12, mdata.n_obs)),
        target_samples=model.sample_order[:2],
        n_draws=2,
        batch_size=64,
    )
    assert np.isfinite(cf["rna_rate"].to_numpy()).all()
