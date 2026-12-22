"""Counterfactual u encoding applies the same protein mask as training (review finding A1)."""

from __future__ import annotations

import numpy as np
import torch

from hdprovi import HDProVI
from hdprovi.model._counterfactual import _encode_u_params
from tests.test_mudata_and_partial_panels import _estimate_mixed_panel_ambient


def test_counterfactual_u_matches_latent_getter_on_mixed_panel(synthetic_mixed_panel_mudata):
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
        hierarchy_mode="centered_v2",
        use_map=True,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    # reference: the training-path encoder output (posterior mean of u)
    u_getter = model.get_latent_representation(give_mean=True)
    loc, _, _ = _encode_u_params(model, mdata, np.arange(mdata.n_obs), batch_size=64)
    samples = mdata["rna"].obs["sample"].astype(str).to_numpy()
    # full-panel, partial-panel and RNA-only donors must all match, not only full-panel ones
    for sample in np.unique(samples):
        rows = samples == sample
        np.testing.assert_allclose(loc[rows], u_getter[rows], atol=1e-5, err_msg=sample)
