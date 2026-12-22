"""Regression tests: ambient protein must not drift into the native component on long fits.

On the 8-donor cohort, P_2 and P_3 carry 4x ambient in treated donors and no native effect.
With the default settings a 400-epoch fit (the scvi epoch default for <= 20k cells) calls
both proteins DE (a known limit, strict xfail); the opt-in ``ambient_efficiency="observed"``
with a ``(0.0, 0.25)`` burden prior does not.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hdprovi import HDProVI, estimate_adt_ambient_per_sample
from hdprovi.model._hdprovi import _LOADING_CHECKPOINT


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
        hierarchy_mode="centered_v2",
        u_encoder_mode="sample_blind",
        z_u_prior_scale=0.0,
        n_latent=8,
        n_latent_u=6,
        n_latent_sample=4,
        **kwargs,
    )


def test_defaults_stay_scaled_and_opt_in_settings_are_stored():
    """Defaults keep the pre-2.0 ambient (scaled, prior width 2.0); the drift fix is opt-in and saved."""
    fx, adata, ambient = _cohort()
    model = _model(adata, ambient, fx)
    assert model.module.ambient_efficiency == "scaled"
    assert model.module.ambient_burden_prior_scale == pytest.approx(2.0)
    assert model.init_params_["non_kwargs"]["ambient_efficiency"] == "scaled"

    opt_in = _model(adata, ambient, fx, ambient_burden_prior=(0.0, 0.25), ambient_efficiency="observed")
    assert opt_in.module.ambient_efficiency == "observed"
    assert opt_in.module.ambient_burden_prior_scale == pytest.approx(0.25)


def test_checkpoint_without_option_keeps_scaled_ambient():
    """A checkpoint saved before the option existed decodes as it was trained."""
    fx, adata, ambient = _cohort()
    token = _LOADING_CHECKPOINT.set(True)
    try:
        model = _model(adata, ambient, fx)
    finally:
        _LOADING_CHECKPOINT.reset(token)
    assert model.module.ambient_efficiency == "scaled"


@pytest.mark.slow
@pytest.mark.parametrize(
    "settings",
    [
        pytest.param({"ambient_efficiency": "observed", "ambient_burden_prior": (0.0, 0.25)}, id="opt-in"),
        pytest.param(
            {},
            id="defaults",
            marks=pytest.mark.xfail(strict=True, reason="known limit: ambient drifts into native on long fits"),
        ),
    ],
)
def test_long_fit_does_not_call_ambient_confounded_proteins(settings):
    """At 400 epochs, P_2/P_3 (ambient only) are not called; planted P_0, P_1, P_7 still are."""
    import scvi

    scvi.settings.seed = 0
    fx, adata, ambient = _cohort()
    model = _model(adata, ambient, fx, **settings)
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.train(max_epochs=400, accelerator="cpu", batch_size=64, n_epochs_kl_warmup=20)
    finally:
        torch.set_num_threads(n_threads)
    prot = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        cell_type_key="cell_type",
        cell_type="T_cell",
        n_bootstrap=400,
        delta=0.5,
        protein_pseudocount=1.0,
        switched_off_proteins=["P_8"],
        random_state=0,
    )["protein"]
    for p in fx["truth"]["ambient_confounded_proteins"]:
        assert not bool(prot.loc[p, "is_de_fdr"]), f"{p} has no native effect but was called"
        assert abs(float(prot.loc[p, "lfc_mean"])) < 0.6
    assert np.all(prot.loc[fx["truth"]["de_proteins_t_cell"], "lfc_mean"].to_numpy() > 0.8)
