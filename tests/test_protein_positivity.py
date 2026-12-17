"""Phase 2 tests for Bayes posterior protein positivity and gate_proteins()."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import gammaln

from hdprovi import HDProVAE, HDProVI, estimate_adt_ambient_per_sample


def _scipy_nb_logpmf(y: np.ndarray, mu: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Independent closed-form negative binomial log PMF."""
    eps = 1e-8
    log_theta_mu = np.log(theta + mu + eps)
    return (
        theta * (np.log(theta + eps) - log_theta_mu)
        + y * (np.log(mu + eps) - log_theta_mu)
        + gammaln(y + theta)
        - gammaln(theta)
        - gammaln(y + 1.0)
    )


def test_positive_probability_matches_closed_form_bayes_rule():
    """HDProVAE._bayes_posterior_positivity matches closed-form Bayes NB rule to 1e-6."""
    rng = np.random.default_rng(7)
    n_cells, n_prots = 16, 6
    y = rng.poisson(lam=np.array([1.0, 2.0, 30.0, 60.0, 5.0, 10.0])[None, :], size=(n_cells, n_prots)).astype(
        np.float64
    )
    mu_bg = np.full((n_cells, n_prots), 2.0, dtype=np.float64)
    mu_fg = np.tile(np.array([25.0, 25.0, 25.0, 25.0, 2.0, 40.0]), (n_cells, 1))  # col 4 is flat (mu_fg == mu_bg)
    pi = np.full((n_cells, n_prots), 0.6, dtype=np.float64)
    theta = np.array([10.0, 5.0, 15.0, 20.0, 10.0, 8.0], dtype=np.float64)

    got = HDProVAE._bayes_posterior_positivity(
        torch.tensor(y, dtype=torch.float64),
        torch.tensor(mu_bg, dtype=torch.float64),
        torch.tensor(mu_fg, dtype=torch.float64),
        torch.tensor(pi, dtype=torch.float64),
        torch.tensor(theta, dtype=torch.float64),
    ).numpy()

    # Flat protein column (col 4) must be NaN
    assert np.isnan(got[:, 4]).all()

    # Non-flat columns match exact Bayes posterior
    ll_bg = _scipy_nb_logpmf(y, mu_bg, theta[None, :])
    ll_fg = _scipy_nb_logpmf(y, mu_fg, theta[None, :])
    log_num = np.log(1.0 - pi) + ll_fg
    log_den = np.logaddexp(log_num, np.log(pi) + ll_bg)
    expected = np.exp(log_num - log_den)

    non_flat = [0, 1, 2, 3, 5]
    np.testing.assert_allclose(got[:, non_flat], expected[:, non_flat], rtol=1e-6, atol=1e-6)
    # High counts (col 3, y~60 vs bg=2) have posterior near 1; low counts (col 0, y~1 vs bg=2) near 0
    assert float(got[:, 3].mean()) > 0.99
    assert float(got[:, 0].mean()) < 0.15


def test_gate_proteins_and_positive_probability_on_multidonor_cohort(synthetic_multidonor_citeseq):
    """Bayes positive_probability separates true marker+ from marker- cells and gate_proteins works."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    lanes = synthetic_multidonor_citeseq["lanes"]
    isotype_names = synthetic_multidonor_citeseq["isotype_names"]
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    sample_ids = sorted(lanes.keys())

    ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in sample_ids},
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
    )

    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=isotype_names,
        n_latent=6,
        n_latent_u=6,
        n_latent_sample=4,
    )
    model.train(
        max_epochs=60,
        accelerator="cpu",
        batch_size=64,
        check_val_every_n_epoch=20,
        plan_kwargs={"n_epochs_kl_warmup": 20},
    )

    decomp = model.get_protein_noise_decomposition(adata, n_samples=10)
    assert "positive_probability" in decomp
    pos_prob = decomp["positive_probability"]
    fg_prob = decomp["foreground_probability"]

    assert list(pos_prob.columns) == [p for p in adt_features if p not in isotype_names]
    assert np.nanmin(pos_prob.to_numpy()) >= 0.0
    assert np.nanmax(pos_prob.to_numpy()) <= 1.0
    # Bayes posterior given observed y must differ from decoder prior foreground_probability
    assert not np.allclose(
        np.nan_to_num(pos_prob.to_numpy(), nan=-1.0),
        np.nan_to_num(fg_prob.to_numpy(), nan=-1.0),
    )

    # Lineage markers: P_4 (T_cell), P_5 (B_cell), P_6 (Monocyte) have strong positive separation
    ct = adata.obs["cell_type"].astype(str).to_numpy()
    for prot, target_ct in [("P_4", "T_cell"), ("P_5", "B_cell"), ("P_6", "Monocyte")]:
        in_ct = float(pos_prob.loc[ct == target_ct, prot].mean())
        out_ct = float(pos_prob.loc[ct != target_ct, prot].mean())
        assert in_ct > 0.85, f"Expected high positivity for {prot} in {target_ct}, got {in_ct}"
        assert out_ct < 0.25, f"Expected low positivity for {prot} outside {target_ct}, got {out_ct}"

    gates = model.gate_proteins(adata, threshold=0.5, n_samples=10)
    assert all(str(dtype) == "boolean" for dtype in gates.dtypes)
    assert float(gates.loc[ct == "T_cell", "P_4"].mean()) > 0.85
    assert float(gates.loc[ct != "T_cell", "P_4"].mean()) < 0.25

    with pytest.raises(ValueError, match="threshold"):
        model.gate_proteins(adata, threshold=1.5)
    with pytest.raises(ValueError, match="threshold"):
        model.gate_proteins(adata, threshold=float("nan"))
    with pytest.raises(ValueError, match="min_native_counts"):
        model.gate_proteins(adata, min_native_counts=-1.0)
    with pytest.raises(ValueError, match="min_fold_over_background"):
        model.gate_proteins(adata, min_fold_over_background=0.0)

    # Compound effect-size gating suppresses trace positive calls while retaining high-count markers
    gates_strict = model.gate_proteins(
        adata,
        threshold=0.5,
        min_native_counts=5.0,
        min_fold_over_background=2.0,
        n_samples=10,
    )
    assert int(gates_strict.to_numpy(dtype=bool, na_value=False).sum()) <= int(
        gates.to_numpy(dtype=bool, na_value=False).sum()
    )
    assert float(gates_strict.loc[ct == "T_cell", "P_4"].mean()) > 0.70


@pytest.mark.parametrize("mode", ["totalvi", "ambient"])
def test_protein_positivity_across_noise_modes(synthetic_multidonor_citeseq, mode):
    """positive_probability and gate_proteins work in totalvi and ambient modes too."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    lanes = synthetic_multidonor_citeseq["lanes"]
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    sample_ids = sorted(lanes.keys())

    ambient = (
        None
        if mode == "totalvi"
        else estimate_adt_ambient_per_sample(
            {sid: lanes[sid] for sid in sample_ids},
            adt_features=adt_features,
            index_key="sample",
            method="umi_window",
        )
    )
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model=mode,
        ambient_profile=ambient,
        n_latent=4,
        n_latent_u=4,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64)
    decomp = model.get_protein_noise_decomposition(adata, n_samples=3)
    assert "positive_probability" in decomp
    finite_vals = decomp["positive_probability"].to_numpy()
    finite_vals = finite_vals[np.isfinite(finite_vals)]
    assert finite_vals.size > 0
    assert (finite_vals >= 0.0).all() and (finite_vals <= 1.0).all()

    gates = model.gate_proteins(adata, threshold=0.5, n_samples=3)
    assert isinstance(gates, pd.DataFrame)
    assert all(str(dtype) == "boolean" for dtype in gates.dtypes)
