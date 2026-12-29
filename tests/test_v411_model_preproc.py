"""Regression tests for v4.1.1 core model, sparse MuData, and preprocessing fixes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from anndata import AnnData
from mudata import MuData

from hdprovi import (
    AmbientProfileError,
    HDProVI,
    LaneAmbientInput,
    estimate_adt_ambient,
    estimate_rna_ambient_per_sample,
)
from hdprovi.module._hdprovae import HDProVAE


def test_p0_1_bright_expresser_posterior_no_tail_inversion():
    """Bright expressers retain high P(fg | y) across large y while negative aggregates stay suppressed."""
    mu_bg = torch.tensor([5.0], dtype=torch.float64)
    mu_fg = torch.tensor([50.0], dtype=torch.float64)
    pi_bg_pos = torch.tensor([0.10], dtype=torch.float64)  # pi_fg = 0.90

    for theta_val in (1.0, 5.0, 10.0, 20.0):
        theta = torch.tensor([theta_val], dtype=torch.float64)
        for y_val in (50.0, 100.0, 200.0, 400.0, 1000.0):
            y = torch.tensor([y_val], dtype=torch.float64)
            p_fg = HDProVAE._bayes_posterior_positivity(y, mu_bg, mu_fg, pi_bg_pos, theta, outlier_bg_prob=0.01)
            assert float(p_fg.item()) >= 0.85, (
                f"Tail inversion for theta={theta_val}, y={y_val}: P(fg|y)={p_fg.item():.4f}"
            )

    # Negative cell with an extreme antibody aggregate spike (pi_fg = 0.01, y = 500)
    p_agg = HDProVAE._bayes_posterior_positivity(
        torch.tensor([500.0], dtype=torch.float64),
        torch.tensor([2.0], dtype=torch.float64),
        torch.tensor([50.0], dtype=torch.float64),
        torch.tensor([0.99], dtype=torch.float64),
        torch.tensor([10.0], dtype=torch.float64),
        outlier_bg_prob=0.01,
    )
    assert float(p_agg.item()) <= 0.05


def test_p0_3_sparse_mudata_zero_count_protein_no_index_error():
    """Sparse MuData prot.X with a 0-count protein in one batch initializes and runs without IndexError."""
    rng = np.random.default_rng(7)
    n_cells = 48
    n_genes = 20
    n_prots = 8
    rna_x = sp.csr_matrix(rng.poisson(4, size=(n_cells, n_genes)).astype(np.float32))
    prot_arr = rng.poisson(6, size=(n_cells, n_prots)).astype(np.float32)
    batch = np.array(["b0"] * 24 + ["b1"] * 24)
    sample = np.array(["s0"] * 12 + ["s1"] * 12 + ["s2"] * 12 + ["s3"] * 12)
    # Zero out one non-isotype antibody in batch b0 so scvi creates a (1, P) mask for sparse prot.X.
    prot_arr[:24, 0] = 0.0
    prot_x = sp.csr_matrix(prot_arr)

    obs = pd.DataFrame({"sample": sample, "batch": batch}, index=[f"c{i}" for i in range(n_cells)])
    rna = AnnData(X=rna_x, obs=obs.copy(), var=pd.DataFrame(index=[f"G{i}" for i in range(n_genes)]))
    prot = AnnData(
        X=prot_x,
        obs=obs.copy(),
        var=pd.DataFrame(index=[f"P{i}" for i in range(6)] + ["Iso1", "Iso2"]),
    )
    mdata = MuData({"rna": rna, "prot": prot})
    mdata.obs["sample"] = sample
    mdata.obs["batch"] = batch

    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="totalvi",
        n_latent=4,
        n_latent_u=2,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=24, early_stopping=False, enable_progress_bar=False)
    rna_norm, prot_norm = model.get_normalized_expression()
    assert rna_norm.shape == (n_cells, n_genes)
    assert prot_norm.shape == (n_cells, n_prots)
    bc = model.get_batch_corrected_counts()
    assert bc["protein"].shape == (n_cells, n_prots)


def test_p0_4_lane_ambient_input_excludes_adt_in_rna_soup_and_pooled_fallback():
    """Combined RNA+ADT LaneAmbientInput strips adt_features, keeps gene_ids, and supports pooled fallback."""
    n_genes = 18
    n_prots = 6
    gene_names = [f"G{i}" for i in range(n_genes)]
    prot_names = [f"AB_{i}" for i in range(n_prots)]
    feature_names = gene_names + prot_names
    feature_ids = [f"ENSG{i:06d}" for i in range(n_genes)] + [f"ADT_{i}" for i in range(n_prots)]

    def _make_lane(seed: int) -> LaneAmbientInput:
        r = np.random.default_rng(seed)
        n_cells, n_empty = 80, 160
        raw_bc = [f"bc_{i}" for i in range(n_cells + n_empty)]
        cell_bc = raw_bc[:n_cells]
        # Give ADT huge counts in empty droplets so failure to exclude ADT would dominate RNA soup.
        # Keep cell RNA totals well above empty RNA totals so empty droplets fall in [min_empty, med_cell/10].
        rna_cells = r.poisson(25.0, size=(n_cells, n_genes))
        rna_empty = r.poisson(1.0, size=(n_empty, n_genes))
        adt_cells = r.poisson(50.0, size=(n_cells, n_prots))
        adt_empty = r.poisson(200.0, size=(n_empty, n_prots))
        mat = np.vstack([np.hstack([rna_cells, adt_cells]), np.hstack([rna_empty, adt_empty])])
        return LaneAmbientInput(
            raw_counts=sp.csr_matrix(mat, dtype=np.float32),
            raw_barcodes=raw_bc,
            cell_barcodes=cell_bc,
            feature_names=feature_names,
            adt_features=prot_names,
            gene_ids=feature_ids,
        )

    lane0 = _make_lane(1)
    lane1 = _make_lane(2)
    prof = estimate_rna_ambient_per_sample({"b0": lane0, "b1": lane1}, min_empty_counts=5)
    assert list(prof.gene_names) == gene_names
    assert prof.gene_ids == [f"ENSG{i:06d}" for i in range(n_genes)]
    assert not any(p in prof.gene_names for p in prot_names)
    np.testing.assert_allclose(prof.profile.sum(axis=1), 1.0, atol=1e-6)

    # Missing lane raises by default, fills cleanly with pooled fallback when opted in.
    with pytest.raises(AmbientProfileError, match="missing_lane_fallback='pooled'"):
        estimate_rna_ambient_per_sample({"b0": lane0, "b1": None}, min_empty_counts=5)

    with pytest.warns(UserWarning, match="pooled"):
        prof_fb = estimate_rna_ambient_per_sample(
            {"b0": lane0, "b1": lane1, "b2": None},
            min_empty_counts=5,
            missing_lane_fallback="pooled",
        )
    assert list(prof_fb.index or ()) == ["b0", "b1", "b2"]
    assert prof_fb.settings.get("fallback_lanes") == ["b2"]
    np.testing.assert_allclose(prof_fb.profile.sum(axis=1), 1.0, atol=1e-6)


def test_p0_6b_persistent_batch_protein_mask_and_legacy_state_dict_compat(tmp_path):
    """_batch_protein_mask persists in state_dict while state_dicts missing it still load cleanly."""
    rng = np.random.default_rng(21)
    n_cells = 48
    obs = pd.DataFrame(
        {"sample": ["s0"] * 24 + ["s1"] * 24, "batch": ["b0"] * 24 + ["b1"] * 24},
        index=[f"c{i}" for i in range(n_cells)],
    )
    prot_df = pd.DataFrame(
        rng.poisson(5, size=(n_cells, 6)).astype(np.float32),
        index=obs.index,
        columns=[f"P{i}" for i in range(6)],
    )
    prot_df.iloc[:24, 0] = 0.0
    adata = AnnData(
        X=sp.csr_matrix(rng.poisson(4, size=(n_cells, 16)).astype(np.float32)),
        obs=obs,
        var=pd.DataFrame(index=[f"G{i}" for i in range(16)]),
        obsm={"protein": prot_df},
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=2)
    state = model.module.state_dict()
    assert "_batch_protein_mask" in state
    assert model.n_obs_per_batch_ == [24.0, 24.0]

    # Backward-compat: loading a legacy state_dict without _batch_protein_mask must succeed strictly.
    legacy_state = {k: v for k, v in state.items() if k != "_batch_protein_mask"}
    model.module.load_state_dict(legacy_state, strict=True)

    # Save and reload onto a single-batch subset preserves n_obs_per_batch and _batch_protein_mask.
    model.is_trained_ = True
    save_dir = tmp_path / "ckpt_partial"
    model.save(save_dir, save_anndata=False)
    sub = adata[adata.obs["batch"] == "b1"].copy()
    reloaded = HDProVI.load(save_dir, adata=sub, accelerator="cpu")
    assert torch.equal(reloaded.module._batch_protein_mask, model.module._batch_protein_mask)
    assert torch.equal(reloaded.module.n_obs_per_batch, model.module.n_obs_per_batch)


def test_hygiene_validate_args_restored_and_ambient_csr_array_and_error_msg():
    """Distribution._validate_args stays intact after failed train(); estimate_adt_ambient handles csr_array."""
    rng = np.random.default_rng(5)
    n_cells, n_empty = 30, 80
    raw = sp.csr_array(rng.poisson(3, size=(n_cells + n_empty, 10)).astype(np.float32))
    raw_bc = [f"b{i}" for i in range(n_cells + n_empty)]
    feats = [f"P{i}" for i in range(10)]
    prof = estimate_adt_ambient(raw, raw_bc, raw_bc[:n_cells], feats, method="umi_window", umi_bounds=(1, 500))
    assert prof.profile.shape == (10,)

    # scAR failure on tiny ADT-only matrix must not mention locked prob=0.995.
    with pytest.raises(AmbientProfileError) as exc_info:
        estimate_adt_ambient(
            sp.csr_matrix(rng.poisson(100, size=(n_cells + n_empty, 3)).astype(np.float32)),
            raw_bc,
            raw_bc[:n_cells],
            ["P0", "P1", "P2"],
            method="scar",
        )
    assert "prob=" not in str(exc_info.value)

    # Distribution._validate_args must not leak False if train() errors out before super().train().
    orig_flag = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(True)
    try:
        obs = pd.DataFrame({"sample": ["s0"] * 15 + ["s1"] * 15, "batch": ["b0"] * 30}, index=raw_bc[:30])
        ad = AnnData(
            X=sp.csr_matrix(rng.poisson(4, size=(30, 12)).astype(np.float32)),
            obs=obs,
            var=pd.DataFrame(index=[f"G{i}" for i in range(12)]),
            obsm={"protein": pd.DataFrame(rng.poisson(5, size=(30, 4)).astype(np.float32), index=obs.index)},
        )
        HDProVI.setup_anndata(ad, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
        m = HDProVI(ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=2)
        with pytest.raises(ValueError):
            m.train(max_epochs=1, train_size=2.0, accelerator="cpu")
        assert torch.distributions.Distribution._validate_args is True
    finally:
        torch.distributions.Distribution.set_default_validate_args(orig_flag)
