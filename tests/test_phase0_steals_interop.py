"""Regression tests for Phase 0 ecosystem interop fixes (A3, A4) and diagnostics (C1, C3)."""

from __future__ import annotations

import warnings

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

from hdprovi import (
    AmbientProfile,
    HDProVI,
    evaluate_modality_alignment,
    latent_active_units,
)
from hdprovi.model._migration import (
    AMBIENT_FILENAME,
    MASK_FILENAME,
    META_FILENAME,
    RNA_AMBIENT_FILENAME,
)
from hdprovi.module._hdprovae import residual_collapse_metrics


def _make_toy_citeseq(seed: int = 0, n_cells: int = 90) -> tuple[ad.AnnData, AmbientProfile, list[str]]:
    rng = np.random.default_rng(seed)
    n_genes = 24
    n_prot = 6
    genes = [f"G{i}" for i in range(n_genes)]
    prots = ["CD3", "CD4", "CD8", "CD19", "Iso1", "Iso2"]
    samples = np.repeat(["s0", "s1", "s2"], n_cells // 3)
    batches = np.where(samples == "s2", "b1", "b0")
    ct = np.where(np.arange(n_cells) % 2 == 0, "T", "B")

    X = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)
    Y = rng.poisson(2.0, size=(n_cells, n_prot)).astype(np.float32)
    Y[ct == "T", 0] += rng.poisson(20.0, size=(ct == "T").sum())
    Y[ct == "B", 3] += rng.poisson(20.0, size=(ct == "B").sum())

    obs = pd.DataFrame(
        {"sample": samples, "batch": batches, "cell_type": ct},
        index=[f"c{i}" for i in range(n_cells)],
    )
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=obs,
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["protein"] = pd.DataFrame(Y, index=obs.index, columns=prots)
    prof = np.ones(n_prot, dtype=np.float64) / n_prot
    amb = AmbientProfile(
        feature_names=prots,
        profile=prof,
        log1p_mean=np.zeros(n_prot, dtype=np.float64),
        log1p_sd=np.ones(n_prot, dtype=np.float64),
        dsb_log_mean=np.zeros(n_prot, dtype=np.float64),
        dsb_log_sd=np.ones(n_prot, dtype=np.float64),
        n_cell_free=100,
    )
    return adata, amb, ["Iso1", "Iso2"]


def test_a3_model_pt_sidecar_mirror_survives_hub_sidecar_strip(tmp_path):
    """A3: Deleting all on-disk sidecars (simulating vanilla scvi.hub pull) still reloads ambient_isotype & arches."""
    adata, amb, isos = _make_toy_citeseq(seed=11)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=isos,
    )
    model.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)
    u_before = model.get_latent_representation(adata, give_z=False)

    ckpt = tmp_path / "ckpt"
    model.save(ckpt, overwrite=True)

    # Simulate vanilla scvi.hub.HubModel.pull_from_huggingface_hub dropping all HDProVI sidecars
    for fname in (META_FILENAME, AMBIENT_FILENAME, RNA_AMBIENT_FILENAME, MASK_FILENAME):
        (ckpt / fname).unlink(missing_ok=True)
    assert not (ckpt / META_FILENAME).exists()
    assert not (ckpt / AMBIENT_FILENAME).exists()

    reloaded = HDProVI.load(ckpt, adata=adata, accelerator="cpu")
    assert reloaded.module.protein_noise_model == "ambient_isotype"
    assert reloaded.isotype_names == isos
    np.testing.assert_allclose(reloaded.get_latent_representation(adata, give_z=False), u_before, atol=1e-5)

    # Arches prepare_query_anndata + load_query_data also work from the stripped folder
    q_adata, _, _ = _make_toy_citeseq(seed=12, n_cells=30)
    q_adata.obs["sample"] = "q0"
    q_adata.obs["batch"] = "b0"
    q_prep = HDProVI.prepare_query_anndata(q_adata, ckpt)
    q_model = HDProVI.load_query_data(q_prep, ckpt, ambient_profile=amb, accelerator="cpu")
    assert q_model.module.protein_noise_model == "ambient_isotype"


def test_a4_mudata_populate_layers_and_pseudobulk_int64_and_measured_mask():
    """A4: MuData populate_adata writes canonical modality layers; export_pseudobulk emits int64 + measured_mask."""
    adata, amb, isos = _make_toy_citeseq(seed=21)
    rna_mod = ad.AnnData(X=sp.csr_array(adata.X), obs=adata.obs.copy(), var=adata.var.copy())
    prot_df = adata.obsm["protein"]
    prot_mod = ad.AnnData(
        X=sp.csc_array(prot_df.to_numpy(dtype=np.float32)),
        obs=adata.obs.copy(),
        var=pd.DataFrame(index=prot_df.columns),
    )
    mdata = md.MuData({"rna": rna_mod, "prot": prot_mod})
    mdata.obs = adata.obs.copy()

    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot"},
    )
    assert sp.isspmatrix_csr(mdata.mod["rna"].X)
    assert sp.isspmatrix_csc(mdata.mod["prot"].X)

    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=isos,
    )
    model.train(max_epochs=2, accelerator="cpu", enable_progress_bar=False)

    pop = model.populate_adata(mdata, n_draws=2, drop_isotypes=True, copy=True)
    pm = pop.mod["prot"]
    assert "hdprovi_native" in pm.layers
    assert "hdprovi_positive_prob" in pm.layers
    assert pm.layers["hdprovi_native"].shape == (pop.n_obs, pm.n_vars)
    assert list(pm.var["hdprovi_is_isotype"]) == [False, False, False, False, True, True]
    assert np.isnan(pm.layers["hdprovi_native"][:, 4:]).all()
    assert np.isfinite(pm.layers["hdprovi_native"][:, :4]).all()
    assert "hdprovi_ambient_burden" in pop.obs.columns
    assert "hdprovi_nonspecific_h" in pop.obs.columns
    # Backward compatibility: obsm keys still written by default
    assert "native_posterior" in pop.obsm

    pop_no_obsm = model.populate_adata(mdata, n_draws=2, write_obsm_proteins=False, copy=True)
    assert "native_posterior" not in pop_no_obsm.obsm
    assert "hdprovi_native" in pop_no_obsm.mod["prot"].layers

    pb_map = model.export_pseudobulk(mdata, cell_type_key="cell_type", min_cells=5, n_draws=2, as_mudata=True)
    pb_t = pb_map["T"]
    assert pb_t.mod["protein"].X.dtype == np.int64
    assert pb_t.mod["protein"].layers["raw"].dtype == np.int64
    assert pb_t.mod["protein"].layers["measured_mask"].dtype == bool
    assert pb_t.mod["protein"].layers["measured_mask"].all()
    assert (pb_t.mod["protein"].var["n_measured_samples"] == pb_t.mod["protein"].n_obs).all()


def test_a4_hto_protein_name_warns_non_blocking():
    """A4: Hashtag-like ADT names emit a non-blocking UserWarning at setup time."""
    adata, _, _ = _make_toy_citeseq(seed=31)
    df = adata.obsm["protein"].copy()
    df.columns = ["CD3", "CD4", "CD8", "HTO-1", "Iso1", "Iso2"]
    adata.obsm["protein"] = df
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    assert any("hashtag" in str(w.message).lower() for w in caught)


def test_c1_and_c3_alignment_and_active_unit_diagnostics():
    """C1 & C3: evaluate_modality_alignment, latent_active_units, and residual_collapse_metrics(u=...)."""
    rng = np.random.default_rng(7)
    n = 120
    labels = np.where(np.arange(n) < 60, "T", "B")
    u_a = rng.normal(0.0, 0.3, size=(n, 10))
    u_a[labels == "T", 0] += 3.0
    u_a[labels == "B", 1] += 3.0
    # Perfect-ish alignment vs permuted alignment
    u_b_good = u_a + rng.normal(0.0, 0.05, size=u_a.shape)
    u_b_bad = u_a[rng.permutation(n)]

    res_good = evaluate_modality_alignment(u_a, u_b_good, labels=labels, k=10, recall_k=5)
    res_bad = evaluate_modality_alignment(u_a, u_b_bad, labels=labels, k=10, recall_k=5)
    assert res_good["foscttm"] < 0.02
    assert res_bad["foscttm"] > 0.35
    assert res_good["recall_at_k_a_to_b"] > 0.95
    assert res_good["knn_acc_a_to_b"] > 0.95
    assert res_good["modality_mixing"] > 0.7

    # Active units: 2 active dims, 8 collapsed dims
    u_collapsed = np.zeros((n, 10), dtype=np.float64)
    u_collapsed[:, 0] = rng.normal(0.0, 1.0, size=n)
    u_collapsed[:, 1] = rng.normal(0.0, 1.0, size=n)
    au = latent_active_units(u_collapsed, threshold=0.01)
    assert au["n_active"] == 2
    assert au["n_total"] == 10
    assert 1.5 <= au["effective_rank"] <= 2.2

    eps = torch.randn(32, 8)
    z = torch.randn(32, 8)
    u_t = torch.tensor(u_collapsed[:32], dtype=torch.float32)
    cm = residual_collapse_metrics(eps, z, u_t)
    assert "u_active_units" in cm
    assert float(cm["u_active_units"]) == pytest.approx(2.0)
