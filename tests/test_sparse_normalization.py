"""Unit, simulated, and real-public-data tests for sparsity-preserving RNA normalization.

Covers:
- Pure-Python Lun-Bach-Marioni pooling-deconvolution size factors (`compute_scran_size_factors`)
- Exact zero-preserving O(nnz) sparse normalizations (`scran_logcounts`, `pf_log1p_pf`, `log1p_cp10k`)
- Integration with `HDProVI.get_batch_corrected_counts(mode="ratio", normalization=...)` and
  `WholeTranscriptomeDecoder.predict(normalization=...)`
- Simulated asymmetric-composition benchmark AND real public Mulè PBMC cohort comparison
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import scvi
from scipy.stats import pearsonr
from sklearn.decomposition import TruncatedSVD

from hdprovi import (
    HDProVI,
    compute_scran_size_factors,
    normalize_sparse_counts,
)

_MULE_H5AD_ENV = os.environ.get("HDPROVI_MULE_H5AD", "")
_MULE_MODEL_ENV = os.environ.get("HDPROVI_MULE_MODEL_DIR", "")
MULE_H5AD = Path(_MULE_H5AD_ENV) if _MULE_H5AD_ENV else None
MULE_MODEL_DIR = Path(_MULE_MODEL_ENV) if _MULE_MODEL_ENV else None


def _simulate_asymmetric_comp_counts(seed: int = 301) -> dict[str, object]:
    """4 cell types where CT_2 has 2.2x true size + 10% genes 10x up; 100 true null HK genes."""
    rng = np.random.default_rng(seed)
    n_cells, n_genes = 1600, 400
    cts = np.repeat(["CT_0", "CT_1", "CT_2", "CT_3"], n_cells // 4)
    ct_sf = {"CT_0": 1.0, "CT_1": 1.15, "CT_2": 2.2, "CT_3": 0.85}
    true_sf = np.array([ct_sf[c] for c in cts], dtype=np.float64) * np.exp(rng.normal(0.0, 0.35, size=n_cells))
    true_sf /= float(np.mean(true_sf))

    base = rng.lognormal(-0.3, 0.8, size=n_genes)
    mu = np.tile(base, (n_cells, 1))
    # 100 housekeeping genes strictly constant across cell types
    mu[:, :100] = rng.lognormal(0.3, 0.5, size=100)[None, :]
    # Lineage markers
    for k, ct_name in enumerate(["CT_0", "CT_1", "CT_2", "CT_3"]):
        sl = slice(100 + 40 * k, 100 + 40 * (k + 1))
        mu[:, sl] *= 0.15
        mu[cts == ct_name, sl] *= 15.0
    # Asymmetric compositional burst in CT_2 (genes 260..309)
    mu[:, 260:310] = 0.2
    mu[cts == "CT_2", 260:310] = 18.0

    theta = 4.0
    gamma_noise = rng.gamma(shape=theta, scale=1.0 / theta, size=mu.shape)
    counts = rng.poisson(mu * true_sf[:, None] * gamma_noise).astype(np.float32)
    return {"counts": sp.csr_matrix(counts), "true_sf": true_sf, "cts": cts}


def test_scran_size_factors_accuracy_invariants_and_edge_cases():
    sim = _simulate_asymmetric_comp_counts(seed=301)
    x = sim["counts"]
    true_sf = sim["true_sf"]
    cts = sim["cts"]
    x_before = x.copy()

    sf_unit = compute_scran_size_factors(x, random_state=0)
    # Non-mutating, mean-1, strictly positive, finite
    assert (x != x_before).nnz == 0
    assert sf_unit.shape == (x.shape[0],)
    assert np.isfinite(sf_unit).all() and (sf_unit > 0.0).all()
    np.testing.assert_allclose(float(np.mean(sf_unit)), 1.0, atol=1e-10)

    # Beats raw library size dramatically under asymmetric compositional shift
    lib = np.asarray(x.sum(axis=1), dtype=np.float64).ravel()
    lib_sf = lib / float(np.mean(lib))
    r_scran = float(pearsonr(np.log(sf_unit), np.log(true_sf))[0])
    r_lib = float(pearsonr(np.log(lib_sf), np.log(true_sf))[0])
    rmse_scran = float(np.sqrt(np.mean((np.log(sf_unit) - np.log(true_sf)) ** 2)))
    rmse_lib = float(np.sqrt(np.mean((np.log(lib_sf) - np.log(true_sf)) ** 2)))
    assert r_scran > 0.96 and r_scran > r_lib + 0.03
    assert rmse_scran < 0.25 and rmse_scran < 0.5 * rmse_lib

    # scale="count" multiplies unit factors by mean library size
    sf_cnt = compute_scran_size_factors(x, scale="count", random_state=0)
    np.testing.assert_allclose(sf_cnt, sf_unit * float(np.mean(lib)), rtol=1e-12)

    # Explicit clusters + max_cluster_size splitting works cleanly
    sf_cl = compute_scran_size_factors(x, clusters=cts, max_cluster_size=200, random_state=0)
    assert float(pearsonr(np.log(sf_cl), np.log(true_sf))[0]) > 0.96

    # Edge cases: zero rows, empty matrix, negative/NaN rejection, NaN cluster rejection
    x_zero = x[:40].tolil()
    x_zero[0, :] = 0.0
    sf_z = compute_scran_size_factors(x_zero.tocsr())
    assert np.isfinite(sf_z).all() and (sf_z > 0.0).all()
    assert compute_scran_size_factors(sp.csr_matrix((0, 10))).shape == (0,)
    with pytest.raises(ValueError, match="non-negative"):
        compute_scran_size_factors(np.array([[-1.0, 2.0], [1.0, 0.0]]))
    with pytest.raises(ValueError, match="NaN"):
        compute_scran_size_factors(x[:20], clusters=[None] + ["A"] * 19)


def test_normalize_sparse_counts_preserves_exact_zeros_and_scran_beats_compositional_bias():
    sim = _simulate_asymmetric_comp_counts(seed=301)
    x = sim["counts"]
    cts = sim["cts"]
    ct2 = cts == "CT_2"
    ct0 = cts == "CT_0"

    hk_mae: dict[str, float] = {}
    for method in ("log1p_cp10k", "scran_logcounts", "pf_log1p_pf"):
        norm = normalize_sparse_counts(x, method=method, random_state=0)
        assert sp.issparse(norm) and norm.format == "csr"
        assert norm.dtype == np.float32
        assert norm.shape == x.shape
        assert norm.nnz == x.nnz
        # Exact zero locations identical
        np.testing.assert_array_equal(norm.indptr, x.indptr)
        np.testing.assert_array_equal(norm.indices, x.indices)
        assert np.isfinite(norm.data).all() and float(norm.data.min()) >= 0.0

        m_ct2 = np.asarray(norm[ct2, :100].mean(axis=0)).ravel()
        m_ct0 = np.asarray(norm[ct0, :100].mean(axis=0)).ravel()
        hk_mae[method] = float(np.mean(np.abs(m_ct2 - m_ct0)))

    # On true housekeeping genes under asymmetric CT_2 burst, scran_logcounts removes bias best
    assert hk_mae["scran_logcounts"] < 0.08
    assert hk_mae["scran_logcounts"] < 0.5 * hk_mae["log1p_cp10k"]
    assert hk_mae["scran_logcounts"] < 0.3 * hk_mae["pf_log1p_pf"]

    # Precomputed size_factors pass-through matches direct call
    sf = compute_scran_size_factors(x, random_state=0)
    n1 = normalize_sparse_counts(x, method="scran_logcounts", random_state=0)
    n2 = normalize_sparse_counts(x, method="scran_logcounts", size_factors=sf)
    np.testing.assert_allclose(n1.data, n2.data, rtol=1e-6, atol=1e-6)


def test_hdprovi_batch_corrected_and_wt_decoder_sparse_normalization_integration():
    scvi.settings.seed = 0
    ad_tiny = scvi.data.synthetic_iid(batch_size=40, n_genes=30, n_proteins=6, n_batches=2, n_labels=2)
    ad_tiny.obs["sample"] = np.asarray([f"s{i % 4}" for i in range(ad_tiny.n_obs)])
    HDProVI.setup_anndata(
        ad_tiny,
        protein_expression_obsm_key="protein_expression",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(ad_tiny, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    model.train(max_epochs=2, accelerator="cpu", batch_size=40, enable_progress_bar=False)

    bc_cnt = model.get_batch_corrected_counts(ad_tiny, mode="ratio", normalization="counts", n_draws=2, random_state=0)
    for method in ("scran_logcounts", "pf_log1p_pf", "log1p_cp10k"):
        bc_n = model.get_batch_corrected_counts(ad_tiny, mode="ratio", normalization=method, n_draws=2, random_state=0)
        assert set(bc_n.keys()) == {"rna", "protein"}
        assert sp.issparse(bc_n["rna"]) and bc_n["rna"].nnz <= bc_cnt["rna"].nnz
        # Protein output stays untouched on decontaminated count scale
        np.testing.assert_allclose(bc_n["protein"].to_numpy(), bc_cnt["protein"].to_numpy(), rtol=1e-5, atol=1e-5)

    # Dense DataFrame option still preserves exact zeros
    bc_df = model.get_batch_corrected_counts(
        ad_tiny, mode="ratio", sparse_rna=False, normalization="pf_log1p_pf", n_draws=2, random_state=0
    )
    assert not sp.issparse(bc_df["rna"])
    raw_zero = bc_cnt["rna"].toarray() == 0.0
    assert float(np.abs(bc_df["rna"].to_numpy()[raw_zero]).max()) == 0.0

    # mode="decoder" rejects sparse log normalization cleanly
    with pytest.raises(ValueError, match="mode='ratio'"):
        model.get_batch_corrected_counts(ad_tiny, mode="decoder", normalization="scran_logcounts")

    # WholeTranscriptomeDecoder.predict() integration
    wt = model.fit_whole_transcriptome_decoder(ad_tiny, min_cells=1, epochs=2, batch_size=40, accelerator="cpu")
    wt_cnt = wt.predict(ad_tiny, compute_batch_corrected=True)
    wt_norm = wt.predict(ad_tiny, compute_batch_corrected=True, normalization="scran_logcounts")
    assert sp.issparse(wt_norm["bc_ratio"]) and wt_norm["bc_ratio"].nnz == wt_cnt["bc_ratio"].nnz
    assert sp.issparse(wt_norm["counts_denoised"]) and wt_norm["counts_denoised"].nnz == wt_cnt["counts_denoised"].nnz

    # Rejects combining sparse normalization with dense outputs="all"
    with pytest.raises(ValueError, match="sparse count-scale outputs"):
        wt.predict(ad_tiny, outputs="all", normalization="scran_logcounts")

    # Warns when normalizing a gene subset without precomputed full-transcriptome size_factors
    with pytest.warns(UserWarning, match="gene subset"):
        wt.predict(
            ad_tiny, genes=list(ad_tiny.var_names[:5]), compute_batch_corrected=True, normalization="pf_log1p_pf"
        )


@pytest.mark.skipif(
    MULE_H5AD is None
    or MULE_MODEL_DIR is None
    or not (MULE_H5AD.exists() and (MULE_MODEL_DIR / "hdprovi_meta.json").exists()),
    reason="Set HDPROVI_MULE_H5AD and HDPROVI_MULE_MODEL_DIR to run real Mulè PBMC test",
)
def test_real_mule_pbmc_bc_ratio_sparse_normalization_reduces_pc1_depth_confounding():
    """Real public PBMC arm: scran_logcounts cuts PC1 depth confounding on HDProVI bc_ratio with exact zeros."""
    assert MULE_H5AD is not None and MULE_MODEL_DIR is not None
    meta = json.loads((MULE_MODEL_DIR / "hdprovi_meta.json").read_text())
    ref_samples = {str(s) for s in meta["sample_names"] if not str(s).startswith("unstained")}
    full = ad.read_h5ad(MULE_H5AD, backed="r")
    obs_s = full.obs["sample"].astype(str).to_numpy()
    cand = np.flatnonzero(np.isin(obs_s, list(ref_samples)))
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(cand, size=min(1000, cand.size), replace=False))
    sub = full[sel].to_memory()
    full.file.close()
    sub.uns.pop("_scvi_uuid", None)
    if "counts" not in sub.layers:
        sub.layers["counts"] = sub.X.copy()
    if "is_unstained" not in sub.obs.columns:
        sub.obs["is_unstained"] = False

    model = HDProVI.load(MULE_MODEL_DIR, adata=sub, accelerator="cpu")
    bc_cnt = model.get_batch_corrected_counts(sub, mode="ratio", normalization="counts", n_draws=2, random_state=0)[
        "rna"
    ]
    bc_cp = model.get_batch_corrected_counts(sub, mode="ratio", normalization="log1p_cp10k", n_draws=2, random_state=0)[
        "rna"
    ]
    bc_sc = model.get_batch_corrected_counts(
        sub, mode="ratio", normalization="scran_logcounts", n_draws=2, random_state=0
    )["rna"]
    bc_pf = model.get_batch_corrected_counts(sub, mode="ratio", normalization="pf_log1p_pf", n_draws=2, random_state=0)[
        "rna"
    ]

    # Exact zero preservation across all 3 methods on real Mulè PBMCs
    for mat in (bc_cp, bc_sc, bc_pf):
        assert sp.issparse(mat) and mat.nnz == bc_cnt.nnz

    log_lib = np.log1p(np.asarray(bc_cnt.sum(axis=1), dtype=np.float64).ravel())
    r_cp = abs(float(pearsonr(TruncatedSVD(n_components=3, random_state=0).fit_transform(bc_cp)[:, 0], log_lib)[0]))
    r_sc = abs(float(pearsonr(TruncatedSVD(n_components=3, random_state=0).fit_transform(bc_sc)[:, 0], log_lib)[0]))
    r_pf = abs(float(pearsonr(TruncatedSVD(n_components=3, random_state=0).fit_transform(bc_pf)[:, 0], log_lib)[0]))
    assert r_sc < r_cp - 0.25, f"Expected scran PC1 depth |r| ({r_sc:.3f}) << cp10k ({r_cp:.3f})"
    assert r_pf < r_cp - 0.15, f"Expected pf_log1p_pf PC1 depth |r| ({r_pf:.3f}) < cp10k ({r_cp:.3f})"
