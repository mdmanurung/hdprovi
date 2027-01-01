"""Unit and integration tests for multi-seed consensus DRVI gene-program discovery."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scvi
import torch

from hdprovi import HDProVI, consensus_drvi_programs
from hdprovi.model._drvi_interpretability import (
    _chunked_col_pearson_log1p,
    _chunked_linear_r2_log1p,
    _cluster_consensus_candidates,
    _col_pearson_matrix,
    _collect_drvi_knockout_effects,
    _split_knockout_log_effect,
)


def _brute_force_knockout(per_split: torch.Tensor, null_split: torch.Tensor) -> torch.Tensor:
    lo = per_split.to(torch.float64)
    l0 = null_split.to(torch.float64)
    big_l = torch.logsumexp(lo, dim=-2)  # (B, G)
    out = torch.empty_like(lo)
    for k in range(lo.shape[-2]):
        rep = lo.clone()
        rep[:, k, :] = l0[:, k, :]
        out[:, k, :] = big_l - torch.logsumexp(rep, dim=-2)
    return out


def test_split_knockout_log_effect_exact_and_extreme_dominance():
    torch.manual_seed(7)
    per_split = torch.randn(5, 6, 12, dtype=torch.float32) * 3.0
    null_split = torch.randn(5, 6, 12, dtype=torch.float32) * 1.5
    # Exact tie entries must yield exactly 0.0
    per_split[0, 2, 4] = null_split[0, 2, 4]
    # Extreme single-split dominance (+60 nats above all others, where naive exp/log1p cancels)
    per_split[1, 3, 5] = 60.0
    per_split[1, 0, 5] = 10.0
    null_split[1, 3, 5] = -5.0

    got = _split_knockout_log_effect(per_split, null_split)
    ref = _brute_force_knockout(per_split, null_split)
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)
    assert float(got[0, 2, 4]) == 0.0
    # At (1, 3, 5), split 3 is 60, second-largest split is 10, null is -5 -> ko = 60 - 10 = 50 (not 65)
    assert np.isclose(float(got[1, 3, 5]), 50.0, atol=1e-6)


def test_split_knockout_log_effect_count_scale_damping():
    # Construct 1 cell, 3 splits, 3 genes:
    # - gene 0: high-expression housekeeping gene setting total rate scale (~0.98)
    # - gene 1: genuine marker driven by split 0 (rate ~0.02 = 200 CP10K)
    # - gene 2: ultra-sparse ghost gene jumping from 1e-9 to 1e-6 (~0.01 CP10K) in split 0
    per_split = torch.tensor(
        [[[0.0, 6.0, -4.0], [10.0, -4.0, -10.0], [0.0, -4.0, -10.0]]],
        dtype=torch.float32,
    )
    null_split = torch.tensor(
        [[[0.0, -4.0, -10.0], [10.0, -4.0, -10.0], [0.0, -4.0, -10.0]]],
        dtype=torch.float32,
    )

    undamped = _split_knockout_log_effect(per_split, null_split, add_to_counts=0.0)
    damped = _split_knockout_log_effect(per_split, null_split, add_to_counts=0.5, reference_library_size=1e4)

    # Brute-force reference on CP10K count scale: log(S * rho + c0) - log(S * rho_ko + c0)
    lo = per_split.to(torch.float64)
    l0 = null_split.to(torch.float64)
    total = torch.logsumexp(lo, dim=(-2, -1))
    rho = torch.exp(torch.logsumexp(lo, dim=-2) - total[:, None])
    rep0 = lo.clone()
    rep0[:, 0, :] = l0[:, 0, :]
    rho_ko0 = torch.exp(torch.logsumexp(rep0, dim=-2) - total[:, None])
    expected_s0 = torch.log(1e4 * rho + 0.5) - torch.log(1e4 * rho_ko0 + 0.5)
    torch.testing.assert_close(damped[:, 0, :], expected_s0, rtol=1e-12, atol=1e-12)

    # Ghost gene (gene 2) had ~5.3 nat undamped swing, damped to near 0 (< 0.05 nats)
    assert float(undamped[0, 0, 2]) > 4.0
    assert 0.0 <= float(damped[0, 0, 2]) < 0.05
    # Genuine marker (gene 1) retains large effect (> 4.5 nats)
    assert float(damped[0, 0, 1]) > 4.5
    # Exact tie entries stay identically 0.0
    assert float(damped[0, 0, 0]) == 0.0
    assert float(damped[0, 1, 1]) == 0.0


def test_cluster_consensus_cannot_link_and_no_chaining():
    # 4 seeds:
    # - Program A present in all 4 seeds: indices 0(s0), 1(s1), 2(s2), 3(s3)
    # - Redundant duplicate in seed 1: index 4(s1), high sim to 0,1,2,3 (must NOT merge with 1)
    # - Chain test: 5(s0) <-> 6(s1) at 0.85, 6(s1) <-> 7(s2) at 0.80, but 5(s0) <-> 7(s2) at 0.10
    n = 8
    seed_ids = np.array([0, 1, 2, 3, 1, 0, 1, 2], dtype=np.int64)
    sim = np.eye(n, dtype=np.float64)
    for i in (0, 1, 2, 3):
        for j in (0, 1, 2, 3):
            if i != j:
                sim[i, j] = 0.90
    for i in (0, 1, 2, 3):
        sim[4, i] = sim[i, 4] = 0.75
    sim[5, 6] = sim[6, 5] = 0.85
    sim[6, 7] = sim[7, 6] = 0.80
    sim[5, 7] = sim[7, 5] = 0.10

    clusters = [sorted(c) for c in _cluster_consensus_candidates(sim, seed_ids, match_threshold=0.5)]
    # 0,1,2,3 form a 4-seed cluster; 4 stays singleton (cannot share seed 1 with 1);
    # 5 & 6 merge (0.85 > 0.80), 7 stays singleton (cannot chain via 6 since sim[5,7]=0.10 < 0.5).
    assert sorted(clusters) == [[0, 1, 2, 3], [4], [5, 6], [7]]

    # Every cluster must have strictly unique seeds
    for cl in clusters:
        s_cl = seed_ids[cl]
        assert len(s_cl) == len(set(s_cl.tolist()))


def test_chunked_col_pearson_log1p_parity_and_stability():
    # Empty and single-cell edge cases match _col_pearson_matrix
    assert _chunked_col_pearson_log1p(np.zeros((0, 4), dtype=np.float64)).shape == (4, 4)
    assert _chunked_col_pearson_log1p(np.zeros((5, 0), dtype=np.float64)).shape == (0, 0)
    one_row = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    np.testing.assert_allclose(
        _chunked_col_pearson_log1p(one_row, chunk_size=2),
        _col_pearson_matrix(np.log1p(one_row)),
        rtol=1e-12,
        atol=1e-12,
    )

    rng = np.random.default_rng(2026)
    n_cells = 307
    base = rng.exponential(scale=2.0, size=n_cells)
    rare_a = np.zeros(n_cells, dtype=np.float64)
    rare_b = np.zeros(n_cells, dtype=np.float64)
    rare_idx = np.array([3, 149, 305])
    rare_a[rare_idx] = [4.0, 5.5, 3.5]
    rare_b[rare_idx] = [4.1, 5.3, 3.6]

    # Large constant offset + tiny variation tests two-pass centering against cancellation
    offset_signal = rng.uniform(0.0, 1.0, size=n_cells)
    offset_a = 1e6 + offset_signal
    offset_b = 1e6 + offset_signal + 0.05 * rng.uniform(0.0, 1.0, size=n_cells)

    mat = np.column_stack(
        [
            base,
            base + 0.1 * rng.exponential(scale=1.0, size=n_cells),
            np.zeros(n_cells, dtype=np.float64),
            np.full(n_cells, 5.0, dtype=np.float64),
            rare_a,
            rare_b,
            offset_a,
            offset_b,
        ]
    )
    ref = _col_pearson_matrix(np.log1p(mat))

    for chunk_size in (1, 17, 1000):
        got = _chunked_col_pearson_log1p(mat, chunk_size=chunk_size)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(got, got.T)
        # Constant / zero columns map strictly to 0.0
        np.testing.assert_array_equal(got[2, :], 0.0)
        np.testing.assert_array_equal(got[:, 2], 0.0)
        np.testing.assert_array_equal(got[3, :], 0.0)
        np.testing.assert_array_equal(got[:, 3], 0.0)
        assert got[4, 5] > 0.99
        assert got[6, 7] > 0.99

    # float32 inputs match float64 log1p reference cleanly
    mat_f32 = mat[:, :6].astype(np.float32)
    ref_f32 = _col_pearson_matrix(np.log1p(mat_f32.astype(np.float64)))
    np.testing.assert_allclose(_chunked_col_pearson_log1p(mat_f32, chunk_size=29), ref_f32, rtol=1e-12, atol=1e-12)


def test_chunked_linear_r2_log1p_parity_and_stability():
    def _svd_r2_ref(usage: np.ndarray, basis: np.ndarray) -> np.ndarray:
        y = np.log1p(usage.astype(np.float64))
        yc = y - y.mean(axis=0, keepdims=True)
        ss_tot = np.sum(yc * yc, axis=0)
        out = np.zeros(usage.shape[1], dtype=np.float64)
        if basis.size == 0 or usage.shape[0] <= 1:
            return out
        xc = basis.astype(np.float64) - basis.astype(np.float64).mean(axis=0, keepdims=True)
        u_svd, s_svd, _ = np.linalg.svd(xc, full_matrices=False)
        if s_svd.size == 0 or s_svd[0] <= 1e-12:
            return out
        q = u_svd[:, s_svd > 1e-10 * s_svd[0]]
        proj = q.T @ yc
        ss_exp = np.sum(proj * proj, axis=0)
        valid = ss_tot > 1e-30
        out[valid] = np.clip(ss_exp[valid] / ss_tot[valid], 0.0, 1.0)
        return out

    rng = np.random.default_rng(77)
    n_cells = 211
    u_base = rng.normal(size=(n_cells, 4))
    # Include a collinear column and a zero column to test rank-deficient basis handling
    u_mat = np.column_stack([u_base, 2.0 * u_base[:, 0] - u_base[:, 1], np.zeros(n_cells)])
    rare = np.zeros(n_cells)
    rare[[5, 99, 200]] = [3.0, 4.0, 5.0]
    usage = np.column_stack(
        [
            np.expm1(np.clip(1.5 * u_base[:, 0] - 0.7 * u_base[:, 2] + 3.0, 0.0, None)),
            np.zeros(n_cells),
            np.full(n_cells, 2.5),
            rare,
            rng.exponential(1.2, size=n_cells),
        ]
    )
    ref = _svd_r2_ref(usage, u_mat)
    for chunk_size in (1, 19, 500):
        got = _chunked_linear_r2_log1p(usage, u_mat, chunk_size=chunk_size)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)
        assert got[1] == 0.0 and got[2] == 0.0
    assert _chunked_linear_r2_log1p(np.zeros((0, 3)), np.zeros((0, 2))).shape == (3,)
    assert _chunked_linear_r2_log1p(usage[:1], u_mat[:1]).tolist() == [0.0] * 5


@pytest.fixture(scope="module")
def three_seed_drvi_models():
    rng = np.random.default_rng(123)
    ad = scvi.data.synthetic_iid(batch_size=96, n_genes=40, n_proteins=8, n_batches=2, n_labels=3)
    # Assign 4 donors balanced across 2 batches and inject strong gene-program signal
    n_obs = ad.n_obs
    donors = np.array([f"d{i % 4}" for i in range(n_obs)])
    ad.obs["sample"] = donors
    ad.obs["batch"] = np.where(np.isin(donors, ["d0", "d1"]), "batch_0", "batch_1")
    X = np.asarray(ad.X, dtype=np.float32).copy()
    labels = ad.obs["labels"].astype("category").cat.codes.to_numpy()
    for lbl in range(3):
        mask = labels == lbl
        X[mask, lbl * 10 : (lbl + 1) * 10] += rng.poisson(60.0, size=(int(mask.sum()), 10))
    ad.X = X

    HDProVI.setup_anndata(
        ad,
        protein_expression_obsm_key="protein_expression",
        sample_key="sample",
        batch_key="batch",
    )

    models: dict[int, HDProVI] = {}
    for seed in (11, 22, 33):
        scvi.settings.seed = seed
        m = HDProVI(
            ad,
            sample_key="sample",
            protein_noise_model="totalvi",
            n_latent=6,
            n_latent_u=4,
            n_latent_sample=4,
            decoder_mode="drvi",
            drvi_kwargs={"n_split": 6, "reuse_weights": "everywhere", "n_hidden": 32},
        )
        m.train(
            max_epochs=35,
            accelerator="cpu",
            batch_size=32,
            n_epochs_kl_warmup=25,
            lr=5e-3,
            enable_progress_bar=False,
        )
        models[seed] = m
    return {"adata": ad, "models": models}


def test_consensus_drvi_programs_end_to_end_and_contracts(three_seed_drvi_models):
    ad = three_seed_drvi_models["adata"]
    models = three_seed_drvi_models["models"]

    state_before = np.random.get_state()[1].copy()
    res = consensus_drvi_programs(
        models,
        ad,
        usage_metric="soft_threshold",
        ko_threshold=0.05,
        min_active_cells=3,
        min_z_range=0.0,
        match_threshold=0.4,
        reproducible_fraction=0.66,
        aggregation="median",
        max_cells_similarity=64,
        top_n_genes=5,
        random_state=42,
    )
    np.testing.assert_array_equal(state_before, np.random.get_state()[1])

    assert set(res.keys()) == {"programs", "usage", "gene_scores", "members", "summary"}
    progs = res["programs"]
    usage = res["usage"]
    gscores = res["gene_scores"]
    members = res["members"]
    summary = res["summary"]

    assert len(progs) > 0
    assert usage.shape == (ad.n_obs, len(progs))
    assert gscores.shape == (ad.n_vars, len(progs))
    assert list(usage.index) == list(ad.obs_names)
    assert list(gscores.index) == list(ad.var_names)
    assert list(usage.columns) == list(progs.index)
    assert list(gscores.columns) == list(progs.index)
    assert (usage.to_numpy() >= 0.0).all()
    assert (gscores.to_numpy() >= 0.0).all()
    assert set(progs["tier"]).issubset({"reproducible", "partial", "singleton"})
    assert summary["n_programs"] == len(progs)
    assert summary["n_reproducible"] + summary["n_partial"] + summary["n_singleton"] == len(progs)
    assert summary["n_candidates_total"] == len(members)
    assert progs["n_seeds"].sum() == len(members)

    # Diagnostic bounds
    for col in ("donor_var_fraction", "u_r2", "batch_eta2", "sample_eta2", "max_sample_share", "soft_to_l1_ratio"):
        vals = progs[col].to_numpy(dtype=np.float64)
        assert np.isfinite(vals).all()
        assert ((vals >= -1e-9) & (vals <= 1.0 + 1e-9)).all(), f"{col} out of [0,1]: {vals}"
    assert np.isfinite(progs["library_corr"]).all()
    assert ((progs["library_corr"] >= -1.0) & (progs["library_corr"] <= 1.0)).all()
    if len(progs) >= 2:
        for col in ("max_peer_usage_corr", "max_peer_gene_corr"):
            vals = progs[col].to_numpy(dtype=np.float64)
            assert np.isfinite(vals).all()
            assert ((vals >= -1.0 - 1e-9) & (vals <= 1.0 + 1e-9)).all()

    # Sequence input produces identical programs as Mapping input (modulo seed labels)
    res_seq = consensus_drvi_programs(
        [models[11], models[22], models[33]],
        ad,
        ko_threshold=0.05,
        min_active_cells=3,
        min_z_range=0.0,
        match_threshold=0.4,
        reproducible_fraction=0.66,
        max_cells_similarity=64,
        random_state=42,
    )
    np.testing.assert_allclose(res_seq["usage"].to_numpy(), usage.to_numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_seq["gene_scores"].to_numpy(), gscores.to_numpy(), rtol=1e-6, atol=1e-6)

    # min_z_range filters collapsed constant-offset splits cleanly
    res_strict = consensus_drvi_programs(models, ad, min_z_range=1e6, ko_threshold=0.05)
    assert res_strict["summary"]["n_programs"] == 0
    assert res_strict["usage"].shape == (ad.n_obs, 0)
    assert res_strict["gene_scores"].shape == (ad.n_vars, 0)

    # Alternative metrics / aggregations / subsets run cleanly
    sub_idx = np.arange(0, ad.n_obs, 2)
    res_alt = consensus_drvi_programs(
        models,
        ad,
        indices=sub_idx,
        usage_metric="l2",
        similarity_metric="usage",
        aggregation="mean",
        min_active_cells=2,
        min_z_range=0.0,
    )
    assert res_alt["usage"].shape[0] == sub_idx.size

    # Duplicate-index weighting parity in _collect_drvi_knockout_effects
    dup_idx = np.array([0, 0, 1, 2, 2, 2, 3], dtype=np.int64)
    ko_dup = _collect_drvi_knockout_effects(models[11], ad, cell_idx=dup_idx, ko_threshold=0.05)
    ko_uniq = _collect_drvi_knockout_effects(models[11], ad, cell_idx=np.array([0, 1, 2, 3]), ko_threshold=0.05)
    np.testing.assert_allclose(ko_dup["usage"][0], ko_uniq["usage"][0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ko_dup["usage"][3], ko_uniq["usage"][2], rtol=1e-6, atol=1e-6)


def test_consensus_drvi_programs_validation_and_warnings(three_seed_drvi_models):
    ad = three_seed_drvi_models["adata"]
    models = three_seed_drvi_models["models"]

    with pytest.raises(ValueError, match="at least two"):
        consensus_drvi_programs({0: models[11]}, ad)

    with pytest.raises(TypeError, match="booleans"):
        consensus_drvi_programs({True: models[11], False: models[22]}, ad)

    with pytest.raises(ValueError, match="match_threshold"):
        consensus_drvi_programs(models, ad, match_threshold=0.0)

    with pytest.raises(ValueError, match="usage_metric"):
        consensus_drvi_programs(models, ad, usage_metric="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="add_to_counts"):
        consensus_drvi_programs(models, ad, add_to_counts=-0.1)
    with pytest.raises(ValueError, match="reference_library_size"):
        consensus_drvi_programs(models, ad, reference_library_size=0.0)

    with pytest.warns(UserWarning, match="exact same model object"):
        consensus_drvi_programs(
            {0: models[11], 1: models[11]}, ad, ko_threshold=0.05, min_active_cells=2, min_z_range=0.0
        )

    # MLP model rejected cleanly
    scvi.settings.seed = 0
    m_mlp = HDProVI(ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_mlp.train(max_epochs=1, accelerator="cpu", batch_size=48, enable_progress_bar=False)
    with pytest.raises(ValueError, match="decoder_mode='drvi'"):
        consensus_drvi_programs({0: models[11], 1: m_mlp}, ad)

    # Mismatched sample_order / batch registry across seeds rejected before _validate_anndata
    ad_reord = ad.copy()
    ad_reord.uns.pop("_scvi_uuid", None)
    ad_reord.obs["sample"] = pd.Categorical(
        ad_reord.obs["sample"].astype(str),
        categories=["d3", "d2", "d1", "d0"],
    )
    HDProVI.setup_anndata(
        ad_reord,
        protein_expression_obsm_key="protein_expression",
        sample_key="sample",
        batch_key="batch",
    )
    scvi.settings.seed = 99
    m_reord = HDProVI(
        ad_reord,
        sample_key="sample",
        protein_noise_model="totalvi",
        n_latent=6,
        n_latent_u=4,
        n_latent_sample=4,
        decoder_mode="drvi",
        drvi_kwargs={"n_split": 6, "reuse_weights": "everywhere", "n_hidden": 32},
    )
    m_reord.train(max_epochs=1, accelerator="cpu", batch_size=48, enable_progress_bar=False)
    with pytest.raises(ValueError, match="data registry"):
        consensus_drvi_programs({0: models[11], 1: m_reord}, ad)


def test_consensus_drvi_programs_usage_corr_invariant_to_max_cells_similarity(three_seed_drvi_models):
    ad = three_seed_drvi_models["adata"]
    models = three_seed_drvi_models["models"]
    assert ad.n_obs > 12

    common = {
        "ko_threshold": 0.05,
        "min_active_cells": 3,
        "min_z_range": 0.0,
        "match_threshold": 0.4,
        "reproducible_fraction": 0.66,
    }
    res_full = consensus_drvi_programs(models, ad, max_cells_similarity=20_000, random_state=0, **common)
    res_sub_a = consensus_drvi_programs(models, ad, max_cells_similarity=12, random_state=0, **common)
    res_sub_b = consensus_drvi_programs(models, ad, max_cells_similarity=12, random_state=7, **common)

    assert len(res_full["programs"]) > 0
    for res_sub in (res_sub_a, res_sub_b):
        assert res_sub["summary"]["n_programs"] == res_full["summary"]["n_programs"]
        assert res_sub["summary"]["n_reproducible"] == res_full["summary"]["n_reproducible"]
        assert res_sub["summary"]["n_partial"] == res_full["summary"]["n_partial"]
        assert res_sub["summary"]["n_singleton"] == res_full["summary"]["n_singleton"]
        assert list(res_sub["programs"]["members"]) == list(res_full["programs"]["members"])
        assert list(res_sub["programs"]["tier"]) == list(res_full["programs"]["tier"])
        np.testing.assert_allclose(
            res_sub["programs"]["mean_usage_corr"].to_numpy(dtype=np.float64),
            res_full["programs"]["mean_usage_corr"].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            res_sub["programs"]["mean_similarity"].to_numpy(dtype=np.float64),
            res_full["programs"]["mean_similarity"].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            res_sub["programs"]["u_r2"].to_numpy(dtype=np.float64),
            res_full["programs"]["u_r2"].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            res_sub["programs"]["library_corr"].to_numpy(dtype=np.float64),
            res_full["programs"]["library_corr"].to_numpy(dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
        np.testing.assert_allclose(res_sub["usage"].to_numpy(), res_full["usage"].to_numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            res_sub["gene_scores"].to_numpy(), res_full["gene_scores"].to_numpy(), rtol=1e-6, atol=1e-6
        )
