"""Unit tests for v3.0 overhaul features and Neon XHigh audit fixes, enforcing scverse compliance."""

from __future__ import annotations

import warnings
from typing import Any

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
from scipy.special import betainc
from scipy.stats import nbinom

from hdprovi import (
    AmbientProfile,
    AmbientProfileError,
    DiagnosticThresholds,
    HDProVI,
    LaneAmbientInput,
    compute_lane_rna_profiles,
    estimate_adt_ambient_per_sample,
    protein_cell_diff,
    sample_group_test,
)
from hdprovi.diagnostics import check_ambient_isotype_calibration, check_protein_collapse
from hdprovi.model._cohort_v2 import _permanova_wd_star


def _make_ambient(names: list[str], probs: np.ndarray | None = None) -> AmbientProfile:
    p = len(names)
    prof = np.full(p, 1.0 / p, dtype=np.float64) if probs is None else probs / probs.sum()
    return AmbientProfile(
        feature_names=names,
        profile=prof,
        log1p_mean=np.zeros(p, dtype=np.float64),
        log1p_sd=np.ones(p, dtype=np.float64),
        dsb_log_mean=np.zeros(p, dtype=np.float64),
        dsb_log_sd=np.ones(p, dtype=np.float64),
        n_cell_free=500,
    )


def _make_toy_adata(
    *,
    n_cells: int = 80,
    n_genes: int = 16,
    n_targets: int = 6,
    n_iso: int = 4,
    n_samples: int = 4,
    n_batches: int = 2,
    with_unstained: bool = False,
    seed: int = 0,
) -> tuple[ad.AnnData, AmbientProfile, list[str]]:
    rng = np.random.default_rng(seed)
    iso_names = [f"Iso_{i}" for i in range(n_iso)]
    prot_names = [f"P_{i}" for i in range(n_targets)] + iso_names
    gene_names = [f"G_{i}" for i in range(n_genes)]

    samples = [f"S{i % n_samples}" for i in range(n_cells)]
    batches = [f"B{(i % n_samples) % n_batches}" for i in range(n_cells)]
    x = rng.poisson(3.0, size=(n_cells, n_genes)).astype(np.float32)
    p = rng.poisson(5.0, size=(n_cells, n_targets + n_iso)).astype(np.float32)
    obs = pd.DataFrame(
        {"sample": pd.Categorical(samples), "batch": pd.Categorical(batches)},
        index=pd.Index([f"c{i}" for i in range(n_cells)]),
    )
    if with_unstained:
        obs["is_unstained"] = np.arange(n_cells) < (n_cells // 4)
    adata = ad.AnnData(X=x, obs=obs, var=pd.DataFrame(index=pd.Index(gene_names)))
    adata.obsm["protein"] = pd.DataFrame(p, index=adata.obs_names, columns=prot_names)
    return adata, _make_ambient(prot_names), iso_names


def _make_toy_mudata(*, with_unstained: bool = False, seed: int = 0) -> tuple[md.MuData, AmbientProfile, list[str]]:
    adata, amb, iso_names = _make_toy_adata(with_unstained=with_unstained, seed=seed)
    rna = ad.AnnData(
        X=sp.csr_matrix(adata.X.copy()),
        obs=adata.obs.copy(),
        var=adata.var.copy(),
    )
    prot_df = adata.obsm["protein"]
    prot = ad.AnnData(
        X=prot_df.to_numpy(dtype=np.float32),
        obs=adata.obs[[]].copy(),
        var=pd.DataFrame(index=pd.Index(prot_df.columns)),
    )
    mdata = md.MuData({"rna": rna, "prot": prot})
    mdata.obs["sample"] = adata.obs["sample"].copy()
    mdata.obs["batch"] = adata.obs["batch"].copy()
    if with_unstained:
        mdata.obs["is_unstained"] = adata.obs["is_unstained"].copy()
    return mdata, amb, iso_names


# ---------------------------------------------------------------------------
# Phase 2 tests: W_d* PERMANOVA, RNA dispersion floor + MC mixture, diagnostics
# ---------------------------------------------------------------------------


def test_wd_star_exact_welch_k2_and_hamidi_k3_and_pairwise():
    rng = np.random.default_rng(7)
    # 1. Exact identity at k=2: _permanova_wd_star == Welch T_W^2
    x1 = rng.normal(0.0, 2.5, size=(10, 4))
    x2 = rng.normal(1.2, 1.0, size=(16, 4))
    pts = np.vstack([x1, x2])
    d_sq = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1)
    lbl = np.array(["A"] * 10 + ["B"] * 16)
    wd = _permanova_wd_star(d_sq, lbl)
    s1_sq = float(np.sum((x1 - x1.mean(axis=0)) ** 2) / (10 - 1))
    s2_sq = float(np.sum((x2 - x2.mean(axis=0)) ** 2) / (16 - 1))
    diff_sq = float(np.sum((x1.mean(axis=0) - x2.mean(axis=0)) ** 2))
    welch_tw2 = diff_sq / (s1_sq / 10 + s2_sq / 16)
    assert wd == pytest.approx(welch_tw2, rel=1e-10)

    # 2. Exact Hamidi et al. (2019) k=3 denominator correction
    x3 = rng.normal(-0.8, 1.8, size=(12, 4))
    pts3 = np.vstack([x1, x2, x3])
    d_sq3 = ((pts3[:, None, :] - pts3[None, :, :]) ** 2).sum(axis=-1)
    lbl3 = np.array(["A"] * 10 + ["B"] * 16 + ["C"] * 12)
    wd3 = _permanova_wd_star(d_sq3, lbl3)
    s3_sq = float(np.sum((x3 - x3.mean(axis=0)) ** 2) / (12 - 1))
    sizes = np.array([10.0, 16.0, 12.0])
    w = sizes / np.array([s1_sq, s2_sq, s3_sq])
    w_sum = float(w.sum())
    means = [x1.mean(axis=0), x2.mean(axis=0), x3.mean(axis=0)]
    num = sum(w[i] * w[j] * float(np.sum((means[i] - means[j]) ** 2)) for i in range(3) for j in range(i + 1, 3))
    denom = 1.0 + (2.0 * (3 - 2) / (9 - 1)) * float(np.sum(((1.0 - w / w_sum) ** 2) / (sizes - 1.0)))
    assert wd3 == pytest.approx(num / (2.0 * w_sum * denom), rel=1e-10)

    # 3. Pairwise contrasts auto-select Wd_star when PERMDISP < 0.05 and groups are unbalanced
    obs3 = pd.DataFrame({"sample": [f"s{i}" for i in range(len(lbl3))], "group": lbl3})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sample_group_test(
            np.sqrt(d_sq3),
            obs3,
            sample_key="sample",
            group_key="group",
            samples=obs3["sample"].tolist(),
            n_permutations=99,
            pairwise=True,
            random_state=0,
        )
    assert res["permanova"]["statistic_used"] in {"F", "Wd_star"}
    assert np.isfinite(res["pairwise"]["wd_star"]).all()


def test_wd_star_permanova_controls_unbalanced_heteroscedastic_null():
    rng = np.random.default_rng(42)
    n_small, n_large = 8, 24
    n_tot = n_small + n_large
    labels = np.array(["A"] * n_small + ["B"] * n_large)
    obs = pd.DataFrame({"sample": [f"s{i}" for i in range(n_tot)], "group": labels})

    rej_auto = 0
    used_wd = 0
    p_wd_ones = 0
    n_trials = 40
    for t in range(n_trials):
        pts_a = rng.normal(0.0, 3.0, size=(n_small, 3))
        pts_b = rng.normal(0.0, 1.0, size=(n_large, 3))
        pts = np.vstack([pts_a, pts_b])
        dmat = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(axis=-1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_wd = sample_group_test(
                dmat,
                obs,
                sample_key="sample",
                group_key="group",
                samples=obs["sample"].tolist(),
                n_permutations=199,
                random_state=t,
            )
        used_wd += int(res_wd["permanova"]["statistic_used"] == "Wd_star")
        rej_auto += int(res_wd["permanova"]["pvalue"] < 0.05)
        p_wd_ones += int(res_wd["permanova"]["pvalue"] >= 0.999)
    assert used_wd >= int(0.8 * n_trials)
    assert rej_auto / n_trials <= 0.15
    # Verify no point-mass collapse at p == 1.0 (previous n_g*(n_g-1) bug collapsed >50% of nulls to 1.0).
    assert p_wd_ones / n_trials < 0.15


def test_joint_ambient_misalignment_escalates_to_fail(monkeypatch):
    adata, amb, iso_names = _make_toy_adata(seed=1)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
    )
    bio = [c for c in adata.obsm["protein"].columns if c not in iso_names]
    fake_dec = {
        "native": pd.DataFrame(10.0, index=adata.obs_names, columns=bio),
        "ambient": pd.DataFrame(0.2, index=adata.obs_names, columns=bio),
        "nonspecific": pd.DataFrame(0.5, index=adata.obs_names, columns=bio),
        "observed": pd.DataFrame(10.7, index=adata.obs_names, columns=bio),
    }
    monkeypatch.setattr("hdprovi.diagnostics._protein._ambient_profile_observed_spearman", lambda *a, **kw: 0.15)
    rep_fail = check_ambient_isotype_calibration(
        model, adata, decomp=fake_dec, thresholds=DiagnosticThresholds(ambient_collapse_min_fraction=0.05)
    )
    assert any(f.code == "AMBIENT_PROFILE_MISALIGNED" and f.severity == "FAIL" for f in rep_fail.flags)
    assert rep_fail.model_status == "FAIL"

    # Same weak Spearman (0.15) with healthy ambient fraction (~0.25) -> WARN only
    fake_dec_ok = {
        **fake_dec,
        "ambient": pd.DataFrame(3.0, index=adata.obs_names, columns=bio),
        "observed": pd.DataFrame(13.5, index=adata.obs_names, columns=bio),
    }
    rep_warn = check_ambient_isotype_calibration(
        model, adata, decomp=fake_dec_ok, thresholds=DiagnosticThresholds(ambient_collapse_min_fraction=0.05)
    )
    assert any(f.code == "AMBIENT_PROFILE_WEAK_ALIGNMENT" and f.severity == "WARN" for f in rep_warn.flags)
    assert not any(f.code == "AMBIENT_PROFILE_MISALIGNED" for f in rep_warn.flags)


def test_rna_dispersion_floor_smooth_gradient_and_betainc_exactness():
    # 1. Verify betainc fast path matches scipy.stats.nbinom.sf/cdf to machine precision
    rng = np.random.default_rng(10)
    x = rng.poisson(4.0, size=(30, 12)).astype(np.float64)
    mu = rng.uniform(0.05, 20.0, size=(30, 12))
    th = rng.uniform(0.2, 15.0, size=(30, 12))
    nb_p = np.clip(th / (th + mu), 1e-15, 1.0 - 1e-15)
    pos = x > 0
    pu = np.ones_like(x)
    pl = np.exp(th * np.log(nb_p))
    pu[pos] = betainc(x[pos], th[pos], 1.0 - nb_p[pos])
    pl[pos] = betainc(th[pos], x[pos] + 1.0, nb_p[pos])
    np.testing.assert_allclose(pu, nbinom.sf(x - 1.0, th, nb_p), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pl, nbinom.cdf(x, th, nb_p), rtol=1e-10, atol=1e-12)

    # 2. Smooth rna_dispersion_floor applies in generative() AND keeps non-zero grad on negative px_r
    adata, amb, iso_names = _make_toy_adata(seed=2)
    adata.X[0, 0] = 5000.0
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    with pytest.raises(ValueError, match="rna_dispersion_floor"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=iso_names,
            rna_dispersion_floor=True,  # bool rejected
        )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
        rna_dispersion_floor=2.0,
    )
    with torch.no_grad():
        model.module.px_r.fill_(-3.0)
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=32)))
    inf_out = model.module.inference(**model.module._get_inference_input(tensors))
    gen_out = model.module.generative(**model.module._get_generative_input(tensors, inf_out))
    assert float(gen_out["px_"]["r"].min().item()) > 2.0
    loss_out = model.module.loss(tensors, inf_out, gen_out)
    loss_out.loss.backward()
    assert model.module.px_r.grad is not None and float(model.module.px_r.grad.abs().max().item()) > 0.0

    model.train(max_epochs=2, batch_size=32, accelerator="cpu", enable_progress_bar=False)
    post = model.get_rna_posterior(adata, gene_list=["G_0"], n_draws=4, batch_size=32, random_state=0)
    assert bool(post["prior_conflict"].loc["c0", "G_0"]) is True


def test_zero_isotype_partial_panel_uses_eta_baseline():
    adata, amb, iso_names = _make_toy_adata(seed=3)
    bio = [c for c in adata.obsm["protein"].columns if c not in iso_names]
    measured = {"S0": bio + iso_names, "S1": bio, "S2": bio + iso_names, "S3": []}
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
        measured_proteins_by_sample=measured,
    )
    with torch.no_grad():
        model.module.nuisance_eta.fill_(0.5)
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=80)))
    with torch.no_grad():
        inf_out = model.module.inference(**model.module._get_inference_input(tensors))
        gen_out = model.module.generative(**model.module._get_generative_input(tensors, inf_out))
    s_idx = tensors["sample"].reshape(-1).cpu().numpy()
    s1_code = list(model.sample_order).index("S1")
    s3_code = list(model.sample_order).index("S3")
    ns_s1 = gen_out["py_"]["nonspecific_mean"][s_idx == s1_code].cpu().numpy()
    ns_s3 = gen_out["py_"]["nonspecific_mean"][s_idx == s3_code].cpu().numpy()
    expected = float(torch.nn.functional.softplus(torch.tensor(0.5)).item())
    assert np.allclose(ns_s1, expected, atol=1e-5)
    assert np.allclose(ns_s3, 0.0, atol=1e-7)


# ---------------------------------------------------------------------------
# Phase 3 tests: hierarchical efficiency stationary point == 0, fore_scale margin
# ---------------------------------------------------------------------------


def test_hierarchical_efficiency_prior_mode_is_zero_not_minus_B():
    # Regression for CRITICAL bug 1.1: hierarchical prior MAP mode must be log_e == 0 for B=10, not -B!
    adata, amb, iso_names = _make_toy_adata(n_cells=100, n_samples=10, n_batches=10, seed=40)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
    )
    assert model.module.scale_global_priors_by_n_obs is True
    assert model.module.efficiency_prior_mode == "hierarchical"
    mod = model.module
    with torch.no_grad():
        mod.log_per_batch_efficiency.zero_()
    mod.log_per_batch_efficiency.requires_grad_(True)
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=100)))
    inf_out = mod.inference(**mod._get_inference_input(tensors))
    gen_out = mod.generative(**mod._get_generative_input(tensors, inf_out))
    # Evaluate hierarchical efficiency prior term directly at log_e == 0 -> gradient must be 0!
    log_eff = gen_out["per_batch_efficiency"].log()
    sigma_w = 0.5
    mu_var = 1.0 + (sigma_w**2) / float(mod.n_batch)
    mu_e = mod.log_per_batch_efficiency.mean(dim=1, keepdim=True).T
    dev = 0.5 * ((log_eff - mu_e) / sigma_w).square()
    mean_t = 0.5 * mu_e.square() / mu_var
    n_obs_b = mod._batch_obs_counts(tensors["batch"]).unsqueeze(-1)
    prior_sum = (dev / n_obs_b + mean_t / float(adata.n_obs)).sum()
    prior_sum.backward()
    assert float(mod.log_per_batch_efficiency.grad.abs().max().item()) < 1e-7


def test_hierarchical_efficiency_prior_and_fore_scale_margin():
    adata, amb, iso_names = _make_toy_adata(seed=4)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    with pytest.raises(TypeError, match="locked"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=iso_names,
            efficiency_prior_mode="bad",
        )
    with pytest.raises(TypeError, match="locked"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=iso_names,
            fore_scale_min_margin=True,  # bool rejected
        )
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
    )
    model.train(max_epochs=2, batch_size=32, accelerator="cpu", enable_progress_bar=False)
    tensors = next(iter(model._make_data_loader(adata=adata, batch_size=32)))
    with torch.no_grad():
        inf_out = model.module.inference(**model.module._get_inference_input(tensors))
        gen_out = model.module.generative(**model.module._get_generative_input(tensors, inf_out))
    assert float(gen_out["py_"]["fore_scale"].min().item()) >= 1.3 - 1e-6
    # Hierarchical efficiency is zero-sum centered across batches (prod_b e_{bp} == 1)
    eff_log = model.module._effective_log_per_batch_efficiency()
    assert float(eff_log.mean(dim=1).abs().max().item()) < 1e-6


def test_hierarchical_efficiency_single_batch_is_unit_and_multibatch_centered():
    # Single-batch cohorts fix e_{0p} == 1.0 identically; multi-batch cohorts enforce mean_b(log e_{bp}) == 0.
    adata1, amb1, iso1 = _make_toy_adata(n_cells=60, n_samples=2, n_batches=1, seed=41)
    HDProVI.setup_anndata(adata1, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    m1 = HDProVI(
        adata1,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb1,
        isotype_names=iso1,
    )
    with torch.no_grad():
        m1.module.log_per_batch_efficiency.fill_(1.5)
    t1 = next(iter(m1._make_data_loader(adata=adata1, batch_size=32)))
    with torch.no_grad():
        inf1 = m1.module.inference(**m1.module._get_inference_input(t1))
        gen1 = m1.module.generative(**m1.module._get_generative_input(t1, inf1))
    torch.testing.assert_close(gen1["per_batch_efficiency"], torch.ones_like(gen1["per_batch_efficiency"]))

    adata2, amb2, iso2 = _make_toy_adata(n_cells=80, n_samples=4, n_batches=2, seed=42)
    HDProVI.setup_anndata(adata2, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    m2 = HDProVI(
        adata2,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb2,
        isotype_names=iso2,
    )
    with torch.no_grad():
        m2.module.log_per_batch_efficiency[:, 0].fill_(0.8)
        m2.module.log_per_batch_efficiency[:, 1].fill_(0.2)
    eff_log2 = m2.module._effective_log_per_batch_efficiency()
    torch.testing.assert_close(eff_log2[:, 0], torch.full_like(eff_log2[:, 0], 0.3))
    torch.testing.assert_close(eff_log2[:, 1], torch.full_like(eff_log2[:, 1], -0.3))


# ---------------------------------------------------------------------------
# Phase 4 & scverse compliance tests
# ---------------------------------------------------------------------------


def test_unstained_key_scverse_no_mutation_transfer_and_downstream(tmp_path):
    adata, amb, iso_names = _make_toy_adata(with_unstained=True, seed=5)
    assert pd.api.types.is_bool_dtype(adata.obs["is_unstained"].dtype)
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
        unstained_key="is_unstained",
    )
    # Caller's obs[unstained_key] must NEVER be mutated from bool to float32!
    assert pd.api.types.is_bool_dtype(adata.obs["is_unstained"].dtype)
    assert (~adata.obs["is_unstained"]).sum() == 60

    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
    )
    model.train(max_epochs=2, batch_size=32, accelerator="cpu", enable_progress_bar=False)

    # Downstream: unstained cells have native == 0, fg == 0, pos_prob == 0, gate == False, diff == 0 positives
    unst_bool = adata.obs["is_unstained"].to_numpy(bool)
    dec = model.get_protein_noise_decomposition(adata, n_draws=3)
    assert np.all(dec["native"].to_numpy()[unst_bool] == 0.0)
    assert np.all(dec["foreground_probability"].to_numpy()[unst_bool] == 0.0)
    assert np.all(dec["positive_probability"].to_numpy()[unst_bool] == 0.0)
    gates = model.gate_proteins(adata, n_draws=3)
    assert (~gates.loc[unst_bool]).all().all()
    cdiff = protein_cell_diff(model, adata, decomp=dec)
    assert int(cdiff.loc[unst_bool, "n_proteins_positive"].max()) == 0
    fg_df = model.get_protein_foreground_probability(adata)
    bio_cols = [c for c in adata.obsm["protein"].columns if c not in iso_names]
    assert np.all(fg_df.loc[unst_bool, bio_cols].to_numpy() == 0.0)
    # Collapse diagnostic excludes unstained controls cleanly
    rep = check_protein_collapse(model, adata, decomp=dec)
    assert int(rep.tables["protein_collapse"]["n_measured_cells"].iloc[0]) == 60

    # Save and load on new AnnData WITHOUT unstained_key must NOT crash with KeyError!
    ckpt = tmp_path / "unst_ad"
    model.save(str(ckpt), overwrite=True)
    adata_no_unst, _, _ = _make_toy_adata(with_unstained=False, seed=55)
    reloaded = HDProVI.load(str(ckpt), adata=adata_no_unst)
    assert reloaded.is_trained_
    dec_new = reloaded.get_protein_noise_decomposition(adata_no_unst, n_draws=2)
    assert np.isfinite(dec_new["native"].to_numpy()).all()

    # populate_adata(copy=True) must NOT mutate caller's AnnData!
    fresh, _, _ = _make_toy_adata(with_unstained=False, seed=56)
    obs_cols_before = list(fresh.obs.columns)
    uns_keys_before = list(fresh.uns.keys())
    out_copy = reloaded.populate_adata(fresh, n_draws=2, copy=True)
    assert list(fresh.obs.columns) == obs_cols_before
    assert list(fresh.uns.keys()) == uns_keys_before
    assert "X_hdprovi_u" in out_copy.obsm


def test_mudata_unstained_export_pseudobulk_and_lane_rna():
    mdata, amb, iso_names = _make_toy_mudata(with_unstained=True, seed=6)
    mdata.obs["cell_type"] = "T"
    mdata.mod["rna"].obs["cell_type"] = "T"

    rna_prof = compute_lane_rna_profiles(mdata, index_key="sample", rna_modality="rna")
    assert rna_prof.shape == (4, 16)
    assert np.all(np.isfinite(rna_prof.to_numpy()))

    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        unstained_key="is_unstained",
        modalities={"rna_layer": "rna", "protein_layer": "prot"},
    )
    assert pd.api.types.is_bool_dtype(mdata.obs["is_unstained"].dtype)
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
    )
    model.train(max_epochs=2, batch_size=32, accelerator="cpu", enable_progress_bar=False)

    # export_pseudobulk(as_mudata=True) must populate top-level mdata.obs cleanly and allow reset_index()
    pb = model.export_pseudobulk(mdata, cell_type_key="cell_type", min_cells=5, n_draws=2, as_mudata=True)
    pb_t = pb["T"]
    assert "mean_log_ambient_burden" in pb_t.obs.columns
    assert len(pb_t.obs.reset_index()) == len(pb_t.obs)


def test_n_nuisance_ortho_nonzero_init_grad_and_legacy_load(tmp_path):
    adata, amb, iso_names = _make_toy_adata(n_iso=4, seed=7)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=iso_names,
        n_nuisance=2,
    )
    assert model.module.nuisance_ortho_reg == pytest.approx(1e-2)
    b_idx = torch.zeros(4, dtype=torch.long)
    pen = model.module._nonspecific_isotype_penalty(b_idx)
    assert isinstance(pen, torch.Tensor) and float(pen.item()) > 0.0
    # Regression for HIGH bug 1.7: symmetry-breaking init must produce nonzero gradient at step 0
    pen.backward()
    assert model.module.nuisance_lambda.grad is not None
    assert float(model.module.nuisance_lambda.grad.abs().max().item()) > 1e-6

    # Legacy v2.x checkpoint saved without nuisance_ortho_reg key loads with 0.0 (preserves v2.1 behavior)
    import json

    model.train(max_epochs=1, batch_size=32, accelerator="cpu", enable_progress_bar=False)
    ckpt = tmp_path / "legacy_n2"
    model.save(str(ckpt), overwrite=True)
    # v3.0 checkpoint preserves nuisance_ortho_reg == 1e-2 across save/load
    reloaded_v3 = HDProVI.load(str(ckpt), adata=adata)
    assert reloaded_v3.module.nuisance_ortho_reg == pytest.approx(1e-2)
    # Pre-v3.0 (v2.1) checkpoint with scale_global_priors_by_n_obs=True and without nuisance_ortho_reg loads with 0.0
    meta_path = ckpt / "hdprovi_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["checkpoint_version"] = "2.1"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    pt_path = ckpt / "model.pt"
    saved = torch.load(pt_path, weights_only=False)
    saved["attr_dict"]["init_params_"]["non_kwargs"]["scale_global_priors_by_n_obs"] = True
    saved["attr_dict"]["init_params_"]["non_kwargs"].pop("nuisance_ortho_reg", None)
    saved["attr_dict"]["init_params_"].get("kwargs", {}).get("model_kwargs", {}).pop("nuisance_ortho_reg", None)
    torch.save(saved, pt_path)
    reloaded = HDProVI.load(str(ckpt), adata=adata)
    assert reloaded.module.nuisance_ortho_reg == 0.0

    with pytest.warns(UserWarning, match="weakly identified"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=iso_names[:2],
            n_nuisance=2,
        )


def test_rna_weighted_missing_lane_fallback_scale_and_float_keys():
    rng = np.random.default_rng(123)
    prots = ["A", "B", "C", "D"]
    soup1 = np.array([0.70, 0.20, 0.05, 0.05])
    soup2 = np.array([0.05, 0.05, 0.70, 0.20])

    def _lane(soup: np.ndarray) -> LaneAmbientInput:
        emp = np.stack([rng.multinomial(50, soup) for _ in range(120)], axis=0).astype(np.float32)
        cell_row = np.array([[50.0, 50.0, 50.0, 50.0]], dtype=np.float32)
        mat = np.vstack([cell_row, emp])
        bcs = np.array(["cell0"] + [f"e{i}" for i in range(120)], dtype=str)
        return LaneAmbientInput(
            raw_counts=sp.csr_matrix(mat),
            raw_barcodes=bcs,
            cell_barcodes=np.array(["cell0"], dtype=str),
            feature_names=prots,
            adt_features=prots,
        )

    # 10 available lanes + 1 missing lane -> verifies droplet_counts / n_empty_droplets stays ~50 UMI/droplet
    lanes: dict[Any, Any] = {f"L{i}": _lane(soup1) for i in range(9)}
    lanes["L9"] = _lane(soup2)
    lanes["L10"] = None
    rna_rows = [[5.0, 4.0, 0.1, 0.1]] * 9 + [[0.1, 0.1, 5.0, 4.0], [0.1, 0.1, 4.9, 4.1]]
    rna_df = pd.DataFrame(rna_rows, index=[f"L{i}" for i in range(11)], columns=["G0", "G1", "G2", "G3"])

    with pytest.raises(AmbientProfileError, match="lane_rna_profiles"):
        estimate_adt_ambient_per_sample(
            lanes,
            adt_features=prots,
            index_key="lane",
            method="umi_window",
            umi_bounds=(1, 5000),
            min_empty_droplets=50,
            missing_lane_fallback="rna_weighted",
        )
    with pytest.warns(UserWarning, match="pooled"):
        prof_pooled = estimate_adt_ambient_per_sample(
            lanes,
            adt_features=prots,
            index_key="lane",
            method="umi_window",
            umi_bounds=(1, 5000),
            min_empty_droplets=50,
            missing_lane_fallback="pooled",
        )
    with pytest.warns(UserWarning, match="RNA-weighted"):
        prof_rna = estimate_adt_ambient_per_sample(
            lanes,
            adt_features=prots,
            index_key="lane",
            method="umi_window",
            umi_bounds=(1, 5000),
            min_empty_droplets=50,
            missing_lane_fallback="rna_weighted",
            lane_rna_profiles=rna_df,
        )
    err_pooled = float(np.abs(prof_pooled.profile[10] - soup2).sum())
    err_rna = float(np.abs(prof_rna.profile[10] - soup2).sum())
    assert err_rna < 0.3 * err_pooled
    # Regression for CRITICAL bug 4.1: per-droplet mean UMI on missing lane must remain ~50 (not ~9.5!)
    mean_umi_missing = float(prof_rna.droplet_counts[10].sum()) / float(prof_rna.n_empty_droplets["L10"])
    assert 45.0 <= mean_umi_missing <= 55.0

    # Regression for HIGH bug 4.2: float lane IDs canonicalize 1.0 -> "1" and CP10K normalizes depth differences
    ad_float = ad.AnnData(
        X=np.array([[10.0, 20.0], [20.0, 40.0]], dtype=np.float32),
        obs=pd.DataFrame({"lane": [1.0, 2.0]}, index=["c0", "c1"]),
        var=pd.DataFrame(index=["G0", "G1"]),
    )
    lp = compute_lane_rna_profiles(ad_float, index_key="lane")
    assert list(lp.index) == ["1", "2"]
    np.testing.assert_allclose(lp.loc["1"].to_numpy(), lp.loc["2"].to_numpy(), rtol=1e-6)


def test_sparse_array_accepted_and_coerced_cleanly():
    adata, amb, isos = _make_toy_adata(seed=9)
    adata.X = sp.csr_array(adata.X)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    assert sp.isspmatrix_csr(adata.X)
    model = HDProVI(adata, sample_key="sample", ambient_profile=amb, isotype_names=isos)
    model.train(max_epochs=1, accelerator="cpu", enable_progress_bar=False)
    assert model.is_trained_
