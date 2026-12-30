"""Phase 5 tests for PERMANOVA/PERMDISP, divergence decomposition, Procrustes stability, and null-floor audit."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import f_oneway

from hdprovi import (
    HDProVI,
    audit_sample_effects,
    decompose_sample_divergence,
    sample_group_test,
)


def test_permanova_exact_enumeration_analytical_anova_match_and_permdisp():
    """PERMANOVA matches 1D ANOVA F exactly, enumerates 4v4 splits, enforces min_samples, and detects PERMDISP."""
    rng = np.random.default_rng(42)

    # 1. Exact analytical parity: on 1D Euclidean distances, PERMANOVA F == 1-way ANOVA F to 1e-10
    x1d = np.array([0.1, 0.3, -0.2, 0.0, 2.5, 2.8, 2.3, 2.6])
    dist_1d = cdist(x1d[:, None], x1d[:, None], metric="euclidean")
    sample_names = [f"S_{i}" for i in range(8)]
    obs = pd.DataFrame(
        {
            "sample": sample_names,
            "group": ["A"] * 4 + ["B"] * 4,
            "batch_aliased": ["B0"] * 4 + ["B1"] * 4,
        }
    )

    # Default min_samples_per_group=8 refuses 4 vs 4
    with pytest.raises(ValueError, match="Underpowered"):
        sample_group_test(dist_1d, obs, sample_key="sample", group_key="group", samples=sample_names)

    with pytest.warns(UserWarning, match="perfectly aliased"):
        res = sample_group_test(
            dist_1d,
            obs,
            sample_key="sample",
            group_key="group",
            samples=sample_names,
            batch_key="batch_aliased",
            min_samples_per_group=4,
        )
    f_anova, _ = f_oneway(x1d[:4], x1d[4:])
    assert res["permanova"]["F"] == pytest.approx(float(f_anova), rel=1e-10, abs=1e-10)
    assert res["permanova"]["exact"] is True
    assert res["permanova"]["n_permutations"] == math.comb(8, 4)
    assert res["permanova"]["pvalue"] <= 2.0 / 70.0 + 1e-12
    assert res["confounders"]["batch_aliased"] is True

    # 2. PERMDISP detects dispersion-only difference (same centroid, 6x wider spread in B)
    pts_a = rng.normal(0.0, 0.3, size=(10, 3))
    pts_b = rng.normal(0.0, 2.5, size=(10, 3))
    pts = np.vstack([pts_a, pts_b])
    dist_disp = cdist(pts, pts, metric="euclidean")
    s20 = [f"S_{i}" for i in range(20)]
    obs20 = pd.DataFrame({"sample": s20, "group": ["A"] * 10 + ["B"] * 10})
    res_disp = sample_group_test(
        dist_disp,
        obs20,
        sample_key="sample",
        group_key="group",
        samples=s20,
        min_samples_per_group=8,
        n_permutations=499,
        random_state=0,
    )
    assert res_disp["permdisp"]["pvalue"] < 0.05
    assert res_disp["permdisp"]["dispersion_warning"] is True

    # 3. 3-level group runs pairwise BH contrasts
    pts3 = np.vstack([rng.normal(0.0, 0.3, (8, 2)), rng.normal(3.0, 0.3, (8, 2)), rng.normal(-3.0, 0.3, (8, 2))])
    s24 = [f"S_{i}" for i in range(24)]
    obs24 = pd.DataFrame({"sample": s24, "group": ["G0"] * 8 + ["G1"] * 8 + ["G2"] * 8})
    res3 = sample_group_test(
        cdist(pts3, pts3),
        obs24,
        sample_key="sample",
        group_key="group",
        samples=s24,
        min_samples_per_group=8,
        n_permutations=199,
        pairwise=True,
        random_state=0,
    )
    assert len(res3["pairwise"]) == 3
    assert "padj" in res3["pairwise"].columns
    assert (res3["pairwise"]["padj"] < 0.05).all()


def test_decompose_sample_divergence_proportion_vs_state_orthogonality():
    """Chain-rule divergence decomposition separates proportion-only vs within-type state-only shifts."""
    rng = np.random.default_rng(7)

    # Case A: Proportion-only shift (80/20 vs 20/80, identical Gaussian per cell type)
    emb_prop = np.vstack(
        [
            rng.normal([0.0, 0.0], 0.5, size=(160, 2)),
            rng.normal([6.0, 0.0], 0.5, size=(40, 2)),
            rng.normal([0.0, 0.0], 0.5, size=(40, 2)),
            rng.normal([6.0, 0.0], 0.5, size=(160, 2)),
        ]
    )
    sids_prop = np.array(["S0"] * 200 + ["S1"] * 200)
    cts_prop = np.array(["T"] * 160 + ["B"] * 40 + ["T"] * 40 + ["B"] * 160)
    dec_prop = decompose_sample_divergence(emb_prop, sids_prop, cts_prop, k=10)
    assert float(dec_prop["composition"].sel(sample_x="S0", sample_y="S1")) > 1.0
    assert float(dec_prop["state_fraction"].sel(sample_x="S0", sample_y="S1")) < 0.15

    # Case B: State-only shift (50/50 in both samples, T_cell shifted by +4 in S1)
    emb_state = np.vstack(
        [
            rng.normal([0.0, 0.0], 0.5, size=(100, 2)),
            rng.normal([6.0, 0.0], 0.5, size=(100, 2)),
            rng.normal([0.0, 4.0], 0.5, size=(100, 2)),
            rng.normal([6.0, 0.0], 0.5, size=(100, 2)),
        ]
    )
    sids_state = np.array(["S0"] * 200 + ["S1"] * 200)
    cts_state = np.array(["T"] * 100 + ["B"] * 100 + ["T"] * 100 + ["B"] * 100)
    dec_state = decompose_sample_divergence(emb_state, sids_state, cts_state, k=10)
    assert float(dec_state["composition"].sel(sample_x="S0", sample_y="S1")) < 1e-6
    assert float(dec_state["cell_state"].sel(sample_x="S0", sample_y="S1")) > 3.0
    assert float(dec_state["state_fraction"].sel(sample_x="S0", sample_y="S1")) > 0.99


def test_audit_sample_effects_separates_planted_shift_from_null():
    """Half-sample split floor gives SNR ~ 1 on null samples and SNR >> 2 on shifted samples."""
    rng = np.random.default_rng(11)
    sids = np.repeat(["S0", "S1", "S2", "S3"], 120)

    emb_null = rng.normal(0.0, 1.0, size=(480, 4))
    aud_null = audit_sample_effects(emb_null, sids, k=15, n_splits=3, random_state=0)
    assert aud_null["signal_to_noise_ratio"] < 2.0

    offsets = np.repeat(np.array([[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0]]), 120, axis=0)
    emb_shift = rng.normal(0.0, 1.0, size=(480, 4)) + offsets
    aud_shift = audit_sample_effects(emb_shift, sids, k=15, n_splits=3, random_state=0)
    assert aud_shift["signal_to_noise_ratio"] > 3.0


def test_hdprovi_cohort_stats_latent_u_vs_z_and_procrustes_stability(synthetic_multidonor_citeseq):
    """End-to-end HDProVI get_sample_divergence(latent='u'|'z'), Procrustes stability, PERMANOVA, split, and audit."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=6, n_latent_u=4)
    model.train(max_epochs=4, accelerator="cpu", batch_size=64)

    div_z = model.get_sample_divergence(adata, k=10, latent="z")
    div_u = model.get_sample_divergence(adata, k=10, latent="u")
    assert div_z.attrs["latent"] == "z"
    assert div_u.attrs["latent"] == "u"
    assert div_z.shape == (8, 8)
    assert not np.allclose(div_z.values, div_u.values)

    emb_df = model.get_sample_embedding(adata=adata, k=10, n_bootstrap=4, random_state=0)
    assert "procrustes_stability" in emb_df.attrs
    assert "displacement_sd" in emb_df.columns
    assert 0.0 <= emb_df.attrs["procrustes_stability"]["procrustes_correlation_mean"] <= 1.0

    grp_res = model.sample_group_test(
        "condition",
        divergence=div_z,
        adata=adata,
        batch_key="batch",
        min_samples_per_group=4,
    )
    assert grp_res["permanova"]["exact"] is True
    assert grp_res["permanova"]["n_permutations"] == 70
    assert grp_res["confounders"]["batch_aliased"] is False

    dec = model.decompose_sample_divergence("cell_type", adata=adata)
    assert {"composition", "cell_state", "total", "state_fraction"} <= set(dec.data_vars)

    aud = model.audit_sample_effects(adata=adata, k=10, n_splits=2)
    assert np.isfinite(aud["within_sample_floor_median"])
    assert np.isfinite(aud["between_sample_median"])


def test_audit_regressions_cohort_stats_pcoa_permdisp_perms_and_audit():
    """Regressions for Batch 3 cohort-stats findings: PCoA order, fast multiset perms, PERMDISP residuals, KNN bootstrap, null-floor SNR."""
    import time

    import xarray as xr

    from hdprovi.model._cohort_v2 import (
        audit_sample_effects,
        decompose_sample_divergence,
        generate_design_permutations,
        procrustes_mds_stability,
        sample_group_test,
    )

    # 1. Exact multiset permutations on unbalanced (12, 1, 1) finishes in milliseconds (not 14! hang)
    t0 = time.perf_counter()
    perms, is_exact, design = generate_design_permutations(
        np.array(["A"] * 12 + ["B", "C"]),
        max_exact=500,
        n_permutations=100,
        rng=np.random.default_rng(0),
    )
    elapsed = time.perf_counter() - t0
    assert is_exact is True
    assert design == "unblocked"
    assert len(perms) == 182
    assert elapsed < 1.0

    # Confounded strata raises ValueError cleanly
    with pytest.raises(ValueError, match="confounded"):
        generate_design_permutations(
            np.array(["ctrl", "ctrl", "trt", "trt"]),
            strata=np.array(["s0", "s0", "s1", "s1"]),
        )

    # 2. PCoA PC1 aligns with dominant axis (n_cells correlation |rho| > 0.99) + centroid-centered PERMDISP under large location shift
    n_s = 16
    sids = [f"S_{i}" for i in range(n_s)]
    n_cells = np.linspace(100, 1600, n_s)
    # 1D metric distance purely proportional to n_cells -> PC1 must match n_cells monotonically
    d_1d = np.abs(n_cells[:, None] - n_cells[None, :])
    da_1d = xr.DataArray(
        d_1d,
        dims=("sample_x", "sample_y"),
        coords={"sample_x": sids, "sample_y": sids, "n_cells": ("sample_x", n_cells)},
    )
    meta_1d = pd.DataFrame({"sample": sids, "condition": ["A"] * (n_s // 2) + ["B"] * (n_s // 2), "n_cells": n_cells})
    res_1d = sample_group_test(
        da_1d,
        meta_1d,
        sample_key="sample",
        group_key="condition",
        min_samples_per_group=4,
        n_permutations=199,
        random_state=0,
    )
    assert abs(res_1d["confounders"]["n_cells_pc1_spearman"]) > 0.99

    # Large pure location shift with IDENTICAL within-group dispersion -> PERMDISP must NOT fire false positive
    rng = np.random.default_rng(42)
    pts_a = rng.normal(0.0, 1.0, size=(8, 3))
    pts_b = rng.normal(0.0, 1.0, size=(8, 3)) + np.array([25.0, 0.0, 0.0])
    pts = np.vstack([pts_a, pts_b])
    d_shift = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    da_shift = xr.DataArray(d_shift, dims=("sample_x", "sample_y"), coords={"sample_x": sids, "sample_y": sids})
    res_shift = sample_group_test(
        da_shift,
        meta_1d,
        sample_key="sample",
        group_key="condition",
        min_samples_per_group=4,
        n_permutations=299,
        random_state=0,
    )
    assert res_shift["permanova"]["pvalue"] < 0.01
    assert res_shift["permdisp"]["pvalue"] > 0.05
    assert res_shift["permdisp"]["dispersion_warning"] is False

    # Degenerate zero distance matrix -> NaN F produces NaN p-value and dispersion_warning=False
    da_zero = xr.DataArray(
        np.zeros((n_s, n_s)), dims=("sample_x", "sample_y"), coords={"sample_x": sids, "sample_y": sids}
    )
    res_zero = sample_group_test(
        da_zero,
        meta_1d,
        sample_key="sample",
        group_key="condition",
        min_samples_per_group=4,
        n_permutations=49,
        random_state=0,
    )
    assert res_zero["permanova"]["pvalue"] == 1.0
    assert res_zero["permdisp"]["pvalue"] == 1.0
    assert res_zero["permdisp"]["dispersion_warning"] is False

    # Degenerate 1-sample-per-group (n == k -> NaN F) produces NaN p-values and dispersion_warning=False
    da_deg = xr.DataArray(
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        dims=("sample_x", "sample_y"),
        coords={"sample_x": ["a", "b"], "sample_y": ["a", "b"]},
    )
    meta_deg = pd.DataFrame({"sample": ["a", "b"], "condition": ["A", "B"]})
    res_deg = sample_group_test(
        da_deg, meta_deg, sample_key="sample", group_key="condition", min_samples_per_group=1, random_state=0
    )
    assert np.isnan(res_deg["permanova"]["pvalue"])
    assert np.isnan(res_deg["permdisp"]["pvalue"])
    assert res_deg["permdisp"]["dispersion_warning"] is False

    # 3. KNN Procrustes bootstrap uses subsample without replacement (no zero-distance collapse) -> 100% success
    lat_boot = rng.normal(0.0, 1.0, size=(160, 4))
    s_boot = np.repeat(["S0", "S1", "S2", "S3"], 40)
    stab = procrustes_mds_stability(
        lat_boot,
        s_boot,
        samples=["S0", "S1", "S2", "S3"],
        base_coords=rng.normal(0.0, 1.0, size=(4, 2)),
        n_boot=5,
        density_estimator="knn",
        k=3,
        dist_metric="JS",
        random_state=0,
    )
    assert stab["n_boot_succeeded"] == 5
    assert np.isfinite(stab["procrustes_correlation_mean"])

    # 4. audit_sample_effects matched half-sample null yields positive floor and low SNR (clamped KL >= 0)
    lat_null = rng.normal(0.0, 1.0, size=(400, 4))
    s_null = np.repeat(["S0", "S1", "S2", "S3"], 100)
    aud = audit_sample_effects(lat_null, s_null, k=10, n_splits=3, dist_metric="KL", random_state=0)
    assert aud["within_sample_floor_median"] > 0.0
    assert 0.0 <= aud["signal_to_noise_ratio"] < 3.0

    # 5. decompose_sample_divergence reports covered_mass and warns when types are skipped
    cts_sparse = np.array(["T"] * 20 + ["RARE"] * 2)
    s_two = np.array(["S0"] * 11 + ["S1"] * 11)
    lat_two = rng.normal(0.0, 1.0, size=(22, 3))
    with pytest.warns(UserWarning, match="skipped"):
        dec = decompose_sample_divergence(lat_two, s_two, cts_sparse, k=5)
    assert "covered_mass" in dec.data_vars
    assert float(dec["covered_mass"].sel(sample_x="S0", sample_y="S1").values) < 1.0


def test_stage3_cohort_stats_wins():
    """Verify size-matched decompose_sample_divergence, tiny-sample skip in audit, unconditional Wd*, and DA parity."""
    import hdprovi.model._cohort as cohort_mod

    rng = np.random.default_rng(123)

    # 1. decompose_sample_divergence: pure composition shift (800v150 T, 150v800 B) has near-zero fake state_fraction
    state_fracs = []
    for rep in range(10):
        r = np.random.default_rng(100 + rep)
        emb = np.vstack(
            [
                r.normal([0.0, 0.0, 0.0, 0.0], 1.0, size=(800, 4)),
                r.normal([5.0, 0.0, 0.0, 0.0], 1.0, size=(150, 4)),
                r.normal([0.0, 0.0, 0.0, 0.0], 1.0, size=(150, 4)),
                r.normal([5.0, 0.0, 0.0, 0.0], 1.0, size=(800, 4)),
            ]
        )
        sids = np.array(["S0"] * 950 + ["S1"] * 950)
        cts = np.array(["T"] * 800 + ["B"] * 150 + ["T"] * 150 + ["B"] * 800)
        dec = decompose_sample_divergence(emb, sids, cts, k=20, random_state=rep)
        state_fracs.append(float(dec["state_fraction"].sel(sample_x="S0", sample_y="S1")))
    assert float(np.mean(state_fracs)) < 0.05

    # 2. audit_sample_effects: a 14-cell tiny outlier sample is skipped without degrading k_used=20 or clean SNR
    offsets = np.repeat(np.array([[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0]]), 120, axis=0)
    emb_clean = rng.normal(0.0, 1.0, size=(480, 4)) + offsets
    sids_clean = np.repeat(["S0", "S1", "S2", "S3"], 120)
    aud_clean = audit_sample_effects(emb_clean, sids_clean, k=20, n_splits=3, random_state=0)

    emb_with_tiny = np.vstack([emb_clean, rng.normal(0.0, 1.0, size=(14, 4))])
    sids_with_tiny = np.concatenate([sids_clean, np.repeat("TINY", 14)])
    with pytest.warns(UserWarning, match="TINY"):
        aud_tiny = audit_sample_effects(emb_with_tiny, sids_with_tiny, k=20, n_splits=3, random_state=0)
    assert aud_tiny["k_used"] == 20
    assert aud_tiny["skipped_samples"] == ["TINY"]
    assert bool(aud_tiny["per_sample"].loc["TINY", "skipped"]) is True
    assert np.isnan(aud_tiny["per_sample"].loc["TINY", "within_sample_floor"])
    assert aud_tiny["signal_to_noise_ratio"] == pytest.approx(aud_clean["signal_to_noise_ratio"], rel=1e-12)

    # 3. sample_group_test: unconditional Wd_star on unbalanced homoscedastic groups; balanced stays F
    pts_bal = np.vstack([rng.normal(0.0, 1.0, (8, 4)), rng.normal(0.0, 1.0, (8, 4))])
    s16 = [f"S_{i}" for i in range(16)]
    obs16 = pd.DataFrame({"sample": s16, "group": ["A"] * 8 + ["B"] * 8})
    res_bal = sample_group_test(
        cdist(pts_bal, pts_bal),
        obs16,
        sample_key="sample",
        group_key="group",
        samples=s16,
        n_permutations=99,
        random_state=0,
    )
    assert res_bal["permanova"]["statistic_used"] == "F"

    pts_unbal = np.vstack([rng.normal(0.0, 1.0, (8, 4)), rng.normal(0.0, 1.0, (16, 4))])
    s24 = [f"S_{i}" for i in range(24)]
    obs24 = pd.DataFrame({"sample": s24, "group": ["A"] * 8 + ["B"] * 16})
    res_unbal = sample_group_test(
        cdist(pts_unbal, pts_unbal),
        obs24,
        sample_key="sample",
        group_key="group",
        samples=s24,
        n_permutations=199,
        random_state=0,
    )
    assert res_unbal["permdisp"]["pvalue"] > 0.05
    assert res_unbal["permanova"]["statistic_used"] == "Wd_star"

    # 4. differential_abundance_test: chunk-vectorized permutations match scalar aggregate bit-for-bit
    n_s = 12
    samples_da = [f"S_{i:02d}" for i in range(n_s)]
    rows = [
        {"sample": s, "cond": "A" if i < 6 else "B", "ct": "T" if c < 10 else ("B" if c < 18 else "M")}
        for i, s in enumerate(samples_da)
        for c in range(24)
    ]
    obs_da = pd.DataFrame(rows, index=[f"c_{i}" for i in range(len(rows))])
    u_emb = rng.normal(0.0, 1.0, size=(len(obs_da), 4))
    u_emb[(obs_da["ct"] == "T") & (obs_da["cond"] == "A")] += np.array([1.5, 0.0, 0.0, 0.0])

    class _DummyModel:
        def _validate_anndata(self, a):
            return a

        def get_latent_representation(self, *_a, **_k):
            return u_emb

    adata_da = type("A", (), {"obs": obs_da, "n_obs": len(obs_da), "obs_names": obs_da.index})()
    fast_res = cohort_mod.differential_abundance_test(
        _DummyModel(),
        adata=adata_da,
        sample_key="sample",
        group_key="cond",
        cell_type_key="ct",
        validated_sample_order=samples_da,
        k=15,
        min_samples_per_group=6,
        max_exact=100,
        n_permutations=99,
        random_state=7,
    )
    # Compare against scalar fallback by hiding _knn_counts
    orig_da = cohort_mod.differential_abundance

    def _no_knn_attrs(*args, **kwargs):
        ds, agg = orig_da(*args, **kwargs)
        ds.attrs.pop("_knn_counts", None)
        ds.attrs.pop("_knn_n_ref", None)
        return ds, agg

    cohort_mod.differential_abundance = _no_knn_attrs
    try:
        slow_res = cohort_mod.differential_abundance_test(
            _DummyModel(),
            adata=adata_da,
            sample_key="sample",
            group_key="cond",
            cell_type_key="ct",
            validated_sample_order=samples_da,
            k=15,
            min_samples_per_group=6,
            max_exact=100,
            n_permutations=99,
            random_state=7,
        )
    finally:
        cohort_mod.differential_abundance = orig_da

    np.testing.assert_allclose(fast_res["statistic"].to_numpy(), slow_res["statistic"].to_numpy(), rtol=0.0, atol=1e-13)
    np.testing.assert_array_equal(fast_res["pvalue"].to_numpy(), slow_res["pvalue"].to_numpy())
    np.testing.assert_array_equal(fast_res["padj"].to_numpy(), slow_res["padj"].to_numpy())
