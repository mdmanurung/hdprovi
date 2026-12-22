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
            max_exact=1000,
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
    dec_prop = decompose_sample_divergence(emb_prop, sids_prop, cts_prop, method="gaussian")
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
    dec_state = decompose_sample_divergence(emb_state, sids_state, cts_state, method="gaussian")
    assert float(dec_state["composition"].sel(sample_x="S0", sample_y="S1")) < 1e-6
    assert float(dec_state["cell_state"].sel(sample_x="S0", sample_y="S1")) > 5.0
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

    div_z = model.get_sample_divergence(adata, density_estimator="knn", k=10, latent="z")
    div_u = model.get_sample_divergence(adata, density_estimator="knn", k=10, latent="u")
    assert div_z.attrs["latent"] == "z"
    assert div_u.attrs["latent"] == "u"
    assert div_z.shape == (8, 8)
    assert not np.allclose(div_z.values, div_u.values)

    emb_df = model.get_sample_embedding(adata=adata, density_estimator="knn", k=10, n_bootstrap=4, random_state=0)
    assert "procrustes_stability" in emb_df.attrs
    assert "displacement_sd" in emb_df.columns
    assert 0.0 <= emb_df.attrs["procrustes_stability"]["procrustes_correlation_mean"] <= 1.0

    grp_res = model.sample_group_test(
        "condition",
        divergence=div_z,
        adata=adata,
        batch_key="batch",
        min_samples_per_group=4,
        max_exact=100,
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
        max_exact=100,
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
        max_exact=100,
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

    # 4. audit_sample_effects matched half-sample null yields positive finite SNR near ~1
    lat_null = rng.normal(0.0, 1.0, size=(400, 4))
    s_null = np.repeat(["S0", "S1", "S2", "S3"], 100)
    aud = audit_sample_effects(
        lat_null, s_null, k=10, n_splits=3, density_estimator="knn", dist_metric="KL", random_state=0
    )
    assert aud["within_sample_floor_median"] > 0.0
    assert 0.0 < aud["signal_to_noise_ratio"] < 3.0

    # 5. decompose_sample_divergence reports covered_mass and warns when types are skipped
    cts_sparse = np.array(["T"] * 20 + ["RARE"] * 2)
    s_two = np.array(["S0"] * 11 + ["S1"] * 11)
    lat_two = rng.normal(0.0, 1.0, size=(22, 3))
    with pytest.warns(UserWarning, match="skipped"):
        dec = decompose_sample_divergence(lat_two, s_two, cts_sparse, min_cells_per_type=5, method="gaussian")
    assert "covered_mass" in dec.data_vars
    assert float(dec["covered_mass"].sel(sample_x="S0", sample_y="S1").values) < 1.0
