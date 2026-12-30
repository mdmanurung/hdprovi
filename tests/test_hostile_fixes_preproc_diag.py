"""Comprehensive regression tests for Batch 4 hostile-review fixes (preprocessing, diagnostics, plots, mixin)."""

from __future__ import annotations

import json
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch
import xarray as xr

from hdprovi import (
    AmbientProfile,
    AmbientProfileError,
    DiagnosticFlag,
    DiagnosticReport,
    DiagnosticThresholds,
    FeatureMismatchError,
    HDProVI,
    LaneAmbientInput,
    RnaAmbientProfile,
    compute_lane_rna_profiles,
    estimate_adt_ambient,
    estimate_adt_ambient_per_sample,
    estimate_rna_ambient,
    estimate_rna_ambient_level,
    estimate_rna_ambient_per_sample,
)
from hdprovi.diagnostics import (
    check_ambient_isotype_calibration,
    check_donor_ppc,
    check_latent_disentanglement,
    check_protein_collapse,
    check_rna_protein_concordance,
    check_seed_stability,
    plot_decontamination_diff,
    plot_diagnostic_report,
    protein_cell_diff,
    protein_feature_diff,
    run_diagnostics,
)
from hdprovi.diagnostics._latent import _cv_balanced_accuracy, _knn_label_entropy
from hdprovi.preprocessing._ambient import _coerce_row_key, _log_stats
from hdprovi.preprocessing._digest import feature_digest
from tests._simulate_adt import ISOTYPES, simulate_citeseq


def _tiny_trained_model(
    *,
    seed: int = 0,
    noise_model: str = "ambient_isotype",
    with_unstained: bool = False,
    measured_by_sample: dict[str, list[str]] | None = None,
    epochs: int = 2,
):
    adata, _, empties = simulate_citeseq(seed=seed, cells_per_donor=25, n_empty=400)
    prof = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    if with_unstained:
        unst = np.zeros(adata.n_obs, dtype=bool)
        unst[:25] = True
        adata.obs["is_unstained"] = unst
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein",
        sample_key="donor",
        batch_key="batch",
        unstained_key="is_unstained" if with_unstained else None,
    )
    kwargs: dict = {"n_latent": 6, "n_latent_u": 4}
    if noise_model != "totalvi":
        kwargs["ambient_profile"] = prof
    if noise_model == "ambient_isotype":
        kwargs["isotype_names"] = ISOTYPES
    if measured_by_sample is not None:
        kwargs["measured_proteins_by_sample"] = measured_by_sample
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = HDProVI(adata, sample_key="donor", protein_noise_model=noise_model, **kwargs)
    if epochs > 0:
        model.train(max_epochs=epochs, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    else:
        model.is_trained_ = True
    return model, adata, prof


# ---------------------------------------------------------------------------
# P0-28: estimate_adt_ambient hardening & scAR initialization/smoothing
# ---------------------------------------------------------------------------


def test_p028_adt_ambient_dtypes_float16_duplicates_and_validation():
    rng = np.random.default_rng(0)
    n_cells, n_empty, n_feat = 10, 60, 6
    bcs = [f"bc_{i}" for i in range(n_cells + n_empty)]
    feats = [f"P{j}" for j in range(n_feat)]
    base = rng.poisson(3, size=(n_cells + n_empty, n_feat)).astype(np.float64)
    base[n_cells:, 0] = np.maximum(base[n_cells:, 0], 1)

    # Complex dtype rejected
    with pytest.raises(AmbientProfileError, match="non-negative integer"):
        estimate_adt_ambient(
            base.astype(np.complex128), bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(1, 1000)
        )

    # 2D raw_barcodes rejected
    with pytest.raises(AmbientProfileError, match="1D"):
        estimate_adt_ambient(
            base, np.array(bcs).reshape(-1, 1), bcs[:n_cells], feats, method="umi_window", umi_bounds=(1, 1000)
        )

    # bool and < 2 min_empty_droplets rejected
    with pytest.raises(AmbientProfileError, match="min_empty_droplets"):
        estimate_adt_ambient(
            base, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(1, 1000), min_empty_droplets=True
        )
    with pytest.raises(AmbientProfileError, match="min_empty_droplets"):
        estimate_adt_ambient(
            base, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(1, 1000), min_empty_droplets=1
        )

    # float16 with row totals exceeding 65504 handled safely via float64 conversion & sums
    f16 = np.full((n_cells + n_empty, n_feat), 16000.0, dtype=np.float16)  # row sum = 96000 > float16 max 65504
    prof_f16 = estimate_adt_ambient(
        f16,
        bcs,
        bcs[:n_cells],
        feats,
        method="umi_window",
        umi_bounds=(1, 100_000),
        max_adt_umi=100_000,
    )
    np.testing.assert_allclose(prof_f16.profile, np.full(n_feat, 1.0 / n_feat), atol=1e-6)

    # Duplicate entries in CSR canonicalized cleanly and match summed canonical matrix
    dup_csr_raw = sp.csr_matrix(
        (
            np.array([2.0, 3.0] * (n_cells + n_empty)),
            np.zeros(2 * (n_cells + n_empty), dtype=np.int32),
            np.arange(0, 2 * (n_cells + n_empty) + 1, 2, dtype=np.int32),
        ),
        shape=(n_cells + n_empty, n_feat),
    )
    assert not dup_csr_raw.has_canonical_format
    canon = dup_csr_raw.copy()
    canon.sum_duplicates()
    p_dup = estimate_adt_ambient(dup_csr_raw, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(1, 100))
    p_can = estimate_adt_ambient(canon, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(1, 100))
    np.testing.assert_allclose(p_dup.profile, p_can.profile)
    np.testing.assert_allclose(p_dup.droplet_counts, p_can.droplet_counts)

    # umi_window honors low = 0 and validates finite non-bool bounds
    zero_empties = base.copy()
    zero_empties[n_cells : n_cells + 30, :] = 0.0
    p_low0 = estimate_adt_ambient(
        zero_empties, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(0, 500), min_empty_droplets=50
    )
    assert p_low0.n_cell_free == n_empty

    with pytest.raises(AmbientProfileError, match="umi_bounds"):
        estimate_adt_ambient(base, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(False, 100))  # type: ignore[arg-type]
    with pytest.raises(AmbientProfileError, match="umi_bounds"):
        estimate_adt_ambient(base, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(0, float("inf")))
    with pytest.raises(AmbientProfileError, match="umi_bounds"):
        estimate_adt_ambient(base, bcs, bcs[:n_cells], feats, method="umi_window", umi_bounds=(1000, 2000))


def test_p028_scar_excludes_cells_from_init_and_rejects_zero_padded_adt_only():
    rng = np.random.default_rng(11)
    n_cells, n_empty, n_rna, n_adt = 50, 300, 15000, 10
    # Draw sparse transcriptome + ADT empty droplets so scAR passes cleanly
    adt_soup = rng.dirichlet(np.ones(n_adt) * 2.0)
    emp_adt = rng.poisson(10.0 * adt_soup[None, :], size=(n_empty, n_adt)).astype(np.float32)
    emp_rna_rows = np.repeat(np.arange(n_empty), 4)
    emp_rna_cols = rng.integers(0, n_rna, size=emp_rna_rows.size)
    emp_rna = sp.csr_matrix(
        (np.ones(emp_rna_rows.size, dtype=np.float32), (emp_rna_rows, emp_rna_cols)), shape=(n_empty, n_rna)
    )
    emp = sp.hstack([emp_rna, sp.csr_matrix(emp_adt)]).tocsr()

    cell_adt = rng.poisson(50.0, size=(n_cells, n_adt)).astype(np.float32)
    cell_rna_normal = sp.csr_matrix(rng.poisson(2.0, size=(n_cells, 200)).astype(np.float32))
    cell_rna_pad = sp.hstack([cell_rna_normal, sp.csr_matrix((n_cells, n_rna - 200), dtype=np.float32)]).tocsr()
    cells_normal = sp.hstack([cell_rna_pad, sp.csr_matrix(cell_adt)]).tocsr()
    # Extreme cell-only counts on feature 0 would have poisoned raw_csr[keep] init before fix.
    cells_extreme = cells_normal.tolil()
    cells_extreme[:, 0] = 500_000.0
    cells_extreme = cells_extreme.tocsr()

    bcs = [f"bc_{i}" for i in range(n_cells + n_empty)]
    feats = [f"G{i}" for i in range(n_rna)] + [f"P{j}" for j in range(n_adt)]
    adt_feats = [f"P{j}" for j in range(n_adt)]

    p_norm = estimate_adt_ambient(
        sp.vstack([cells_normal, emp], format="csr"), bcs, bcs[:n_cells], feats, adt_features=adt_feats
    )
    p_ext = estimate_adt_ambient(
        sp.vstack([cells_extreme, emp], format="csr"), bcs, bcs[:n_cells], feats, adt_features=adt_feats
    )
    np.testing.assert_allclose(p_norm.profile, p_ext.profile, rtol=0.0, atol=0.0)
    assert p_norm.n_cell_free == p_ext.n_cell_free

    # Padding an ADT-only matrix with 20,000 all-zero dummy columns must STILL fail closed under scAR!
    adt_only = np.vstack([cell_adt, emp_adt])
    padded_adt = sp.hstack(
        [sp.csr_matrix((n_cells + n_empty, 20_000), dtype=np.float32), sp.csr_matrix(adt_only)], format="csr"
    )
    padded_feats = [f"ZERO_{k}" for k in range(20_000)] + adt_feats
    with pytest.raises(AmbientProfileError, match="whole transcriptome"):
        estimate_adt_ambient(padded_adt, bcs, bcs[:n_cells], padded_feats, adt_features=adt_feats)


# ---------------------------------------------------------------------------
# P0-29 & P0-30: RNA ambient burden estimator & estimation guards
# ---------------------------------------------------------------------------


def test_p029_rna_ambient_level_validation_warnings_and_unbiased_recovery():
    rng = np.random.default_rng(7)
    n_k, per_k, n_g = 12, 60, 180
    true_c = 120.0
    a = np.full(n_g, 1.0, dtype=np.float64)
    a[:24] = np.linspace(5e-4, 3e-3, 24)
    a[24:] = (1.0 - a[:24].sum()) / (n_g - 24)

    blocks = []
    for k in range(n_k):
        # Give realistic ~2,000 UMI/cell endogenous depth on housekeeping genes so 120 ambient UMI (~6%) stays below 25% cap.
        rate = np.full(n_g, true_c) * a + 12.0
        # Distinct marker genes per cluster so KMeans separates all 12 clusters cleanly
        rate[2 * k : 2 * k + 2] = true_c * a[2 * k : 2 * k + 2] + 40.0
        # Zero endogenous expression of all other cluster markers in off-target clusters
        for g in range(24):
            if g // 2 != k:
                rate[g] = true_c * a[g]
        blocks.append(rng.poisson(rate[None, :], size=(per_k, n_g)).astype(np.float32))
    x = np.vstack(blocks)

    est = estimate_rna_ambient_level(x, a, empty_median=10.0, n_clusters=12, seed=0)
    # Pooled off-target clusters eliminate the 4.8x-6x downward order-statistic bias.
    assert 85.0 <= est["c_q15"] <= 155.0, f"Expected c_q15 near true_c={true_c}, got {est['c_q15']}"
    assert 85.0 <= est["c_selected"] <= 155.0, f"Expected near true_c={true_c}, got {est['c_selected']}"
    assert est["n_genes"] >= 12

    # Input validation: 1D, negative, NaN, bool empty_median, invalid n_clusters
    with pytest.raises(ValueError):
        estimate_rna_ambient_level(np.ones(10), np.ones(10), 1.0)
    bad_neg = x[:60].copy()
    bad_neg[0, 0] = -1.0
    with pytest.raises(ValueError):
        estimate_rna_ambient_level(bad_neg, a, 1.0)
    bad_nan = x[:60].copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        estimate_rna_ambient_level(bad_nan, a, 1.0)
    with pytest.raises(ValueError):
        estimate_rna_ambient_level(x[:60], a, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        estimate_rna_ambient_level(x[:60], a, 1.0, n_clusters=1)

    # Fallback warning when n_cells < 50
    with pytest.warns(UserWarning, match="too few cells"):
        fb = estimate_rna_ambient_level(x[:20], a, empty_median=14.0, n_clusters=4, seed=0)
    assert fb["n_genes"] == 0 and fb["c_selected"] == pytest.approx(14.0)


def test_p030_rna_ambient_deep_library_cap_zero_subset_and_permutation_zero_median():
    rng = np.random.default_rng(19)
    n_cells, n_empty, n_debris, n_genes = 60, 80, 30, 40
    genes = [f"G{i}" for i in range(n_genes)]
    # Deep library (~50,000 UMI/cell -> med_cell/10 = 5,000, must cap default max_empty_counts at 200)
    cells_x = rng.poisson(1250.0, size=(n_cells, n_genes)).astype(np.float32)
    soup = np.ones(n_genes, dtype=np.float64)
    soup[:5] = 10.0
    soup[-5:] = 0.0  # zero-count genes in empty droplets
    soup /= soup.sum()
    empty_x = rng.poisson(40.0 * soup[None, :], size=(n_empty, n_genes)).astype(np.float32)
    # Damaged cells at 800 UMI (would have leaked into [10, 5000] without the 200 cap!)
    debris_x = rng.poisson(20.0, size=(n_debris, n_genes)).astype(np.float32)
    raw = sp.csr_matrix(np.vstack([cells_x, empty_x, debris_x]))
    bcs = [f"bc_{i}" for i in range(raw.shape[0])]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        prof = estimate_rna_ambient(raw, bcs, bcs[:n_cells], genes, min_empty_counts=10, min_empty_droplets=30)
    assert prof.settings["max_empty_counts"] == 200
    assert prof.n_empty_droplets["pooled"] <= n_empty

    # Zero-count model_genes subset raises AmbientProfileError (guard runs BEFORE +1e-8 smoothing!)
    with pytest.raises(AmbientProfileError, match="zero ambient RNA mass"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            estimate_rna_ambient(
                raw,
                bcs,
                bcs[:n_cells],
                genes,
                model_genes=genes[-5:],
                min_empty_counts=10,
                min_empty_droplets=30,
            )

    # Low-depth cells where med_cell/10 < min_empty_counts emits warning
    shallow_cells = rng.poisson(0.5, size=(n_cells, n_genes)).astype(np.float32)
    shallow_emp = np.zeros((n_empty, n_genes), dtype=np.float32)
    shallow_emp[:, 0] = 10.0
    raw_sh = sp.csr_matrix(np.vstack([shallow_cells, shallow_emp]))
    with pytest.warns(UserWarning, match="below min_empty_counts"):
        estimate_rna_ambient(
            raw_sh,
            [f"s{i}" for i in range(raw_sh.shape[0])],
            [f"s{i}" for i in range(n_cells)],
            genes,
            min_empty_counts=10,
        )

    # Upper-tail outliers dominating empty counts emits warning
    emp_out = rng.poisson(15.0 * soup[None, :], size=(100, n_genes)).astype(np.float32)
    emp_out[0, :5] = 500.0  # single 2500-UMI debris droplet carrying >50% of empty counts
    raw_out = sp.csr_matrix(np.vstack([cells_x, emp_out]))
    with pytest.warns(UserWarning, match="upper-tail RNA outliers"):
        estimate_rna_ambient(
            raw_out,
            [f"o{i}" for i in range(raw_out.shape[0])],
            [f"o{i}" for i in range(n_cells)],
            genes,
            min_empty_counts=5,
            max_empty_counts=5000,
            min_empty_droplets=30,
        )

    # RnaAmbientProfile.project_to_genes preserves empty_median == 0.0 on exact permutation
    p0 = RnaAmbientProfile(
        gene_names=["G0", "G1", "G2"],
        profile=np.array([0.5, 0.3, 0.2]),
        log_ambient_total=np.array([np.log(20.0)]),
        empty_median=np.array([0.0]),
        n_empty_droplets={"pooled": 50},
    )
    p_perm = p0.project_to_genes(["G2", "G0", "G1"])
    assert float(p_perm.empty_median[0]) == 0.0


# ---------------------------------------------------------------------------
# P0-31 & Preprocessing P1/P2s
# ---------------------------------------------------------------------------


def test_p031_profile_invariants_log_stats_digest_and_per_sample_fixes():
    # feature_digest rejects bare str/bytes
    with pytest.raises(TypeError, match="bare string"):
        feature_digest("CD4")
    with pytest.raises(TypeError, match="bare string"):
        feature_digest(b"CD4")

    # _coerce_row_key rejects None / NaN / Inf
    for bad in (None, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(AmbientProfileError):
            _coerce_row_key(bad)

    # AmbientProfile validation, defensive copy, is_pooled, duplicate align_to_features
    arr = np.array([0.6, 0.4], dtype=np.float64)
    ap = AmbientProfile(
        feature_names=["A", "B"],
        profile=arr,
        log1p_mean=np.zeros(2),
        log1p_sd=np.ones(2),
        dsb_log_mean=np.zeros(2),
        dsb_log_sd=np.ones(2),
        n_cell_free=10,
    )
    arr[0] = 999.0  # mutating caller buffer must not mutate AmbientProfile
    assert ap.profile[0] == pytest.approx(0.6)
    with pytest.raises(FeatureMismatchError, match="duplicate"):
        ap.align_to_features(["A", "A"])

    # is_pooled checks self.index is None too
    ap_indexed = AmbientProfile(
        feature_names=["A", "B"],
        profile=np.array([0.5, 0.5]),
        log1p_mean=np.zeros(2),
        log1p_sd=np.ones(2),
        dsb_log_mean=np.zeros(2),
        dsb_log_sd=np.ones(2),
        n_cell_free=10,
        index=("s0",),
        index_key=None,
    )
    assert not ap_indexed.is_pooled

    # Invalid AmbientProfile fields fail closed
    for kw in (
        {"profile": np.empty((0, 2))},
        {"profile": np.array([np.nan, 0.5])},
        {"profile": np.array([-0.1, 1.1])},
        {"profile": np.array([0.0, 0.0])},
        {"log1p_sd": np.array([-1.0, 1.0])},
        {"dsb_log_sd": np.array([np.inf, 1.0])},
        {"droplet_counts": np.array([-1.0, 5.0])},
        {"n_cell_free": -1},
        {"n_cell_free": True},
    ):
        base_kw = {
            "feature_names": ["A", "B"],
            "profile": np.array([0.5, 0.5]),
            "log1p_mean": np.zeros(2),
            "log1p_sd": np.ones(2),
            "dsb_log_mean": np.zeros(2),
            "dsb_log_sd": np.ones(2),
            "n_cell_free": 10,
        }
        base_kw.update(kw)
        with pytest.raises(AmbientProfileError):
            AmbientProfile(**base_kw)  # type: ignore[arg-type]

    # RnaAmbientProfile: 0-row rejected, copies arrays, __eq__ handles tuple/list, gene_ids_digest detects tampering
    with pytest.raises(AmbientProfileError):
        RnaAmbientProfile(
            gene_names=["G0", "G1"],
            profile=np.empty((0, 2)),
            log_ambient_total=np.empty(0),
            empty_median=np.empty(0),
            n_empty_droplets={},
        )
    lt = np.array([2.0])
    em = np.array([5.0])
    ms = np.array([0.8])
    rp = RnaAmbientProfile(
        gene_names=["G0", "G1"],
        gene_ids=["ENSG0", "ENSG1"],
        profile=np.array([0.4, 0.6]),
        log_ambient_total=lt,
        empty_median=em,
        mass_in_genes=ms,
        n_empty_droplets={"pooled": 20},
        settings={"tuple_val": (1, 2)},
    )
    lt[0] = 999.0
    em[0] = 999.0
    ms[0] = 0.1
    assert rp.log_ambient_total[0] == pytest.approx(2.0)
    assert rp.empty_median[0] == pytest.approx(5.0)
    assert rp.mass_in_genes[0] == pytest.approx(0.8)
    d = rp.to_dict()
    assert RnaAmbientProfile.from_dict(d) == rp  # tuple vs list round-trip equality!
    d_bad = dict(d)
    d_bad["gene_ids"] = ["ENSG0", "ENSG_TAMPERED"]
    with pytest.raises(FeatureMismatchError, match="gene_ids_digest"):
        RnaAmbientProfile.from_dict(d_bad)

    # _log_stats exact sparse O(nnz) parity + exact 0.0 SD on all-zero and constant columns
    rng = np.random.default_rng(3)
    dense = rng.poisson(2.0, size=(200, 5)).astype(np.float64)
    dense[:, 0] = 0.0  # all-zero column
    dense[:, 1] = 7.0  # constant nonzero column
    for pc in (1.0, 10.0):
        m_sp, s_sp = _log_stats(sp.csr_matrix(dense), pc)
        y = np.log(dense + pc)
        np.testing.assert_allclose(m_sp, y.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_sp[2:], y[:, 2:].std(axis=0, ddof=1), rtol=1e-12, atol=1e-12)
        assert s_sp[0] == 0.0
        assert s_sp[1] == 0.0

    # compute_lane_rna_profiles rejects negative values (dense and sparse)
    ad_neg = ad.AnnData(
        X=np.array([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32),
        obs=pd.DataFrame({"lane": ["L0", "L1"]}, index=["c0", "c1"]),
        var=pd.DataFrame(index=["G0", "G1"]),
    )
    with pytest.raises(ValueError, match="non-negative"):
        compute_lane_rna_profiles(ad_neg, "lane")
    ad_neg.X = sp.csr_matrix(ad_neg.X)
    with pytest.raises(ValueError, match="non-negative"):
        compute_lane_rna_profiles(ad_neg, "lane")


def test_p031_per_sample_adt_and_rna_edge_cases():
    rng = np.random.default_rng(23)
    prots = ["A", "B", "C"]

    def _adt_lane(scale_a: float, features=prots, declared_adt=prots):
        emp = np.column_stack(
            [
                rng.poisson(scale_a, size=80),
                rng.poisson(2.0, size=80),
                rng.poisson(2.0, size=80),
            ]
        ).astype(np.float32)
        if len(features) == 4:
            emp = np.hstack([emp, rng.poisson(2.0, size=(80, 1)).astype(np.float32)])
        cell = np.full((1, len(features)), 20.0, dtype=np.float32)
        bcs = ["c0"] + [f"e{i}" for i in range(80)]
        return LaneAmbientInput(
            raw_counts=sp.csr_matrix(np.vstack([cell, emp])),
            raw_barcodes=bcs,
            cell_barcodes=["c0"],
            feature_names=features,
            adt_features=declared_adt,
        )

    # Lane mismatch in declared adt_features raises FeatureMismatchError regardless of order
    l_small = _adt_lane(5.0, features=["A", "B", "C"], declared_adt=["A", "B", "C"])
    l_big = _adt_lane(5.0, features=["A", "B", "C", "D"], declared_adt=["A", "B", "C", "D"])
    with pytest.raises(FeatureMismatchError):
        estimate_adt_ambient_per_sample({"L0": l_small, "L1": l_big}, method="umi_window", umi_bounds=(1, 1000))

    # rna_weighted fallback weights log1p_mean/dsb_log_mean toward RNA-similar lane (not unweighted pooled)
    l_low = _adt_lane(2.0)
    l_high = _adt_lane(60.0)
    rna_df = pd.DataFrame(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]],
        index=["L_low", "L_high", "L_miss"],
        columns=["G0", "G1"],
    )
    with pytest.warns(UserWarning, match="RNA-weighted"):
        p_rw = estimate_adt_ambient_per_sample(
            {"L_low": l_low, "L_high": l_high, "L_miss": None},
            adt_features=prots,
            index_key="lane",
            method="umi_window",
            umi_bounds=(1, 5000),
            missing_lane_fallback="rna_weighted",
            lane_rna_profiles=rna_df,
        )
    # L_miss matches L_high in RNA, so its log1p_mean[0] must be much closer to L_high than to unweighted mean!
    unweighted_mid = 0.5 * (p_rw.log1p_mean[0, 0] + p_rw.log1p_mean[1, 0])
    assert p_rw.log1p_mean[2, 0] > unweighted_mid + 0.5
    assert p_rw.dsb_log_mean[2, 0] > 0.5 * (p_rw.dsb_log_mean[0, 0] + p_rw.dsb_log_mean[1, 0]) + 0.2

    # estimate_rna_ambient_per_sample: AM-GM guard, uniform fallback when avail_ns.sum()==0,
    # preserves agreed gene_ids when model_genes passed without model_gene_ids, warns if later lane loses genes
    p_a = RnaAmbientProfile(
        gene_names=["G0", "G1", "G2"],
        gene_ids=["E0", "E1", "E2"],
        profile=np.array([0.5, 0.3, 0.2]),
        log_ambient_total=np.array([np.log(10.0)]),
        empty_median=np.array([10.0]),
        n_empty_droplets={"pooled": 0},
    )
    p_b = RnaAmbientProfile(
        gene_names=["G0", "G1", "G2", "G3"],
        gene_ids=["E0", "E1", "E2", "E3"],
        profile=np.array([0.4, 0.3, 0.2, 0.1]),
        log_ambient_total=np.array([np.log(1000.0)]),
        empty_median=np.array([1000.0]),
        n_empty_droplets={"pooled": 0},
    )
    # Lane 0 has fewer genes (3) than Lane 1 (4) -> must STILL warn that Lane 1 lost genes!
    with pytest.warns(UserWarning, match="Intersected 3 shared gene_ids"):
        p_multi = estimate_rna_ambient_per_sample({"L0": p_a, "L1": p_b, "L2": None}, missing_lane_fallback="pooled")
    assert np.all(np.isfinite(p_multi.profile))
    # AM-GM guard: exp(log_ambient_total) >= empty_median on the pooled fallback row!
    assert np.exp(p_multi.log_ambient_total[2]) >= p_multi.empty_median[2] - 1e-9

    # Preserves agreed gene_ids when model_genes is passed without model_gene_ids
    p_sub = estimate_rna_ambient_per_sample({"L0": p_a, "L1": p_b}, model_genes=["G0", "G2"])
    assert p_sub.gene_ids == ["E0", "E2"]

    # Dict with BOTH gene_names and adt_features still honors adt_features (and warns if absent)
    g_plus_a = ["G0", "G1", "G2", "G3", "AB0"]
    cells_ga = rng.poisson(80.0, size=(60, 5)).astype(np.float32)
    emp_ga = np.hstack([rng.poisson(4.0, size=(80, 4)), rng.poisson(200.0, size=(80, 1))]).astype(np.float32)
    bcs_ga = [f"b{i}" for i in range(140)]
    spec_dict = {
        "raw_counts": sp.csr_matrix(np.vstack([cells_ga, emp_ga])),
        "raw_barcodes": bcs_ga,
        "cell_barcodes": bcs_ga[:60],
        "gene_names": g_plus_a,
        "adt_features": ["AB0", "MISSING_ADT"],
    }
    with pytest.warns(UserWarning, match="MISSING_ADT"):
        p_excl = estimate_rna_ambient_per_sample({"L0": spec_dict}, min_empty_counts=5, min_empty_droplets=30)
    assert "AB0" not in p_excl.gene_names
    assert p_excl.gene_names == ["G0", "G1", "G2", "G3"]


# ---------------------------------------------------------------------------
# P0-32: check_ambient_isotype_calibration independent collapse, totalvi drift, subset decomp
# ---------------------------------------------------------------------------


def test_p032_ambient_collapse_independent_totalvi_drift_and_subset_decomp():
    model, adata, _ = _tiny_trained_model(seed=1, noise_model="ambient_isotype", epochs=2)
    # Align ambient profile perfectly with raw means so amb_order_rho == 1.0
    raw_means = adata.obsm["protein"].to_numpy(dtype=np.float64).mean(axis=0)
    aligned_rates = raw_means / raw_means.sum()
    with torch.no_grad():
        t = torch.tensor(aligned_rates, dtype=model.module.ambient_profile.dtype)
        model.module.ambient_profile.copy_(t.unsqueeze(0).expand_as(model.module.ambient_profile))

    decomp = model.get_protein_noise_decomposition(adata, n_draws=3, drop_isotypes=False)
    # Collapse ambient to ~0 while keeping perfect ordering (rho ~ 1.0) -> MUST flag AMBIENT_COLLAPSE!
    collapsed = {k: v.copy() for k, v in decomp.items()}
    collapsed["ambient"].iloc[:, :] = 1e-4
    collapsed["observed"] = collapsed["native"] + collapsed["ambient"] + collapsed["nonspecific"]
    cal = check_ambient_isotype_calibration(model, adata, decomp=collapsed)
    assert cal.metrics["ambient_profile_spearman"] > 0.9
    assert any(f.code == "AMBIENT_COLLAPSE" and f.severity == "FAIL" for f in cal.flags)

    # Subsetted decomp without isotypes recomputes full_decomp ONLY on the matching subset
    sub_idx = np.arange(15)
    sub_decomp = model.get_protein_noise_decomposition(adata, indices=sub_idx, n_draws=2, drop_isotypes=True)
    cal_sub = check_ambient_isotype_calibration(model, adata, decomp=sub_decomp, n_draws=2)
    assert "max_isotype_native_mean" in cal_sub.metrics
    assert np.isfinite(cal_sub.metrics["max_isotype_native_mean"])

    # totalvi mode runs AMBIENT_CALIBRATION_DRIFT when observed drifts from raw
    m_tv, ad_tv, _ = _tiny_trained_model(seed=2, noise_model="totalvi", epochs=2)
    d_tv = m_tv.get_protein_noise_decomposition(ad_tv, n_draws=2)
    d_tv_bad = {k: v.copy() for k, v in d_tv.items()}
    d_tv_bad["observed"].iloc[:, 0] = d_tv_bad["observed"].iloc[:, 0] * 10.0 + 50.0
    cal_tv = check_ambient_isotype_calibration(m_tv, ad_tv, decomp=d_tv_bad)
    assert any(f.code == "AMBIENT_CALIBRATION_DRIFT" for f in cal_tv.flags)


# ---------------------------------------------------------------------------
# P0-33: check_donor_ppc residual flags, within-protein Spearman, NaN group_key, _measured_native
# ---------------------------------------------------------------------------


def test_p033_donor_ppc_residual_flag_within_spearman_nan_group_and_measured_mask():
    model, adata, _ = _tiny_trained_model(seed=3, noise_model="ambient_isotype", epochs=3)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=3)

    # 10x perturbation on one donor-protein triggers DONOR_PPC_LARGE_RESIDUAL (FAIL)
    bad = {k: v.copy() for k, v in decomp.items()}
    d0 = adata.obs["donor"].astype(str).to_numpy() == model.sample_order[0]
    p0 = bad["observed"].columns[0]
    bad["observed"].loc[d0, p0] = bad["observed"].loc[d0, p0] * 20.0 + 500.0
    rep_bad = check_donor_ppc(model, adata, decomp=bad)
    assert "ppc_within_protein_spearman" in rep_bad.metrics
    assert any(f.code == "DONOR_PPC_LARGE_RESIDUAL" and f.severity == "FAIL" for f in rep_bad.flags)

    # NaN values in group_key drop NaN cells with warning instead of crashing (also inside run_diagnostics)
    ad_na = adata.copy()
    ct = ad_na.obs["cell_type"].astype(object)
    ct.iloc[:5] = np.nan
    ad_na.obs["ct_with_na"] = ct
    with pytest.warns(UserWarning, match="missing values"):
        rep_na = check_donor_ppc(model, ad_na, group_key="ct_with_na", decomp=decomp)
    assert len(rep_na.tables["donor_ppc"]) > 0

    # Imputed unmeasured proteins must be masked out by _measured_native in check_donor_ppc
    all_prots = list(adata.obsm["protein"].columns)
    donors = sorted(adata.obs["donor"].astype(str).unique())
    meas_map = {d: ([] if d == donors[0] else all_prots) for d in donors}
    m_part, ad_part, _ = _tiny_trained_model(seed=4, noise_model="totalvi", measured_by_sample=meas_map, epochs=1)
    dec_imp = m_part.get_protein_noise_decomposition(ad_part, n_draws=2, impute_unmeasured=True)
    rep_part = check_donor_ppc(m_part, ad_part, decomp=dec_imp)
    assert donors[0] not in set(rep_part.tables["donor_ppc"]["stratum"])


# ---------------------------------------------------------------------------
# P0-34: check_latent_disentanglement centering, excess accuracy, entropy, singleton donors, single-sample query
# ---------------------------------------------------------------------------


def test_p034_latent_disentanglement_collapse_leakage_entropy_and_single_sample(monkeypatch):
    model, adata, _ = _tiny_trained_model(seed=5, noise_model="totalvi", epochs=2)

    # 1. Constant non-zero z_base triggers BIOLOGICAL_LATENT_COLLAPSE (FAIL)
    def _fake_collapsed(*args, **kwargs):
        n = adata.n_obs
        u = np.random.default_rng(0).normal(size=(n, 4))
        z_base = np.full((n, 6), 5.0)  # non-zero mean, ZERO variance!
        eps = np.random.default_rng(1).normal(0.0, 0.5, size=(n, 6))
        return u, z_base, eps, z_base + eps

    monkeypatch.setattr("hdprovi.diagnostics._latent._collect_latent_components", _fake_collapsed)
    rep_col = check_latent_disentanglement(model, adata)
    assert rep_col.metrics["z_base_var"] < 1e-12
    assert any(f.code == "BIOLOGICAL_LATENT_COLLAPSE" and f.severity == "FAIL" for f in rep_col.flags)
    assert rep_col.model_status == "FAIL"

    # 2. Chance-normalized excess accuracy catches K=20 donor leakage at acc_u=0.45 + LOW_SAMPLE_MIXING_IN_U
    # Direct unit test on _cv_balanced_accuracy with singleton donor (warns & keeps remaining donors)
    rng = np.random.default_rng(42)
    centers = np.eye(20, dtype=np.float64) * 5.0
    feats = np.vstack([rng.normal(loc=centers[k], scale=0.2, size=(10, 20)) for k in range(20)])
    labels = np.repeat(np.arange(20), 10)
    # Add 1 singleton donor -> warns instead of returning NaN!
    feats_sing = np.vstack([feats, np.zeros((1, 20))])
    labels_sing = np.append(labels, 99)
    with pytest.warns(UserWarning, match="fewer than 2 cells"):
        acc_sing = _cv_balanced_accuracy(feats_sing, labels_sing)
    assert np.isfinite(acc_sing) and acc_sing > 0.9

    # _knn_label_entropy normalizes by min(log(k), log(n_classes)) when n_classes > k
    # Build 200 cells across 40 classes, perfectly interleaved along 1D so every 5-NN window has 5 distinct classes
    x_1d = np.arange(200, dtype=np.float64)[:, None]
    y_40 = np.arange(200) % 40
    ent = _knn_label_entropy(x_1d, y_40, k=5)
    assert ent == pytest.approx(1.0, abs=1e-6)

    # Mock K=20 donor leakage with acc_u=0.45 (excess=0.421) and low knn entropy -> both flags fire
    monkeypatch.undo()
    monkeypatch.setattr(
        "hdprovi.diagnostics._latent._cv_balanced_accuracy", lambda f, lbl: 0.45 if f.shape[1] == 4 else 0.80
    )
    monkeypatch.setattr("hdprovi.diagnostics._latent._knn_label_entropy", lambda f, lbl: 0.10)
    rep_leak = check_latent_disentanglement(model, adata)
    codes = {f.code for f in rep_leak.flags}
    assert "DONOR_LEAKAGE_IN_U" in codes
    assert "LOW_SAMPLE_MIXING_IN_U" in codes

    # 3. Single-sample subset of a multi-sample model must NOT false-fire RESIDUAL_COLLAPSE
    monkeypatch.undo()
    one_donor = model.sample_order[0]
    sub_one = adata[adata.obs["donor"].astype(str) == one_donor].copy()
    rep_one = check_latent_disentanglement(model, sub_one)
    assert "RESIDUAL_COLLAPSE" not in {f.code for f in rep_one.flags}


# ---------------------------------------------------------------------------
# P0-35 & Diagnostics / Report / Plots / Mixin P1s
# ---------------------------------------------------------------------------


def test_p035_nonfinite_constant_collapse_concordance_and_seed_stability():
    model, adata, _ = _tiny_trained_model(seed=6, noise_model="ambient_isotype", with_unstained=True, epochs=2)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=2)
    p0 = decomp["native"].columns[0]

    # 1. Unexpected NaN/Inf on measured stained cell triggers NUMERICAL_NONFINITE (FAIL)
    stained_pos = int(np.flatnonzero(~adata.obs["is_unstained"].to_numpy())[0])
    nan_dec = {k: v.copy() for k, v in decomp.items()}
    nan_dec["observed"].iloc[stained_pos, 0] = np.nan
    rep_nf = check_protein_collapse(model, adata, decomp=nan_dec)
    assert any(f.code == "NUMERICAL_NONFINITE" and f.severity == "FAIL" and f.target == p0 for f in rep_nf.flags)
    assert rep_nf.model_status == "FAIL"

    # 2. Single-cell artifact does NOT qualify for rare_marker exemption
    art_dec = {k: v.copy() for k, v in decomp.items()}
    art_dec["native"][p0] = 0.0
    art_dec["native_posterior"][p0] = 0.0
    art_dec["ambient"][p0] = 50.0
    art_dec["observed"][p0] = 50.0
    art_dec["foreground_probability"][p0] = 0.01
    art_dec["positive_probability"][p0] = 0.01
    # Only 1 stained cell positive -> must NOT be exempted!
    art_dec["positive_probability"].iloc[stained_pos, 0] = 0.99
    art_dec["native_posterior"].iloc[stained_pos, 0] = 20.0
    rep_art = check_protein_collapse(model, adata, decomp=art_dec)
    assert p0 in rep_art.switched_off_proteins

    # 3. check_protein_collapse aligns stained mask on subsetted decomp
    sub_idx = np.arange(10, 40)  # spans unstained (10..24) and stained (25..39)
    sub_dec = {k: v.iloc[sub_idx].copy() for k, v in decomp.items()}
    rep_sub = check_protein_collapse(model, adata, decomp=sub_dec)
    assert int(rep_sub.tables["protein_collapse"].loc[p0, "n_measured_cells"]) == 15

    # 4. check_rna_protein_concordance flags collapsed constant native & does NOT fire when rho_native >= rho_raw
    g0 = str(adata.var_names[0])
    # Plant strong RNA-protein correlation on raw counts so rho_raw >> 0.15
    ad_corr = adata.copy()
    x_dense = ad_corr.X.toarray() if sp.issparse(ad_corr.X) else np.asarray(ad_corr.X).copy()
    raw_p0 = ad_corr.obsm["protein"][p0].to_numpy(dtype=np.float64)
    x_dense[:, 0] = raw_p0
    ad_corr.X = x_dense
    const_dec = {k: v.copy() for k, v in decomp.items()}
    const_dec["native"][p0] = 5.0  # constant -> rho_native is NaN while rho_raw ~ 1.0
    rep_const = check_rna_protein_concordance(model, ad_corr, marker_pairs={p0: g0}, decomp=const_dec)
    assert any(f.code == "MARKER_CONCORDANCE_DROP" and f.target == f"{p0}:{g0}" for f in rep_const.flags)

    # Improved weak marker (rho_raw ~ 0.0, rho_native ~ 0.10 < 0.15) must NOT fire MARKER_CONCORDANCE_DROP
    ad_weak = adata.copy()
    rng = np.random.default_rng(7)
    order_vec = np.arange(ad_weak.n_obs, dtype=np.float32) % 20
    x_w = ad_weak.X.toarray() if sp.issparse(ad_weak.X) else np.asarray(ad_weak.X).copy()
    x_w[:, 0] = order_vec
    ad_weak.X = x_w
    prot_w = ad_weak.obsm["protein"].copy()
    prot_w[p0] = rng.permutation(order_vec)  # rho_raw ~ 0
    ad_weak.obsm["protein"] = prot_w
    imp_dec = {k: v.copy() for k, v in decomp.items()}
    imp_dec["native"][p0] = np.clip(0.15 * order_vec + rng.normal(0.0, 4.0, size=ad_weak.n_obs), 0.0, None)
    rep_imp = check_rna_protein_concordance(model, ad_weak, marker_pairs={p0: g0}, decomp=imp_dec)
    row_w = rep_imp.tables["rna_protein_concordance"].loc[p0]
    assert row_w["rho_native"] >= row_w["rho_raw"]
    assert not any(f.code == "MARKER_CONCORDANCE_DROP" for f in rep_imp.flags)

    # 5. check_seed_stability fixes
    idx = [f"c{i}" for i in range(60)]
    sig = rng.uniform(1.0, 50.0, size=60)
    # 5a) 1 of 3 seeds collapses to constant -> must flag SEED_INSTABILITY
    s_const = {
        0: pd.DataFrame({"P0": sig}, index=idx),
        1: pd.DataFrame({"P0": sig + 0.01}, index=idx),
        2: pd.DataFrame({"P0": np.zeros(60)}, index=idx),
    }
    rep_sc = check_seed_stability(s_const)
    assert any(f.code == "SEED_INSTABILITY" and f.target == "P0" for f in rep_sc.flags)

    # 5b) 1 of 5 seeds diverges (median stays > 0.9, min drops < 0.3) -> must flag SEED_INSTABILITY
    s_div = {
        k: pd.DataFrame({"P0": sig + rng.normal(0, 0.05, 60) if k < 4 else rng.uniform(0, 50, 60)}, index=idx)
        for k in range(5)
    }
    rep_sd = check_seed_stability(s_div)
    assert rep_sd.tables["seed_protein_stability"].loc["P0", "median_spearman"] > 0.9
    assert rep_sd.tables["seed_protein_stability"].loc["P0", "min_spearman"] < 0.5
    assert any(f.code == "SEED_INSTABILITY" and f.target == "P0" for f in rep_sd.flags)

    # 5c) 1 of 4 latent seeds diverges -> knn_overlap_min catches it even if mean > 0.5
    z_base = rng.normal(size=(80, 6))
    z_seeds = {k: z_base + rng.normal(0, 0.01, size=(80, 6)) if k < 3 else rng.normal(size=(80, 6)) for k in range(4)}
    rep_z = check_seed_stability(z_seeds)
    assert "seed_knn_overlap_min" in rep_z.metrics
    assert any(f.code == "SEED_LATENT_INSTABILITY" for f in rep_z.flags)

    # 5d) xr.Dataset latent alignment by cell coordinate
    perm = rng.permutation(60)
    ds0 = xr.Dataset(
        {"latent": (("cell", "dim"), z_base[:60]), "native": (("cell", "protein"), sig[:, None])},
        coords={"cell": idx, "protein": ["P0"]},
    )
    ds1 = xr.Dataset(
        {"latent": (("cell", "dim"), z_base[:60][perm]), "native": (("cell", "protein"), sig[perm, None])},
        coords={"cell": [idx[i] for i in perm], "protein": ["P0"]},
    )
    rep_xr = check_seed_stability({0: ds0, 1: ds1})
    assert rep_xr.metrics["seed_knn_overlap_mean"] == pytest.approx(1.0, abs=1e-6)

    # 5e) Dict with BOTH latent and native processes both independently
    rep_both = check_seed_stability(
        {
            0: {"latent": z_base[:60], "native": pd.DataFrame({"P0": sig}, index=idx)},
            1: {"latent": z_base[:60], "native": pd.DataFrame({"P0": sig}, index=idx)},
        }
    )
    assert "seed_latent_stability" in rep_both.tables and "seed_protein_stability" in rep_both.tables

    # 5f) Missing explicitly requested component raises KeyError
    with pytest.raises(KeyError, match="missing_comp"):
        check_seed_stability({0: ds0, 1: ds1}, component="missing_comp")
    with pytest.raises(KeyError, match="missing_comp"):
        check_seed_stability(
            {0: {"native": pd.DataFrame({"P0": sig}, index=idx)}, 1: {"native": pd.DataFrame({"P0": sig}, index=idx)}},
            component="missing_comp",
        )


def test_p035_report_thresholds_diffs_mixin_and_plots(tmp_path):
    # 1. DiagnosticThresholds validation
    with pytest.raises(ValueError):
        DiagnosticThresholds(switched_off_fg_p95=float("nan"))
    with pytest.raises(ValueError):
        DiagnosticThresholds(switched_off_native_fraction=0.3, low_signal_native_fraction=0.1)
    with pytest.raises(ValueError):
        DiagnosticThresholds(ppc_max_abs_log2_residual_warn=4.0, ppc_max_abs_log2_residual_fail=2.0)
    with pytest.raises(ValueError):
        DiagnosticThresholds(ppc_min_cells_per_stratum=True)  # type: ignore[arg-type]

    # 2. DiagnosticFlag / DiagnosticReport sanitization, isotype exclusion, duplicate index, markdown escaping
    f_nan = DiagnosticFlag(
        code="ISOTYPE_CALIBRATION_DRIFT",
        severity="WARN",
        scope="protein",
        target="IgG1",
        value=float("nan"),
        threshold=2.0,
        message="line1\nline2 | pipe",
    )
    assert f_nan.to_dict()["value"] is None
    dup_df = pd.DataFrame({"a": [1.0, float("inf")]}, index=["x", "x"])
    rep = DiagnosticReport(
        flags=[f_nan],
        tables={"dup": dup_df},
        metrics={"na_val": pd.NA, "np_val": np.float64(3.5)},
    )
    assert "IgG1" not in rep.flagged_proteins
    d_rep = rep.to_dict()
    json.dumps(d_rep, allow_nan=False)
    assert d_rep["metrics"]["na_val"] is None
    assert isinstance(d_rep["tables"]["dup"], list)
    md = rep.to_markdown()
    assert "\\|" in md and "line1 line2" in md

    # 3. Mixin fixes: random_state, size_factor with >50% RNA-only & estimand attr, gate_proteins NaN safety,
    #    _protein_available missing panel code, OOD threshold==0 consistency, RNA dispersion guards,
    #    run_diagnostics sample count & zero measured proteins WARN
    model, adata, _ = _tiny_trained_model(seed=7, noise_model="ambient_isotype", with_unstained=True, epochs=2)

    # random_state reproducibility for quantiles=None without disturbing global RNG
    torch.manual_seed(999)
    before = float(torch.rand(1).item())
    torch.manual_seed(999)
    d_a = model.get_protein_noise_decomposition(adata, n_draws=3, random_state=12)
    after = float(torch.rand(1).item())
    d_b = model.get_protein_noise_decomposition(adata, n_draws=3, random_state=12)
    assert before == pytest.approx(after)
    pd.testing.assert_frame_equal(d_a["native"], d_b["native"])

    # size_factor="total_adt" updates estimand attr to "normalized_count" and works with >50% RNA-only cells
    all_prots = list(adata.obsm["protein"].columns)
    donors = sorted(adata.obs["donor"].astype(str).unique())
    # 3 of 4 donors (75%!) are RNA-only
    meas_mostly_rna = {d: (all_prots if d == donors[0] else []) for d in donors}
    m_rna, ad_rna, _ = _tiny_trained_model(
        seed=8, noise_model="ambient_isotype", measured_by_sample=meas_mostly_rna, epochs=1
    )
    cite_idx = np.flatnonzero(ad_rna.obs["donor"].astype(str).to_numpy() == donors[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        d_sf = m_rna.get_protein_noise_decomposition(
            ad_rna,
            indices=cite_idx,
            n_draws=5,
            size_factor="total_adt",
            quantiles=(0.1, 0.9),
            random_state=0,
        )
    assert d_sf["native_count_q0.1"].attrs["estimand"] == "normalized_count"

    # run_diagnostics on RNA-only subset reports actual sample count and emits NO_MEASURED_PROTEINS WARN
    rna_sub = ad_rna[ad_rna.obs["donor"].astype(str) == donors[1]].copy()
    rep_rna_only = run_diagnostics(m_rna, rna_sub, n_draws=2, include_ppc=False)
    assert rep_rna_only.metrics["n_samples"] == 1
    assert rep_rna_only.metrics["n_registered_samples"] == len(donors)
    assert any(f.code == "NO_MEASURED_PROTEINS" and f.severity == "WARN" for f in rep_rna_only.flags)

    # _protein_available defaults missing panel code to True
    model.module.protein_batch_mask = {"999": np.zeros(model.module.n_input_proteins, dtype=bool)}
    avail_def = model._protein_available(adata, np.arange(5))
    assert avail_def is not None and avail_def.all()
    model.module.protein_batch_mask = None

    # get_query_ood_diagnostics consistency when ref_threshold == 0.0
    orig_ref_u = model._ref_u_posterior_loc
    model._ref_u_posterior_loc = np.zeros((20, 4), dtype=np.float32)
    try:
        ood = model.get_query_ood_diagnostics(adata, k=5)
        assert np.array_equal(ood["is_ood"].to_numpy(), (ood["support_tier"] != "in_support").to_numpy())
    finally:
        model._ref_u_posterior_loc = orig_ref_u

    # get_rna_dispersion_diagnostics: pure Poisson floor (no 100% flag), backed sparse CSR, non-tensor px_r guard
    with torch.no_grad():
        model.module.px_r.fill_(np.log(1000.0))  # pure Poisson (overdispersion = 0.001 < 0.1)
    disp = model.get_rna_dispersion_diagnostics(adata)
    assert not disp["high_heterogeneity_flag"].any()

    # Backed sparse AnnData works cleanly
    ad_sp = adata.copy()
    ad_sp.X = sp.csr_matrix(ad_sp.X)
    h5_path = tmp_path / "backed_disp.h5ad"
    ad_sp.write_h5ad(h5_path)
    backed = ad.read_h5ad(h5_path, backed="r")
    disp_backed = model.get_rna_dispersion_diagnostics(backed)
    np.testing.assert_allclose(disp_backed["mean_count"].to_numpy(), disp["mean_count"].to_numpy(), rtol=1e-5)

    # Non-tensor px_r raises ValueError
    orig_px_r = model.module.px_r
    model.module.px_r = None
    try:
        with pytest.raises(ValueError, match="module.px_r"):
            model.get_rna_dispersion_diagnostics(adata)
    finally:
        model.module.px_r = orig_px_r

    # protein_cell_diff & protein_feature_diff: NaN on nonzero/0, raw_min_count validation
    with pytest.raises(ValueError, match="raw_min_count"):
        protein_cell_diff(model, adata, decomp=d_a, raw_min_count=-1.0)
    with pytest.raises(ValueError, match="raw_min_count"):
        protein_feature_diff(model, adata, decomp=d_a, raw_min_count=True)  # type: ignore[arg-type]
    ad_zero_raw = adata.copy()
    ad_zero_raw.obsm["protein"] = ad_zero_raw.obsm["protein"] * 0.0
    d_pos_nat = {k: v.copy() for k, v in d_a.items()}
    d_pos_nat["native"].iloc[:, :] = 5.0
    cd_z = protein_cell_diff(model, ad_zero_raw, decomp=d_pos_nat)
    assert cd_z["pct_adt_removed"].isna().all()
    fd_z = protein_feature_diff(model, ad_zero_raw, decomp=d_pos_nat)
    assert fd_z["pct_diff"].isna().all()

    # get_protein_background_mean rejects untrained model and empty indices
    m_untrained, ad_ut, _ = _tiny_trained_model(seed=9, noise_model="totalvi", epochs=0)
    m_untrained.is_trained_ = False
    with pytest.raises(RuntimeError):
        m_untrained.get_protein_background_mean(ad_ut)
    with pytest.warns(UserWarning):
        m_untrained.get_protein_foreground_probability(ad_ut, n_samples=1)
    with pytest.raises(ValueError, match="indices selects no cells"):
        model.get_protein_background_mean(adata, indices=[])

    # 4. Plots fixes: histogram uses axvline(0), Inf/NaN filtered before num_features, height capped, symlog PPC
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    feat_df = pd.DataFrame(
        {
            "raw_sum": [100.0, 200.0, np.inf, 50.0],
            "native_sum": [50.0, 150.0, 10.0, 40.0],
            "pct_diff": [50.0, np.nan, 90.0, 20.0],
        },
        index=["P0", "P1", "P_inf", "P2"],
    )
    cell_df = pd.DataFrame({"pct_adt_removed": [10.0, 25.0, 40.0, np.nan]}, index=["c0", "c1", "c2", "c3"])
    fig_hist = plot_decontamination_diff(feat_df, cell_df, num_features=5, label=True)
    # Only 2 finite pct_diff features (P0, P2) should be labeled (not P1 with NaN or P_inf with Inf!)
    assert len(fig_hist.axes[0].texts) == 2
    # Panel B histogram must have a vertical line at x=0 (axvline), NOT a horizontal line at y=0
    vert_lines = [ln for ln in fig_hist.axes[1].lines if np.allclose(ln.get_xdata(), [0.0, 0.0])]
    assert len(vert_lines) == 1
    plt.close(fig_hist)

    # plot_diagnostic_report height cap on 500 proteins + symlog scale on Panel B PPC
    big_collapse = pd.DataFrame(
        {"native_fraction": np.linspace(0.0, 1.0, 500), "status": "OK"},
        index=[f"P_{i}" for i in range(500)],
    )
    ppc_df = pd.DataFrame({"observed_mean": [0.0, 5.0, 5000.0], "predicted_mean": [0.1, 4.8, 4800.0]})
    fig_rep = plot_diagnostic_report(DiagnosticReport(tables={"protein_collapse": big_collapse, "donor_ppc": ppc_df}))
    assert fig_rep.get_size_inches()[1] <= 40.0
    assert fig_rep.axes[1].get_xscale() == "symlog"
    assert fig_rep.axes[1].get_yscale() == "symlog"
    plt.close(fig_rep)
