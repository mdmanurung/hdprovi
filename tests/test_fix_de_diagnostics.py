"""Regression tests for the 2026-12-15 review fixes in DE, counterfactual decoding and diagnostics."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from hdprovi import (
    HDProVI,
    combine_hdprovi_seed_results,
    estimate_adt_ambient_per_sample,
    summarize_protein_seed_stability,
)
from hdprovi.diagnostics import (
    DiagnosticFlag,
    DiagnosticReport,
    check_protein_collapse,
    check_rna_protein_concordance,
    check_seed_stability,
    latent_stability,
)
from tests.conftest import _build_multidonor_citeseq

PARTIAL_SAMPLE = "S_1"
UNMEASURED = "P_9"


@pytest.fixture(scope="module")
def fit():
    """ambient_isotype, centered_v2 model on the 8-donor cohort; S_1 did not measure P_9."""
    import scvi

    scvi.settings.seed = 0
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    adata.obs["age_months"] = adata.obs["age"] * 12.0
    lanes = fx["lanes"]
    ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in sorted(lanes)},
        adt_features=fx["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    measured = {sid: list(fx["adt_features"]) for sid in sorted(lanes)}
    measured[PARTIAL_SAMPLE] = [p for p in fx["adt_features"] if p != UNMEASURED]
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=fx["isotype_names"],
        hierarchy_mode="centered_v2",
        u_encoder_mode="sample_blind",
        measured_proteins_by_sample=measured,
        n_latent=4,
        n_latent_u=4,
        n_latent_sample=2,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=128)
    return {"model": model, "adata": adata, "isotypes": fx["isotype_names"]}


def _de(model, adata, **kwargs):
    base = {
        "group1": "treated",
        "group2": "control",
        "group_key": "condition",
        "n_bootstrap": 50,
        "exclude_switched_off": False,
    }
    return model.differential_expression(adata, **{**base, **kwargs})


# public_data #1, #13 -------------------------------------------------------------------------


def _v2_like(library_size):
    data = np.random.default_rng(0).normal(size=(3, 2))
    return xr.Dataset(
        {"rna_rate": (("draw", "cell_name"), data)},
        coords={"draw": np.arange(3), "cell_name": ["a", "b"]},
        attrs={"protein_noise_model": "totalvi", "library_size": library_size, "transform_batch": 0},
    )


def test_seed_combiner_refuses_results_drawn_with_other_library_size():
    with pytest.raises(ValueError, match="library_size"):
        combine_hdprovi_seed_results({0: _v2_like(1e4), 1: _v2_like(1e2)})


def test_sample_counterfactual_expression_records_random_state(fit):
    out = fit["model"].sample_counterfactual_expression(
        fit["adata"], indices=np.arange(5), target_samples=["S_0"], n_draws=2, random_state=7
    )
    assert out.attrs["random_state"] == 7


# public_data #2, S6, S10 ---------------------------------------------------------------------


def _decomposition(model, adata, native, fg):
    """A noise decomposition with given native and foreground frames and no ambient."""
    zeros = native * 0.0
    return {
        "native": native,
        "ambient": zeros,
        "nonspecific": zeros,
        "observed": native.copy(),
        "foreground_probability": fg,
        "positive_probability": fg,
    }


def test_collapse_flag_reports_the_p95_rule_when_only_it_fired(fit):
    model, adata = fit["model"], fit["adata"]
    raw = adata.obsm["protein"][["P_0"]].astype(float)
    # Rare-population marker (2% of cells at fg=0.99, p995=0.99 >= 0.50) is NOT false-flagged as collapsed.
    fg_rare = pd.DataFrame({"P_0": np.where(np.arange(adata.n_obs) % 50 == 0, 0.99, 0.01)}, index=adata.obs_names)
    rep_rare = check_protein_collapse(model, adata, decomp=_decomposition(model, adata, raw, fg_rare))
    assert "P_0" not in rep_rare.switched_off_proteins
    assert rep_rare.tables["protein_collapse"].loc["P_0", "p995_pos_prob"] >= 0.50

    # Truly weak/collapsed marker (every cell <= 0.08, p995 < 0.50): the p95 rule fires.
    fg_flat = pd.DataFrame({"P_0": np.full(adata.n_obs, 0.05)}, index=adata.obs_names)
    rep = check_protein_collapse(model, adata, decomp=_decomposition(model, adata, raw, fg_flat))
    flag = next(f for f in rep.flags if f.target == "P_0")
    assert flag.code == "PROTEIN_SWITCHED_OFF"
    assert flag.threshold == rep.thresholds.switched_off_fg_p95
    assert flag.value == pytest.approx(rep.tables["protein_collapse"].loc["P_0", "p95_fg_prob"])
    assert "5%" in flag.message


def test_de_min_group_mean_filters_sparse_genes(fit):
    model, adata = fit["model"], fit["adata"]
    with pytest.raises(ValueError, match="min_group_mean"):
        model.differential_expression(
            adata, group1="treated", group2="control", group_key="condition", n_bootstrap=20, min_group_mean=-1.0
        )
    res_high = model.differential_expression(
        adata,
        group1="treated",
        group2="control",
        group_key="condition",
        n_bootstrap=20,
        min_group_mean=1e6,
        exclude_switched_off=False,
    )
    assert res_high["rna"]["is_de_fdr"].sum() == 0
    assert res_high["rna"]["lfc_mean"].isna().all()


def test_concordance_flag_reports_the_drop_threshold(fit):
    model, adata = fit["model"], fit["adata"]
    raw = adata.obsm["protein"][["P_4"]].astype(float)
    native = raw.copy()
    # Shuffle a third of the cells: concordance drops by more than 0.15 but stays above 0.15.
    rng = np.random.default_rng(0)
    pick = rng.choice(adata.n_obs, size=adata.n_obs // 3, replace=False)
    native.iloc[pick, 0] = rng.permutation(native.iloc[pick, 0].to_numpy())
    rep = check_rna_protein_concordance(
        model, adata, marker_pairs={"P_4": "G_10"}, decomp=_decomposition(model, adata, native, native * 0 + 0.5)
    )
    row = rep.tables["rna_protein_concordance"].loc["P_4"]
    thr = rep.thresholds
    assert row["rho_native"] > thr.min_concordance_rho
    assert row["rho_native"] < row["rho_raw"] - thr.concordance_drop_tol
    flag = next(f for f in rep.flags if f.code == "MARKER_CONCORDANCE_DROP")
    assert flag.threshold == pytest.approx(row["rho_raw"] - thr.concordance_drop_tol)
    assert flag.value < flag.threshold


def test_default_de_warns_with_the_proteins_it_excludes(fit, monkeypatch):
    import hdprovi.diagnostics

    flagged = DiagnosticReport(
        flags=[DiagnosticFlag(code="PROTEIN_SWITCHED_OFF", severity="FAIL", scope="protein", target="P_3", message="")]
    )
    monkeypatch.setattr(hdprovi.diagnostics, "check_protein_collapse", lambda *a, **k: flagged)
    with pytest.warns(UserWarning, match=r"excludes \['P_3'\]"):
        de = _de(fit["model"], fit["adata"], exclude_switched_off=True)
    assert bool(de["protein"].loc["P_3", "excluded_switched_off"])


# public_data #3 ------------------------------------------------------------------------------


def test_permutation_calibration_is_opt_in_and_leaves_default_columns_unchanged(fit):
    model, adata = fit["model"], fit["adata"]
    plain = _de(model, adata)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        calibrated = _de(model, adata, n_permutations=100)
    for modality in ("rna", "protein"):
        pd.testing.assert_frame_equal(calibrated[modality][plain[modality].columns], plain[modality])
        frame = calibrated[modality]
        p = frame["permutation_pvalue"].dropna()
        assert ((p > 0) & (p <= 1)).all()
        # 4 vs 4 donors: C(8, 4) = 70 splits, 35 after dropping mirror images, fit in 100 permutations.
        assert frame.attrs["n_permutations"] == 35
        assert frame.attrs["permutation_scheme"] == "every distinct donor split"
        assert "not error control" in frame.attrs["expected_fdr_meaning"]
    assert "permutation_pvalue" not in plain["rna"].columns


def test_permutation_pvalues_separate_a_planted_feature_from_exchangeable_donors():
    from hdprovi.model._v2_counterfactual import _dirichlet_bootstrap_de_table, _permutation_calibration

    rng = np.random.default_rng(0)
    n_donors, n_null = 10, 60
    mat = rng.gamma(shape=4.0, scale=1.0, size=(n_donors, n_null + 2))
    mat[:5, n_null] *= 8.0  # planted: group 1 is 8x higher
    # Measured in 2 donors per group only: most relabellings leave a group with < 2 donors.
    mat[[2, 3, 4, 7, 8, 9], n_null + 1] = np.nan
    names = ["dup"] * n_null + ["planted", "sparse"]  # repeated names must not break alignment

    kw = {"n_bootstrap": 100, "delta": 0.5, "fdr_target": 0.05, "pseudocount": 1e-2}
    observed = _dirichlet_bootstrap_de_table(mat[:5], mat[5:], names, rng=np.random.default_rng(1), sort=False, **kw)
    calib, n_done, exact = _permutation_calibration(
        mat, 5, observed, n_permutations=300, rng=np.random.default_rng(2), excluded_mask=None, **kw
    )
    p = calib["permutation_pvalue"].to_numpy()
    assert exact and n_done == 252
    # The planted feature reaches the smallest p-value two splits allow (itself and its mirror).
    assert p[n_null] <= 2 / 252
    assert int(calib["is_de_permutation"].to_numpy()[:n_null].sum()) <= 3
    # 4 measured donors allow C(4, 2) = 6 informative splits, so p cannot fall below 1/6.
    assert p[n_null + 1] >= 1 / 6 - 1e-12


# public_data #14 -----------------------------------------------------------------------------


def test_diagnostic_plot_height_grows_with_protein_count():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    from hdprovi.diagnostics import plot_diagnostic_report

    names = [f"P_{i}" for i in range(83)]
    table = pd.DataFrame({"native_fraction": np.linspace(0, 1, 83), "status": "OK"}, index=names)
    fig = plot_diagnostic_report(DiagnosticReport(tables={"protein_collapse": table}))
    assert fig.get_size_inches()[1] >= 0.2 * 83
    plt.close(fig)


# public_data S1, S3, S4 ----------------------------------------------------------------------


def test_counterfactual_marks_proteins_a_target_did_not_measure(fit):
    out = fit["model"].get_counterfactual_expression(
        fit["adata"], indices=np.arange(6), target_samples=["S_0", PARTIAL_SAMPLE]
    )
    avail = out["protein_available"].sel(protein=UNMEASURED)
    assert bool(avail.sel(target_sample="S_0").all())
    assert not bool(avail.sel(target_sample=PARTIAL_SAMPLE).any())
    native = out["protein_foreground_contribution"].sel(protein=UNMEASURED, target_sample=PARTIAL_SAMPLE)
    assert bool(native.isnull().all())


def test_counterfactual_isotype_gate_and_formula_follow_ambient_isotype(fit):
    out = fit["model"].get_counterfactual_expression(fit["adata"], indices=np.arange(6), target_samples=["S_0"])
    fg = out["protein_foreground_probability"]
    assert bool(fg.sel(protein=fit["isotypes"]).isnull().all())
    assert bool(fg.sel(protein="P_0").notnull().all())
    assert "ambient A and nonspecific N excluded" in out.attrs["protein_mean_formula"]


# public_data S2: backed AnnData with unsorted and repeated indices ---------------------------


def test_backed_requests_come_back_in_request_order(fit, tmp_path):
    model, adata = fit["model"], fit["adata"]
    path = tmp_path / "cohort.h5ad"
    adata.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    request = np.array([400, 3, 250, 3, 77, 401, 120, 9])

    kw = {"target_samples": ["S_0", "S_5"], "n_draws": 2, "batch_size": 512, "random_state": 3}
    got = model.sample_counterfactual_expression(backed, indices=request, **kw)
    # Backed rows load once, ascending, so the noise follows the sorted unique request.
    ref = model.sample_counterfactual_expression(adata, indices=np.unique(request), **kw)
    assert list(got.cell_name.values) == list(adata.obs_names[request])
    np.testing.assert_allclose(
        got["protein_native"].values, ref["protein_native"].sel(cell_name=got.cell_name.values).values, rtol=1e-5
    )

    dist_kw = {"cell_type_key": "cell_type", "batch_size": 3}
    d_backed = model.get_local_sample_distances(backed, indices=request, space="protein_native", **dist_kw)
    d_memory = model.get_local_sample_distances(adata, indices=request, space="protein_native", **dist_kw)
    for name in d_memory.data_vars:
        np.testing.assert_allclose(d_backed[name].values, d_memory[name].values, rtol=1e-4, atol=1e-5)

    eff_kw = {"sample_cov_keys": ["age"], "include_features": True, "cell_type_key": "cell_type"}
    e_backed = model.get_sample_covariate_effects(backed, indices=request, **eff_kw)
    e_memory = model.get_sample_covariate_effects(adata, indices=request, **eff_kw)
    for name in ("beta", "rna_log2_beta"):
        np.testing.assert_allclose(e_backed[name].values, e_memory[name].values, rtol=1e-4, atol=1e-6)

    import torch

    torch.manual_seed(0)
    bg_backed = model.get_protein_background_mean(backed, indices=request, n_draws=2)
    torch.manual_seed(0)
    bg_memory = model.get_protein_background_mean(adata, indices=np.unique(request), n_draws=2)
    np.testing.assert_allclose(bg_backed, bg_memory[np.searchsorted(np.unique(request), request)], rtol=1e-5)


# Argument validation: public_data S8, S9; stress Part 1 #18-#21 ------------------------------


def test_getters_name_bad_arguments(fit):
    model, adata = fit["model"], fit["adata"]
    with pytest.raises(ValueError, match="n_draws"):
        model.get_protein_background_mean(adata, indices=np.arange(3), n_draws=0)
    with pytest.raises(ValueError, match="correlation_type"):
        model.get_feature_correlation_matrix(adata, indices=np.arange(3), correlation_type="Pearson")


@pytest.mark.parametrize("library_size", [float("nan"), -1.0, 0.0, float("inf")])
def test_library_size_must_be_finite_and_positive(fit, library_size):
    model, adata = fit["model"], fit["adata"]
    with pytest.raises(ValueError, match="library_size"):
        model.sample_counterfactual_expression(adata, indices=np.arange(3), library_size=library_size)
    with pytest.raises(ValueError, match="library_size"):
        _de(model, adata, library_size=library_size)


def test_de_refuses_ignored_or_misspelled_selections(fit):
    model, adata = fit["model"], fit["adata"]
    with pytest.raises(ValueError, match="cell_type_key"):
        _de(model, adata, cell_type="T_cell")
    with pytest.raises(TypeError, match="bare string"):
        _de(model, adata, exclude_switched_off=True, switched_off_proteins="P_8")
    with pytest.raises(ValueError, match="NOPE"):
        _de(model, adata, exclude_switched_off=True, switched_off_proteins=["NOPE"])


def test_covariate_effects_refuse_unidentified_terms(fit):
    model, adata = fit["model"], fit["adata"]
    with pytest.warns(UserWarning, match="age_months"):
        eff = model.get_sample_covariate_effects(
            adata, sample_cov_keys=["age", "age_months"], indices=np.arange(20), include_features=True
        )
    assert bool(eff["beta"].isnull().all())
    assert bool(eff["rna_log2_beta"].isnull().all())

    bad = adata.copy()
    bad.obs["age"] = bad.obs["age"].where(bad.obs["sample"] != "S_2", np.inf)
    with pytest.raises(ValueError, match="not finite"):
        model.get_sample_covariate_effects(bad, sample_cov_keys=["age"], indices=np.arange(20))


# Stress Part 1 #11, #12 ----------------------------------------------------------------------


def test_latent_stability_does_not_score_saturated_or_constant_embeddings():
    rng = np.random.default_rng(0)
    with pytest.warns(UserWarning, match="n_cells - 1"):
        res = latent_stability({0: rng.normal(size=(10, 3)), 1: rng.normal(size=(10, 3))}, k=15)
    assert np.isnan(res["knn_overlap_mean"])
    with pytest.warns(UserWarning, match="constant"):
        res = latent_stability({0: np.zeros((60, 3)), 1: np.zeros((60, 3))}, k=5)
    assert np.isnan(res["knn_overlap_mean"]) and np.isnan(res["distance_spearman_mean"])


def test_seed_stability_refuses_seeds_on_other_cells():
    rng = np.random.default_rng(0)
    cells = [f"c{i}" for i in range(40)]

    def decomposition(index):
        frame = pd.DataFrame({"P_0": rng.uniform(size=len(index))}, index=index)
        return {"native": frame, "foreground_probability": frame}

    shifted = {0: decomposition(cells[:30]), 1: decomposition(cells[10:])}
    with pytest.raises(ValueError, match="other cells"):
        summarize_protein_seed_stability(shifted)
    with pytest.raises(ValueError, match="other cells"):
        check_seed_stability(shifted)
    # The same cells in another order are still aligned by name.
    reordered = {0: decomposition(cells), 1: decomposition(cells[::-1])}
    assert summarize_protein_seed_stability(reordered).shape[0] == 1

    # Constant all-zero embeddings trigger SEED_LATENT_INSTABILITY in check_seed_stability
    with pytest.warns(UserWarning, match="constant"):
        rep_const = check_seed_stability({0: np.zeros((60, 3)), 1: np.zeros((60, 3))})
    assert any(f.code == "SEED_LATENT_INSTABILITY" for f in rep_const.flags)


def test_group_c_cell_keyed_counterfactual_draws_empty_indices_and_kl_gated_lr(fit):
    """sample_counterfactual_expression draws are invariant to batch_size/order; empty indices fail cleanly; LR waits for KL warmup."""
    model, adata = fit["model"], fit["adata"]

    # 1. Batch-size and subset-order invariance of cell-keyed Philox draws
    ds_full = model.sample_counterfactual_expression(
        adata, indices=np.arange(10), target_samples=["S_0", "S_2"], n_draws=3, batch_size=64, random_state=42
    )
    ds_small_bs = model.sample_counterfactual_expression(
        adata, indices=np.arange(10), target_samples=["S_0", "S_2"], n_draws=3, batch_size=3, random_state=42
    )
    ds_reordered = model.sample_counterfactual_expression(
        adata, indices=[7, 1, 4], target_samples=["S_0", "S_2"], n_draws=3, batch_size=2, random_state=42
    )
    np.testing.assert_allclose(ds_full["rna_rate"].values, ds_small_bs["rna_rate"].values, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        ds_full["protein_native"].values, ds_small_bs["protein_native"].values, rtol=1e-5, atol=1e-5, equal_nan=True
    )
    sub_names = [str(adata.obs_names[i]) for i in [7, 1, 4]]
    np.testing.assert_allclose(
        ds_full["rna_rate"].sel(cell_name=sub_names).values,
        ds_reordered["rna_rate"].values,
        rtol=1e-5,
        atol=1e-5,
    )

    # 2. Empty indices / all-False masks fail uniformly with a named ValueError
    empty_mask = np.zeros(adata.n_obs, dtype=bool)
    for fn in (
        lambda idx: model.get_latent_representation(adata, indices=idx),
        lambda idx: model.get_protein_noise_decomposition(adata, indices=idx, n_draws=2),
        lambda idx: model.gate_proteins(adata, indices=idx, n_draws=2),
        lambda idx: model.sample_counterfactual_expression(adata, indices=idx, n_draws=2),
    ):
        for bad_idx in ([], empty_mask):
            with pytest.raises(ValueError, match="indices selects no cells"):
                fn(bad_idx)

    # 3. KL-gated reduce_lr_on_plateau does not decay LR before n_epochs_kl_warmup completes
    ad_lr = adata.copy()
    ad_lr.uns.pop("_scvi_uuid", None)
    HDProVI.setup_anndata(
        ad_lr, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    m_lr = HDProVI(ad_lr, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_lr.train(
        max_epochs=4,
        n_epochs_kl_warmup=5,
        lr=2e-3,
        reduce_lr_on_plateau=True,
        plan_kwargs={"lr_patience": 1, "lr_factor": 0.5},
        accelerator="cpu",
        batch_size=128,
    )
    opt = m_lr.trainer.optimizers[0]
    assert opt.param_groups[0]["lr"] == pytest.approx(2e-3)


def test_rare_marker_with_low_native_share_is_warn_not_fail(fit):
    """Review finding A2: the rare-marker exemption covers the native-fraction rule too."""
    model, adata = fit["model"], fit["adata"]
    raw = adata.obsm["protein"][["P_0"]].astype(float)
    positive = np.arange(adata.n_obs) % 100 == 0  # 1% of cells carry the marker
    native = raw.where(positive[:, None], 0.0)
    decomp = {
        "native": native,
        "ambient": raw - native,
        "nonspecific": raw * 0.0,
        "observed": raw.copy(),
        "foreground_probability": pd.DataFrame({"P_0": np.where(positive, 0.99, 0.01)}, index=adata.obs_names),
        "positive_probability": pd.DataFrame({"P_0": np.where(positive, 0.99, 0.01)}, index=adata.obs_names),
    }
    rep = check_protein_collapse(model, adata, decomp=decomp)
    row = rep.tables["protein_collapse"].loc["P_0"]
    assert row["native_fraction"] < rep.thresholds.switched_off_native_fraction  # the rule that used to FAIL
    assert row["status"] == "WARN"
    assert "P_0" not in rep.switched_off_proteins
    flag = next(f for f in rep.flags if f.target == "P_0")
    assert flag.code == "PROTEIN_LOW_SIGNAL" and "rare positive population" in flag.message

    # The same low native share with no positive population still fails.
    flat = {**decomp, "foreground_probability": decomp["foreground_probability"] * 0 + 0.01}
    flat["positive_probability"] = flat["foreground_probability"]
    assert "P_0" in check_protein_collapse(model, adata, decomp=flat).switched_off_proteins
