"""Phase 3 tests for the unified executable diagnostics suite and seed/latent stability."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

from hdprovi import (
    DiagnosticReport,
    DiagnosticThresholds,
    HDProVI,
    combine_hdprovi_seed_results,
    estimate_adt_ambient_per_sample,
    latent_stability,
    summarize_protein_seed_stability,
)
from hdprovi.diagnostics import (
    check_ambient_isotype_calibration,
    check_donor_ppc,
    check_latent_disentanglement,
    check_protein_collapse,
    check_rna_protein_concordance,
    check_seed_stability,
)


def _train_multidonor_model(
    fixture: dict,
    *,
    noise_model: Literal["ambient_isotype", "totalvi", "ambient"] = "ambient_isotype",
    max_epochs: int = 20,
):
    adata = fixture["adata"].copy()
    lanes = fixture["lanes"]
    adt_features = fixture["adt_features"]
    isotype_names = fixture["isotype_names"]
    sample_ids = sorted(lanes.keys())

    ambient = (
        None
        if noise_model == "totalvi"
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
        protein_noise_model=noise_model,
        ambient_profile=ambient,
        isotype_names=isotype_names if noise_model == "ambient_isotype" else None,
        n_latent=8,
        n_latent_u=6,
        n_latent_sample=4,
    )
    model.train(
        max_epochs=max_epochs,
        accelerator="cpu",
        batch_size=64,
        plan_kwargs={"n_epochs_kl_warmup": max(5, max_epochs // 2)},
    )
    return model, adata


def test_protein_collapse_flags_switched_off_target_only(synthetic_multidonor_citeseq):
    """Collapsing one protein's native share triggers PROTEIN_SWITCHED_OFF (FAIL) on that protein only."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="ambient_isotype", max_epochs=15)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=5)

    # Plant severe ambient inflation collapsing P_0 only, while keeping markers healthy
    planted = {k: v.copy() for k, v in decomp.items()}
    planted["native"]["P_0"] = 0.01
    planted["foreground_probability"]["P_0"] = 0.01
    # a collapsed protein has no positive cells either; otherwise the rare-marker exemption applies
    planted["positive_probability"]["P_0"] = 0.01
    planted["ambient"]["P_0"] = 50.0
    planted["observed"]["P_0"] = 50.01 + planted["nonspecific"]["P_0"]
    # Keep all other biological proteins clearly healthy
    for col in planted["native"].columns:
        if col != "P_0":
            planted["native"][col] = np.maximum(planted["native"][col], 5.0)
            planted["foreground_probability"][col] = 0.85
            planted["observed"][col] = planted["native"][col] + planted["ambient"][col] + planted["nonspecific"][col]

    rep = check_protein_collapse(model, adata, decomp=planted)
    assert rep.has_failures
    assert rep.switched_off_proteins == ["P_0"]
    fail_codes = {(f.code, f.target, f.severity) for f in rep.flags}
    assert ("PROTEIN_SWITCHED_OFF", "P_0", "FAIL") in fail_codes

    # Verify report serialization & markdown rendering
    as_dict = rep.to_dict()
    assert as_dict["switched_off_proteins"] == ["P_0"]
    md = rep.to_markdown()
    assert "PROTEIN_SWITCHED_OFF" in md
    assert "P_0" in md


def test_latent_disentanglement_detects_residual_collapse(synthetic_multidonor_citeseq):
    """Zeroing sample residual weights triggers RESIDUAL_COLLAPSE (FAIL)."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="totalvi", max_epochs=10)

    # Zero out the residual output projection in qz so eps == 0 identically
    with torch.no_grad():
        for name, param in model.module.qz.named_parameters():
            if "embed" in name or "out" in name or "attn" in name or "fc" in name or "lin" in name:
                param.zero_()
    rep = check_latent_disentanglement(model, adata, cell_type_key="cell_type")
    assert rep.metrics["r_eps"] < DiagnosticThresholds().residual_collapse_fail
    assert rep.has_failures
    assert any(f.code == "RESIDUAL_COLLAPSE" and f.severity == "FAIL" for f in rep.flags)


def test_donor_ppc_ranks_5x_donor_protein_perturbation_first(synthetic_multidonor_citeseq):
    """A 5x perturbation on one (donor, protein) ranks #1 in donor PPC residuals."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="ambient_isotype", max_epochs=15)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=5)

    # Perturb S_3's observed P_4 counts in adata by 10x after model fitting (using unperturbed model predictions)
    perturbed = adata.copy()
    prot_df = perturbed.obsm["protein"].copy()
    is_s3 = perturbed.obs["sample"].astype(str).to_numpy() == "S_3"
    prot_df.loc[is_s3, "P_4"] = prot_df.loc[is_s3, "P_4"] * 10.0 + 100.0
    perturbed.obsm["protein"] = prot_df
    HDProVI.setup_anndata(
        perturbed,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )

    rep = check_donor_ppc(model, perturbed, decomp=decomp)
    ppc = rep.tables["donor_ppc"]
    assert len(ppc) > 0
    top = ppc.iloc[0]
    assert top["stratum"] == "S_3"
    assert top["protein"] == "P_4"


def test_rna_protein_concordance_and_calibration(synthetic_multidonor_citeseq):
    """Concordance passes on planted marker pairs and flags a scrambled protein."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="ambient_isotype", max_epochs=25)
    marker_pairs = synthetic_multidonor_citeseq["truth"]["marker_pairs"]
    decomp = model.get_protein_noise_decomposition(adata, n_draws=5)

    cal = check_ambient_isotype_calibration(model, adata, decomp=decomp)
    assert cal.metrics["max_isotype_native_mean"] < 1e-5
    assert not any(f.code == "ISOTYPE_LEAKAGE" for f in cal.flags)

    conc = check_rna_protein_concordance(model, adata, marker_pairs=marker_pairs, decomp=decomp)
    assert conc.metrics["median_marker_rho_native"] > 0.3

    # Scramble P_4 native values -> must trigger MARKER_CONCORDANCE_DROP
    scrambled = {k: v.copy() for k, v in decomp.items()}
    rng = np.random.default_rng(0)
    scrambled["native"]["P_4"] = rng.permutation(scrambled["native"]["P_4"].to_numpy())
    conc_bad = check_rna_protein_concordance(model, adata, marker_pairs=marker_pairs, decomp=scrambled)
    assert any(f.code == "MARKER_CONCORDANCE_DROP" and f.target == "P_4:G_10" for f in conc_bad.flags)


def test_latent_stability_is_rotation_invariant_and_seed_stability_flags_noise():
    """Orthogonally rotated embeddings score 1.0; noisy seed protein triggers SEED_INSTABILITY."""
    rng = np.random.default_rng(123)
    z = rng.normal(size=(120, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    z_rot = z @ q

    res_rot = latent_stability({0: z, 1: z_rot}, k=10)
    assert res_rot["knn_overlap_mean"] == pytest.approx(1.0, abs=1e-6)
    assert res_rot["distance_spearman_mean"] == pytest.approx(1.0, abs=1e-6)

    z_rand = rng.normal(size=(120, 8))
    res_rand = latent_stability({0: z, 1: z_rand}, k=10)
    assert res_rand["knn_overlap_mean"] < 0.25

    # Seed stability on protein decompositions: P_0 stable across seeds, P_1 random -> flagged
    idx = [f"c_{i}" for i in range(80)]
    base_signal = rng.uniform(0, 50, size=80)
    decomps = {
        0: {
            "native": pd.DataFrame({"P_0": base_signal, "P_1": rng.uniform(0, 50, size=80)}, index=idx),
            "foreground_probability": pd.DataFrame({"P_0": np.full(80, 0.8), "P_1": np.full(80, 0.2)}, index=idx),
        },
        1: {
            "native": pd.DataFrame(
                {"P_0": base_signal + rng.normal(0, 0.5, size=80), "P_1": rng.uniform(0, 50, size=80)}, index=idx
            ),
            "foreground_probability": pd.DataFrame({"P_0": np.full(80, 0.82), "P_1": np.full(80, 0.7)}, index=idx),
        },
    }
    stab_rep = check_seed_stability(decomps)
    assert any(f.code == "SEED_INSTABILITY" and f.target == "P_1" for f in stab_rep.flags)
    assert not any(f.code == "SEED_INSTABILITY" and f.target == "P_0" for f in stab_rep.flags)

    summary = summarize_protein_seed_stability(decomps)
    assert summary.loc["P_0", "median_spearman"] > 0.95
    assert summary.loc["P_1", "fg_prob_sd"] > 0.2

    # Extension to combine_hdprovi_seed_results on protein-indexed xarray Datasets
    ds_by_seed = {}
    for s in (0, 1):
        vals = np.stack(
            [np.column_stack([base_signal + rng.normal(0, 0.1, 80), rng.uniform(0, 50, 80)]) for _ in range(3)],
            axis=0,
        )
        fg_vals = np.full((3, 80, 2), 0.8 if s == 0 else 0.7)
        ds_by_seed[s] = xr.Dataset(
            {
                "native": (("draw", "cell", "protein"), vals),
                "foreground_probability": (("draw", "cell", "protein"), fg_vals),
            },
            coords={"draw": [0, 1, 2], "cell": idx, "protein": ["P_0", "P_1"]},
            attrs={"schema_version": "2.0", "random_state": s},
        )
    combined = combine_hdprovi_seed_results(ds_by_seed)
    assert "native_protein_median_spearman" in combined.data_vars
    assert float(combined["native_protein_median_spearman"].sel(protein="P_0")) > 0.95
    assert "fg_prob_sd" in combined.data_vars


@pytest.mark.parametrize("mode", ["totalvi", "ambient", "ambient_isotype"])
def test_model_run_diagnostics_across_all_noise_modes(synthetic_multidonor_citeseq, mode):
    """model.run_diagnostics() executes end-to-end across all three protein noise modes."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model=mode, max_epochs=5)
    report = model.run_diagnostics(
        adata,
        cell_type_key="cell_type",
        marker_pairs=synthetic_multidonor_citeseq["truth"]["marker_pairs"],
        n_draws=3,
    )
    assert isinstance(report, DiagnosticReport)
    assert "protein_collapse" in report.tables
    assert "ambient_calibration" in report.tables
    assert "protein_feature_diff" in report.tables
    assert "protein_cell_diff_by_sample" in report.tables
    assert "rna_protein_concordance" in report.tables
    assert "latent_disentanglement" in report.tables
    assert "donor_ppc" in report.tables
    assert report.metrics["protein_noise_model"] == mode
    assert isinstance(report.to_markdown(), str)


def test_pre_post_decontamination_diffs_and_plot(synthetic_multidonor_citeseq, synthetic_mixed_panel_mudata, tmp_path):
    """scCustomize-style cell/feature decontamination diffs work on AnnData, partial-panel MuData, and plotting."""
    from hdprovi.diagnostics import plot_decontamination_diff, protein_cell_diff, protein_feature_diff

    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="ambient_isotype", max_epochs=20)

    # 1. Cell-level diff (inplace=True writes hdprovi_* columns into adata.obs)
    cell_df = model.add_decontamination_diff(adata, inplace=True, n_draws=5)
    expected_cols = {
        "n_proteins_measured",
        "raw_adt_total",
        "native_adt_total",
        "ambient_adt_total",
        "nonspecific_adt_total",
        "adt_removed",
        "pct_adt_removed",
        "ambient_pct_of_observed",
        "nonspecific_pct_of_observed",
        "n_proteins_raw",
        "n_proteins_positive",
        "n_proteins_diff",
        "pct_proteins_diff",
    }
    assert expected_cols <= set(cell_df.columns)
    assert len(cell_df) == adata.n_obs
    for col in expected_cols:
        assert f"hdprovi_{col}" in adata.obs.columns
    np.testing.assert_allclose(
        cell_df["adt_removed"].to_numpy(),
        cell_df["raw_adt_total"].to_numpy() - cell_df["native_adt_total"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    # 2. Cohort-wide and sample-stratified feature diffs via convenience wrapper
    bundle = model.get_decontamination_diff(adata, group_key="sample", n_draws=5)
    assert {"cell_diff", "feature_diff", "sample_summary"} == set(bundle.keys())
    strat = bundle["feature_diff"]
    assert {"group", "protein", "raw_sum", "native_sum", "count_diff", "pct_diff", "ambient_pct"} <= set(strat.columns)
    assert len(bundle["sample_summary"]) == len(model.sample_order)

    feat_all = protein_feature_diff(model, adata, n_draws=5)
    assert feat_all.index.name == "protein"
    # High-ambient P_2/P_3 must have higher estimated ambient share than lineage marker P_4
    assert feat_all.loc["P_2", "ambient_pct"] > feat_all.loc["P_4", "ambient_pct"]
    assert feat_all.loc["P_3", "ambient_pct"] > feat_all.loc["P_4", "ambient_pct"]

    # 3. Partial-panel & RNA-only MuData masks unmeasured cells cleanly to NaN
    mdata = synthetic_mixed_panel_mudata["mdata"]
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    measured_by_sample = synthetic_mixed_panel_mudata["measured_by_sample"]
    m_model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="totalvi",
        measured_proteins_by_sample=measured_by_sample,
        n_latent=4,
        n_latent_u=4,
    )
    m_model.train(max_epochs=2, accelerator="cpu", batch_size=64)
    m_cell = protein_cell_diff(m_model, mdata, n_draws=3)
    rna_only_samples = [sid for sid, prots in measured_by_sample.items() if len(prots) == 0]
    assert len(rna_only_samples) > 0
    rna_only_mask = mdata.mod["rna"].obs["sample"].astype(str).isin(rna_only_samples).to_numpy()
    assert (m_cell.loc[rna_only_mask, "n_proteins_measured"] == 0).all()
    assert m_cell.loc[rna_only_mask, "pct_adt_removed"].isna().all()
    assert m_cell.loc[~rna_only_mask, "pct_adt_removed"].notna().all()

    # 4. Lazy headless plotting (if matplotlib is installed in the test env)
    import hdprovi

    assert hdprovi.plot_diagnostic_report is not None
    assert hdprovi.plot_decontamination_diff is plot_decontamination_diff
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    png_path = tmp_path / "decontam_diff.png"
    fig = plot_decontamination_diff(
        feat_all,
        cell_df,
        sample_ids=adata.obs["sample"].astype(str).to_numpy(),
        pct_diff_threshold=20.0,
        save_path=str(png_path),
    )
    assert png_path.exists() and png_path.stat().st_size > 0
    plt.close(fig)

    # Cap annotations on dense feature tables via max_labels (default 25, None = all)
    big_feat = pd.DataFrame(
        {
            "protein": [f"P{i}" for i in range(60)],
            "raw_sum": np.linspace(100.0, 5000.0, 60),
            "native_sum": np.linspace(10.0, 500.0, 60),
            "pct_diff": np.linspace(30.0, 90.0, 60),
        }
    )
    fig_cap = plot_decontamination_diff(big_feat, pct_diff_threshold=25.0, max_labels=5)
    assert len(fig_cap.axes[0].texts) == 5
    plt.close(fig_cap)
    fig_all = plot_decontamination_diff(big_feat, pct_diff_threshold=25.0, max_labels=None)
    assert len(fig_all.axes[0].texts) == 60
    plt.close(fig_all)


def test_audit_regressions_diagnostics_json_integer_proteins_and_flags(synthetic_multidonor_citeseq):
    """Regressions for Batch 4 diagnostics findings: strict JSON, int protein names, PZ_SCALE_CLAMPED, DONOR_LEAKAGE_IN_U, xr.Dataset seed stability."""
    import json

    import xarray as xr

    from hdprovi.diagnostics import (
        check_latent_disentanglement,
        check_seed_stability,
        protein_cell_diff,
        run_diagnostics,
    )

    # 1. Integer-named proteins + unregistered copied adata + strict JSON serialization (allow_nan=False)
    adata = synthetic_multidonor_citeseq["adata"][:120].copy()
    adata.obs["sample"] = adata.obs["sample"].cat.remove_unused_categories()
    adata.obs["batch"] = adata.obs["batch"].cat.remove_unused_categories()
    int_cols = list(range(adata.obsm["protein"].shape[1]))
    adata.obsm["protein"] = pd.DataFrame(
        adata.obsm["protein"].to_numpy(dtype=np.float32),
        index=adata.obs_names,
        columns=int_cols,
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
        protein_noise_model="totalvi",
        n_latent=4,
        n_latent_u=4,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64)

    copied = adata.copy()
    copied.uns.pop("_scvi_uuid", None)
    rep = run_diagnostics(model, copied, cell_type_key="cell_type", n_draws=2, include_ppc=True)
    # Strict JSON (allow_nan=False) must succeed with zero numpy scalar / NaN errors
    payload = json.dumps(rep.to_dict(), allow_nan=False)
    assert isinstance(payload, str) and len(payload) > 0

    # Subset decomp alignment in protein_cell_diff(inplace=True)
    sub_decomp = model.get_protein_noise_decomposition(adata, indices=np.arange(10), n_draws=2)
    cell_diff_sub = protein_cell_diff(model, adata, decomp=sub_decomp, inplace=True, key_prefix="sub_")
    assert len(cell_diff_sub) == 10
    assert adata.obs["sub_raw_adt_total"].notna().sum() == 10

    # 2. Single-donor centered_v2 must NOT fire RESIDUAL_COLLAPSE
    single_ad = adata[adata.obs["sample"] == adata.obs["sample"].iloc[0]].copy()
    single_ad.obs["sample"] = single_ad.obs["sample"].cat.remove_unused_categories()
    single_ad.obs["batch"] = single_ad.obs["batch"].cat.remove_unused_categories()
    HDProVI.setup_anndata(
        single_ad,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    m_single = HDProVI(single_ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_single.train(max_epochs=1, accelerator="cpu", batch_size=32)
    rep_single = check_latent_disentanglement(m_single, single_ad)
    assert "RESIDUAL_COLLAPSE" not in {f.code for f in rep_single.flags}

    # 3. 2-donor completely disjoint latent u must trigger DONOR_LEAKAGE_IN_U (balanced_acc ~1.0 > 0.75)
    two_ad = adata[adata.obs["sample"].isin(list(adata.obs["sample"].cat.categories[:2]))].copy()
    two_ad.obs["sample"] = two_ad.obs["sample"].cat.remove_unused_categories()
    two_ad.obs["batch"] = two_ad.obs["batch"].cat.remove_unused_categories()
    s0_mask = (two_ad.obs["sample"] == two_ad.obs["sample"].cat.categories[0]).to_numpy()
    # Make genes completely disjoint between the two donors so u carries donor identity
    x_sep = two_ad.layers["counts"].copy()
    x_sep[s0_mask, :10] = 50.0
    x_sep[s0_mask, 10:] = 0.0
    x_sep[~s0_mask, :10] = 0.0
    x_sep[~s0_mask, 10:] = 50.0
    two_ad.layers["counts"] = x_sep
    HDProVI.setup_anndata(
        two_ad,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    m_two = HDProVI(two_ad, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_two.train(max_epochs=4, accelerator="cpu", batch_size=32)
    rep_two = check_latent_disentanglement(m_two, two_ad)
    assert rep_two.metrics["sample_probe_acc_u"] > 0.75
    assert "DONOR_LEAKAGE_IN_U" in {f.code for f in rep_two.flags}

    # 4. check_seed_stability accepts xr.Dataset directly
    ds_s0 = xr.Dataset(
        {
            "latent": (("cell", "dim"), np.arange(40, dtype=np.float64).reshape(20, 2)),
            "native": (
                ("cell", "protein"),
                np.arange(60, dtype=np.float64).reshape(20, 3) + 1.0,
            ),
        },
        coords={"protein": ["P0", "P1", "P2"]},
    )
    ds_s1 = xr.Dataset(
        {
            "latent": (("cell", "dim"), np.arange(40, dtype=np.float64).reshape(20, 2) + 0.01),
            "native": (
                ("cell", "protein"),
                np.arange(60, dtype=np.float64).reshape(20, 3) + 1.01,
            ),
        },
        coords={"protein": ["P0", "P1", "P2"]},
    )
    rep_seed = check_seed_stability({0: ds_s0, 1: ds_s1})
    assert rep_seed.metrics["seed_protein_median_spearman"] > 0.99
    assert "seed_latent_stability" in rep_seed.tables


def test_plot_diagnostic_report_summarize_cell_diff_and_flag(synthetic_multidonor_citeseq, tmp_path):
    """Directly test plot_diagnostic_report (full & empty), summarize_cell_diff_by_sample, and DiagnosticFlag."""
    import json

    import hdprovi
    from hdprovi.diagnostics import (
        DiagnosticFlag,
        DiagnosticReport,
        plot_diagnostic_report,
        protein_cell_diff,
        summarize_cell_diff_by_sample,
    )

    # 1. Direct DiagnosticFlag construction and strict JSON/Markdown serialization
    flag = DiagnosticFlag(
        code="TEST_FLAG",
        severity="WARN",
        scope="protein",
        target="P_0",
        value=0.05,
        threshold=0.1,
        message="Synthetic warning flag for serialization check.",
    )
    empty_rep = DiagnosticReport(flags=[flag], tables={}, metrics={"custom_nan": float("nan")})
    assert empty_rep.flags[0].code == "TEST_FLAG"
    d = empty_rep.to_dict()
    assert d["metrics"]["custom_nan"] is None
    assert json.loads(json.dumps(d, allow_nan=False))["flags"][0]["code"] == "TEST_FLAG"
    assert "TEST_FLAG" in empty_rep.to_markdown()

    # 2. Direct summarize_cell_diff_by_sample (including RNA-only sample NaN handling)
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="totalvi", max_epochs=2)
    cell_diff = protein_cell_diff(model, adata, n_draws=3)
    # Mark S_0 rows as unmeasured to exercise the n_measured_cells == 0 NaN branch
    cell_diff_mod = cell_diff.copy()
    s0_mask = adata.obs["sample"].astype(str).to_numpy() == "S_0"
    cell_diff_mod.loc[s0_mask, "n_proteins_measured"] = 0
    summary = summarize_cell_diff_by_sample(model, cell_diff_mod, adata)
    assert list(summary.index) == [str(s) for s in model.sample_order]
    assert int(summary.loc["S_0", "n_measured_cells"]) == 0
    assert np.isnan(summary.loc["S_0", "median_raw_adt_total"])
    assert int(summary.loc["S_1", "n_measured_cells"]) == int(summary.loc["S_1", "n_cells"])
    assert np.isfinite(summary.loc["S_1", "median_raw_adt_total"])

    # 3. Direct headless plot_diagnostic_report on full report (with UNMEASURED row) and empty report
    assert hdprovi.plot_diagnostic_report is plot_diagnostic_report
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full_rep = model.run_diagnostics(adata, cell_type_key="cell_type", n_draws=3, include_ppc=True)
    # Inject an UNMEASURED status row to cover the gray-bar branch
    collapse_tbl = full_rep.tables["protein_collapse"].copy()
    collapse_tbl.loc[collapse_tbl.index[0], "status"] = "UNMEASURED"
    full_rep.tables["protein_collapse"] = collapse_tbl

    full_png = tmp_path / "diag_report_full.png"
    fig_full = plot_diagnostic_report(full_rep, save_path=str(full_png))
    assert full_png.exists() and full_png.stat().st_size > 0
    plt.close(fig_full)

    empty_png = tmp_path / "diag_report_empty.png"
    fig_empty = plot_diagnostic_report(empty_rep, save_path=str(empty_png))
    assert empty_png.exists() and empty_png.stat().st_size > 0
    plt.close(fig_empty)


def test_group_b_posterior_diagnostics_ppc_min_cells_and_outlier_modes(synthetic_multidonor_citeseq):
    """Verify native_posterior concordance/seed stability, PPC min_cells guard, and outlier pair modes."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="ambient_isotype", max_epochs=8)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=3)

    # 1. Concordance reports rho_native_posterior and supports component="native_posterior"
    marker_pairs = synthetic_multidonor_citeseq["truth"]["marker_pairs"]
    conc = check_rna_protein_concordance(
        model, adata, marker_pairs=marker_pairs, decomp=decomp, component="native_posterior"
    )
    assert "rho_native_posterior" in conc.tables["rna_protein_concordance"].columns
    assert "median_marker_rho_native_posterior" in conc.metrics

    # 2. Seed stability defaults to native_posterior when present and combine_hdprovi_seed_results adds fg_prob_sd for protein_foreground_probability
    d2 = {k: v.copy() for k, v in decomp.items()}
    stab_df = summarize_protein_seed_stability({0: decomp, 1: d2})
    assert np.allclose(stab_df["median_spearman"].dropna().to_numpy(), 1.0)
    stab_rep = check_seed_stability({0: decomp, 1: d2})
    assert stab_rep.metrics["seed_protein_median_spearman"] == pytest.approx(1.0)

    cf0 = model.sample_counterfactual_expression(
        adata, indices=range(8), target_samples=["S_0", "S_1"], n_draws=2, random_state=0
    )
    cf1 = model.sample_counterfactual_expression(
        adata, indices=range(8), target_samples=["S_0", "S_1"], n_draws=2, random_state=1
    )
    comb = combine_hdprovi_seed_results({0: cf0, 1: cf1})
    assert "fg_prob_sd" in comb.data_vars

    # 3. check_donor_ppc skips 1-cell strata when group_key is set
    adata_rare = adata.copy()
    ct_vals = adata_rare.obs["cell_type"].astype(str).to_numpy()
    ct_vals[0] = "singleton_stratum"
    adata_rare.obs["cell_type_rare"] = ct_vals
    ppc_rep = check_donor_ppc(model, adata_rare, group_key="cell_type_rare", decomp=decomp)
    assert ppc_rep.metrics["ppc_n_strata_skipped_min_cells"] > 0
    assert not ppc_rep.tables["donor_ppc"]["stratum"].str.endswith("::singleton_stratum").any()

    # A check that skipped every stratum must not read as a pass
    untested = check_donor_ppc(model, adata, group_key="cell_type", decomp=decomp, min_cells=adata.n_obs + 1)
    assert untested.tables["donor_ppc"].empty
    assert "DONOR_PPC_NOT_TESTED" in [flag.code for flag in untested.flags]
    assert "DONOR_PPC_NOT_TESTED" not in [flag.code for flag in ppc_rep.flags]

    # 4. get_outlier_cell_sample_pairs validates subsample_size and supports per_sample + require_matched_modality
    with pytest.raises(ValueError, match="subsample_size"):
        model.get_outlier_cell_sample_pairs(adata, subsample_size=-1)
    out_ps = model.get_outlier_cell_sample_pairs(
        adata, threshold_mode="per_sample", require_matched_modality=True, random_state=0
    )
    assert out_ps["is_admissible"].shape == (adata.n_obs, len(model.sample_order))


def test_two_tier_diagnostic_report_model_status_and_protein_lists():
    """Two-tier DiagnosticReport separates global model_status from isolated per-protein flags."""
    from hdprovi.diagnostics import DiagnosticFlag

    prots = [f"P_{i}" for i in range(10)]
    base_table = pd.DataFrame({"status": ["OK"] * 10}, index=pd.Index(prots, name="protein"))

    # 1. All healthy -> OK
    rep_ok = DiagnosticReport(flags=[], tables={"protein_collapse": base_table})
    assert rep_ok.model_status == "OK"
    assert not rep_ok.has_failures
    assert not rep_ok.has_warnings
    assert rep_ok.flagged_proteins == []
    assert rep_ok.passing_proteins == sorted(prots)

    # 2. Isolated switched-off protein (1/10 = 10% < 25%) -> model_status WARN, backward-compatible has_failures True
    tbl_one = base_table.copy()
    tbl_one.loc["P_0", "status"] = "FAIL"
    flag_p0 = DiagnosticFlag(
        code="PROTEIN_SWITCHED_OFF",
        severity="FAIL",
        scope="protein",
        target="P_0",
        value=0.01,
        threshold=0.05,
        message="P_0 collapsed.",
    )
    rep_one = DiagnosticReport(flags=[flag_p0], tables={"protein_collapse": tbl_one})
    assert rep_one.model_status == "WARN"
    assert rep_one.has_failures
    assert rep_one.switched_off_proteins == ["P_0"]
    assert rep_one.flagged_proteins == ["P_0"]
    assert rep_one.passing_proteins == sorted(p for p in prots if p != "P_0")
    as_dict = rep_one.to_dict()
    assert as_dict["model_status"] == "WARN"
    assert as_dict["flagged_proteins"] == ["P_0"]
    assert as_dict["passing_proteins"] == sorted(p for p in prots if p != "P_0")
    md = rep_one.to_markdown()
    assert "Model status:** WARN" in md
    assert "P_0" in md

    # 3. Widespread collapse (4/10 = 40% >= 25%) -> model_status FAIL
    collapsed = ["P_0", "P_1", "P_2", "P_3"]
    tbl_wide = base_table.copy()
    tbl_wide.loc[collapsed, "status"] = "FAIL"
    wide_flags = [
        DiagnosticFlag(
            code="PROTEIN_SWITCHED_OFF",
            severity="FAIL",
            scope="protein",
            target=p,
            value=0.01,
            threshold=0.05,
            message=f"{p} collapsed.",
        )
        for p in collapsed
    ]
    rep_wide = DiagnosticReport(flags=wide_flags, tables={"protein_collapse": tbl_wide})
    assert rep_wide.model_status == "FAIL"
    assert rep_wide.flagged_proteins == collapsed
    assert rep_wide.passing_proteins == sorted(set(prots) - set(collapsed))

    # 4. Global/latent/isotype FAIL flag -> model_status FAIL even with 0 switched-off proteins
    for global_flag in (
        DiagnosticFlag("RESIDUAL_COLLAPSE", "FAIL", "latent", "eps", 1e-5, 1e-3, "Residual collapsed."),
        DiagnosticFlag("ISOTYPE_LEAKAGE", "FAIL", "protein", "IgG1", 0.5, 1e-3, "Isotype leaked."),
        DiagnosticFlag("AMBIENT_PROFILE_MISALIGNED", "FAIL", "global", "ambient_profile", -0.6, 0.1, "Misaligned."),
    ):
        rep_fail = DiagnosticReport(flags=[global_flag], tables={"protein_collapse": base_table})
        assert rep_fail.model_status == "FAIL"

    # 5. MARKER_CONCORDANCE_DROP target "P_4:G_10" extracts protein "P_4" into flagged_proteins
    conc_flag = DiagnosticFlag(
        code="MARKER_CONCORDANCE_DROP",
        severity="WARN",
        scope="protein",
        target="P_4:G_10",
        value=0.05,
        threshold=0.15,
        message="Concordance drop.",
    )
    rep_conc = DiagnosticReport(flags=[conc_flag], tables={"protein_collapse": base_table})
    assert rep_conc.model_status == "WARN"
    assert rep_conc.flagged_proteins == ["P_4"]
    assert "P_4" not in rep_conc.passing_proteins


def test_ambient_order_sanity_check_detects_misaligned_profile(synthetic_multidonor_citeseq):
    """Ambient-order sanity check passes on aligned profiles and flags reversed/permuted ambient ordering."""
    model, adata = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="ambient_isotype", max_epochs=5)
    decomp = model.get_protein_noise_decomposition(adata, n_draws=3)

    # Set an ambient profile positively aligned with mean observed cell counts -> no misalignment flag
    raw_means = adata.obsm["protein"].to_numpy(dtype=np.float64).mean(axis=0)
    aligned_rates = raw_means / raw_means.sum()
    with torch.no_grad():
        aligned_t = torch.tensor(aligned_rates, dtype=model.module.ambient_profile.dtype)
        model.module.ambient_profile.copy_(aligned_t.unsqueeze(0).expand_as(model.module.ambient_profile))
        model.module.sample_ambient_rates.copy_(aligned_t.unsqueeze(0).expand_as(model.module.sample_ambient_rates))

    cal_ok = check_ambient_isotype_calibration(model, adata, decomp=decomp)
    assert cal_ok.metrics["ambient_profile_spearman"] > 0.9
    assert not any(f.code in {"AMBIENT_PROFILE_MISALIGNED", "AMBIENT_PROFILE_WEAK_ALIGNMENT"} for f in cal_ok.flags)
    assert cal_ok.model_status != "FAIL"

    # Weak alignment band (0.10 <= rho < 0.20) -> global WARN AMBIENT_PROFILE_WEAK_ALIGNMENT
    # Swap only enough pairs or raise warn threshold directly on the aligned profile with rho=0.15
    cal_weak = check_ambient_isotype_calibration(
        model,
        adata,
        decomp=decomp,
        thresholds=DiagnosticThresholds(ambient_order_min_spearman=0.10, ambient_order_warn_spearman=1.01),
    )
    assert cal_weak.metrics["ambient_profile_spearman"] > 0.10
    assert any(
        f.code == "AMBIENT_PROFILE_WEAK_ALIGNMENT" and f.severity == "WARN" and f.scope == "global"
        for f in cal_weak.flags
    )
    assert not any(f.code == "AMBIENT_PROFILE_MISALIGNED" for f in cal_weak.flags)
    assert cal_weak.model_status != "FAIL"

    # Reverse the ambient profile order relative to raw_means ranks -> negative Spearman -> FAIL
    order = np.argsort(raw_means)
    inverted = np.empty_like(aligned_rates)
    inverted[order] = aligned_rates[order[::-1]]
    with torch.no_grad():
        inv_t = torch.tensor(inverted, dtype=model.module.ambient_profile.dtype)
        model.module.ambient_profile.copy_(inv_t.unsqueeze(0).expand_as(model.module.ambient_profile))
        model.module.sample_ambient_rates.copy_(inv_t.unsqueeze(0).expand_as(model.module.sample_ambient_rates))

    cal_bad = check_ambient_isotype_calibration(model, adata, decomp=decomp)
    assert cal_bad.metrics["ambient_profile_spearman"] < -0.5
    assert any(
        f.code == "AMBIENT_PROFILE_MISALIGNED" and f.severity == "FAIL" and f.scope == "global" for f in cal_bad.flags
    )
    assert cal_bad.model_status == "FAIL"

    # totalvi mode has no empty-droplet ambient profile and must not emit alignment flags
    model_tv, adata_tv = _train_multidonor_model(synthetic_multidonor_citeseq, noise_model="totalvi", max_epochs=2)
    cal_tv = check_ambient_isotype_calibration(model_tv, adata_tv, n_draws=2)
    assert not any(f.code in {"AMBIENT_PROFILE_MISALIGNED", "AMBIENT_PROFILE_WEAK_ALIGNMENT"} for f in cal_tv.flags)
