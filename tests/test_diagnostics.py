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
    decomp = model.get_protein_noise_decomposition(adata, n_samples=5)

    # Plant severe ambient inflation collapsing P_0 only, while keeping markers healthy
    planted = {k: v.copy() for k, v in decomp.items()}
    planted["native"]["P_0"] = 0.01
    planted["foreground_probability"]["P_0"] = 0.01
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
    decomp = model.get_protein_noise_decomposition(adata, n_samples=5)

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
    decomp = model.get_protein_noise_decomposition(adata, n_samples=5)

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
        n_samples=3,
    )
    assert isinstance(report, DiagnosticReport)
    assert "protein_collapse" in report.tables
    assert "ambient_calibration" in report.tables
    assert "rna_protein_concordance" in report.tables
    assert "latent_disentanglement" in report.tables
    assert "donor_ppc" in report.tables
    assert report.metrics["protein_noise_model"] == mode
    assert isinstance(report.to_markdown(), str)
