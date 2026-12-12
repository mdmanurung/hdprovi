"""Phase 2 tests for MuData registration, mixed panels, RNA-only integration, and fallbacks."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scvi import REGISTRY_KEYS

from hdprovi import HDProVI, MaskConfigurationError, estimate_adt_ambient_per_sample


def _estimate_mixed_panel_ambient(fixture: dict) -> object:
    """Estimate per-sample ambient profile for CITE-seq samples only (S_0..S_3)."""
    citeseq_samples = ["S_0", "S_1", "S_2", "S_3"]
    lanes = fixture["lanes"]
    adt_features = fixture["adt_features"]
    return estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in citeseq_samples},
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
        shrinkage="empirical_bayes",
    )


def test_setup_mudata_mixed_panel_end_to_end(synthetic_mixed_panel_mudata, tmp_path):
    """Mixed-panel MuData (full, partial no-isotype, RNA-only) trains, masks, imputes, and round-trips."""
    mdata = synthetic_mixed_panel_mudata["mdata"]
    measured_by_sample = synthetic_mixed_panel_mudata["measured_by_sample"]
    isotype_names = synthetic_mixed_panel_mudata["isotype_names"]
    ambient = _estimate_mixed_panel_ambient(synthetic_mixed_panel_mudata)

    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={
            "rna_layer": "rna",
            "protein_layer": "prot",
            "sample_key": "rna",
            "batch_key": "rna",
        },
    )
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=isotype_names,
        measured_proteins_by_sample=measured_by_sample,
        n_latent=6,
        n_latent_u=6,
        n_latent_sample=4,
    )

    assert model.sample_noise_modes_ == {
        "S_0": "ambient_isotype",
        "S_1": "ambient_isotype",
        "S_2": "ambient",
        "S_3": "ambient",
        "S_4": "rna_only",
        "S_5": "rna_only",
    }

    model.train(max_epochs=3, accelerator="cpu", batch_size=64, check_val_every_n_epoch=1)

    # Verify zero encoder & protein likelihood dependence on unmeasured protein entries
    model.module.eval()
    loader = model._make_data_loader(adata=mdata, batch_size=len(mdata), shuffle=False)
    tensors = next(iter(loader))
    tensors_perturbed = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in tensors.items()}

    sample_codes = tensors[REGISTRY_KEYS.SAMPLE_KEY].long().reshape(-1)
    mask_rows = model.module.sample_protein_mask[sample_codes]  # (N, P) bool
    unmeasured = ~mask_rows
    assert unmeasured.any()
    tensors_perturbed[REGISTRY_KEYS.PROTEIN_EXP_KEY] = tensors_perturbed[REGISTRY_KEYS.PROTEIN_EXP_KEY].clone()
    tensors_perturbed[REGISTRY_KEYS.PROTEIN_EXP_KEY][unmeasured] = 9999.0

    with torch.no_grad():
        torch.manual_seed(123)
        inf_orig = model.module.inference(**model.module._get_inference_input(tensors))
        gen_orig = model.module.generative(**model.module._get_generative_input(tensors, inf_orig))
        loss_orig = model.module.loss(tensors, inf_orig, gen_orig)

        torch.manual_seed(123)
        inf_pert = model.module.inference(**model.module._get_inference_input(tensors_perturbed))
        gen_pert = model.module.generative(**model.module._get_generative_input(tensors_perturbed, inf_pert))
        loss_pert = model.module.loss(tensors_perturbed, inf_pert, gen_pert)

        torch.testing.assert_close(inf_orig["qu"].loc, inf_pert["qu"].loc, rtol=0.0, atol=1e-6)
        torch.testing.assert_close(inf_orig["qz"].loc, inf_pert["qz"].loc, rtol=0.0, atol=1e-6)
        torch.testing.assert_close(
            loss_orig.reconstruction_loss["reconst_loss_protein"],
            loss_pert.reconstruction_loss["reconst_loss_protein"],
            rtol=0.0,
            atol=1e-6,
        )
        # RNA-only cells (no measured proteins) must have identically zero protein reconstruction loss
        rna_only_cells = ~mask_rows.any(dim=1)
        assert rna_only_cells.any()
        torch.testing.assert_close(
            loss_orig.reconstruction_loss["reconst_loss_protein"][rna_only_cells],
            torch.zeros(int(rna_only_cells.sum()), dtype=loss_orig.reconstruction_loss["reconst_loss_protein"].dtype),
            rtol=0.0,
            atol=0.0,
        )

    # Masked decomposition (default): cohort C RNA-only and cohort B unmeasured proteins are NaN
    decomp_masked = model.get_protein_noise_decomposition(mdata, n_samples=5)
    obs_sample = mdata.mod["rna"].obs["sample"].astype(str).to_numpy()
    is_cohort_b = np.isin(obs_sample, ["S_2", "S_3"])
    is_cohort_c = np.isin(obs_sample, ["S_4", "S_5"])
    cohort_b_unmeasured_bio = ["P_6", "P_7", "P_8", "P_9"]
    cohort_b_measured_bio = ["P_0", "P_1", "P_2", "P_3", "P_4", "P_5"]

    assert decomp_masked["native"].loc[is_cohort_c].isna().all().all()
    assert decomp_masked["native"].loc[is_cohort_b, cohort_b_unmeasured_bio].isna().all().all()
    assert decomp_masked["native"].loc[is_cohort_b, cohort_b_measured_bio].notna().all().all()
    # Cohort B lacks isotypes -> nonspecific binding is clamped to 0 on measured proteins
    np.testing.assert_allclose(
        decomp_masked["nonspecific"].loc[is_cohort_b, cohort_b_measured_bio].to_numpy(),
        0.0,
        atol=1e-7,
    )

    # Unmasked decomposition (explicit imputation): finite native predictions for RNA-only & partial panels
    decomp_imputed = model.get_protein_noise_decomposition(mdata, n_samples=5, mask_unmeasured=False)
    assert np.isfinite(decomp_imputed["native"].to_numpy()).all()
    # positive_probability always stays NaN on unmeasured entries (no observed y)
    assert decomp_imputed["positive_probability"].loc[is_cohort_c].isna().all().all()
    assert decomp_imputed["positive_probability"].loc[is_cohort_b, cohort_b_unmeasured_bio].isna().all().all()

    # get_normalized_expression supports mask_unmeasured=True (default) and False (imputation)
    _, prot_masked = model.get_normalized_expression(mdata, n_samples=5, mask_unmeasured=True)
    _, prot_imputed = model.get_normalized_expression(mdata, n_samples=5, mask_unmeasured=False)
    bio_cols = [f"P_{i}" for i in range(10)]
    assert prot_masked.loc[is_cohort_c, bio_cols].isna().all().all()
    assert np.isfinite(prot_imputed.loc[is_cohort_c, bio_cols].to_numpy()).all()

    # MuData save / load round-trip
    save_dir = tmp_path / "mudata_ckpt"
    torch.manual_seed(0)
    z_before = model.get_latent_representation(mdata)
    model.save(save_dir, overwrite=True)

    loaded = HDProVI.load(save_dir, adata=mdata)
    torch.manual_seed(0)
    z_after = loaded.get_latent_representation(mdata)
    np.testing.assert_allclose(z_before, z_after, rtol=0.0, atol=1e-6)
    np.testing.assert_array_equal(
        model.module.sample_protein_mask.cpu().numpy(),
        loaded.module.sample_protein_mask.cpu().numpy(),
    )


def test_auto_inferred_sample_protein_mask_and_validation_errors(synthetic_mixed_panel_mudata):
    """Auto-inference detects partial & RNA-only samples; invalid explicit maps fail closed."""
    mdata = synthetic_mixed_panel_mudata["mdata"]
    measured_by_sample = synthetic_mixed_panel_mudata["measured_by_sample"]

    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={
            "rna_layer": "rna",
            "protein_layer": "prot",
            "sample_key": "rna",
            "batch_key": "rna",
        },
    )

    # Auto-inferred mask (no measured_proteins_by_sample)
    model_auto = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    sample_order = [str(s) for s in model_auto.sample_order]
    mask_np = model_auto.module.sample_protein_mask.cpu().numpy()
    for s_idx, sid in enumerate(sample_order):
        if sid in ("S_4", "S_5"):
            assert not mask_np[s_idx].any()
        elif sid in ("S_2", "S_3"):
            assert mask_np[s_idx].sum() == 6
        else:
            assert mask_np[s_idx].all()

    # override_missing_proteins=True forces all-True mask
    model_override = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="totalvi",
        override_missing_proteins=True,
        n_latent=4,
        n_latent_u=4,
    )
    assert bool(model_override.module.sample_protein_mask.all().item())

    # Unknown sample fails closed
    bad_sample = dict(measured_by_sample)
    bad_sample["S_UNKNOWN"] = ["P_0"]
    with pytest.raises(MaskConfigurationError, match="unknown sample"):
        HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", measured_proteins_by_sample=bad_sample)

    # Missing sample fails closed
    missing_sample = {k: v for k, v in measured_by_sample.items() if k != "S_5"}
    with pytest.raises(MaskConfigurationError, match="missing registered sample"):
        HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", measured_proteins_by_sample=missing_sample)

    # Unknown protein fails closed
    bad_prot = dict(measured_by_sample)
    bad_prot["S_0"] = [*measured_by_sample["S_0"], "NOT_A_PROTEIN"]
    with pytest.raises(MaskConfigurationError, match="unknown protein"):
        HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", measured_proteins_by_sample=bad_prot)
