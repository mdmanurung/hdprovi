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
    decomp_masked = model.get_protein_noise_decomposition(mdata, n_draws=5)
    obs_sample = mdata.mod["rna"].obs["sample"].astype(str).to_numpy()
    is_cohort_b = np.isin(obs_sample, ["S_2", "S_3"])
    is_cohort_c = np.isin(obs_sample, ["S_4", "S_5"])
    cohort_b_unmeasured_bio = ["P_6", "P_7", "P_8", "P_9"]
    cohort_b_measured_bio = ["P_0", "P_1", "P_2", "P_3", "P_4", "P_5"]

    assert decomp_masked["native"].loc[is_cohort_c].isna().all().all()
    assert decomp_masked["native"].loc[is_cohort_b, cohort_b_unmeasured_bio].isna().all().all()
    assert decomp_masked["native"].loc[is_cohort_b, cohort_b_measured_bio].notna().all().all()
    # Cohort B lacks isotypes -> nonspecific binding falls back to batch baseline eff * softplus(nuisance_eta) (h=0)
    ns_b = decomp_masked["nonspecific"].loc[is_cohort_b, cohort_b_measured_bio].to_numpy()
    assert np.isfinite(ns_b).all() and (ns_b > 0.0).all()
    # Constant within each batch because h is excluded (depends only on batch-level eta and efficiency)
    b_codes_b = mdata.mod["rna"].obs.loc[is_cohort_b, "batch"].astype(str).to_numpy()
    for bv in np.unique(b_codes_b):
        sub_ns = ns_b[b_codes_b == bv]
        np.testing.assert_allclose(sub_ns, np.broadcast_to(sub_ns[:1], sub_ns.shape), rtol=1e-5, atol=1e-5)

    # Unmasked decomposition (explicit imputation): finite native predictions for RNA-only & partial panels
    decomp_imputed = model.get_protein_noise_decomposition(mdata, n_draws=5, impute_unmeasured=True)
    assert np.isfinite(decomp_imputed["native"].to_numpy()).all()
    # positive_probability always stays NaN on unmeasured entries (no observed y)
    assert decomp_imputed["positive_probability"].loc[is_cohort_c].isna().all().all()
    assert decomp_imputed["positive_probability"].loc[is_cohort_b, cohort_b_unmeasured_bio].isna().all().all()

    # get_normalized_expression supports mask_unmeasured=True (default) and False (imputation)
    _, prot_masked = model.get_normalized_expression(mdata, n_samples=5, impute_unmeasured=False)
    _, prot_imputed = model.get_normalized_expression(mdata, n_samples=5, impute_unmeasured=True)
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


def test_audit_regressions_mudata_alignment_ambient_and_masking(synthetic_multidonor_citeseq, tmp_path):
    """Regressions for Batch 1 audit findings: MuData alignment, ambient_isotype masking, sparse SF, subset load."""
    import mudata as md
    import pandas as pd
    from anndata import AnnData
    from scipy import sparse

    from hdprovi import AmbientProfile, AmbientProfileError, estimate_adt_ambient, estimate_adt_ambient_per_sample

    # 1. AmbientProfile equality works on arrays, min_raw_counts < 1 rejected, 2D profile keeps n_empty_droplets=None
    p_arr = np.full((2, 4), 0.25, dtype=np.float64)
    ap1 = AmbientProfile(
        feature_names=["A", "B", "C", "D"],
        profile=p_arr,
        log1p_mean=np.zeros((2, 4)),
        log1p_sd=np.ones((2, 4)),
        dsb_log_mean=np.zeros((2, 4)),
        dsb_log_sd=np.ones((2, 4)),
        n_cell_free=100,
        index=("s0", "s1"),
        index_key="sample",
    )
    ap2 = AmbientProfile.from_dict(ap1.to_dict())
    assert ap1 == ap2
    assert ap1.n_empty_droplets is None
    with pytest.raises(ValueError, match="min_raw_counts"):
        estimate_adt_ambient(
            np.ones((60, 4), dtype=np.float32),
            np.array([f"bc_{i}" for i in range(60)]),
            np.array(["bc_0"]),
            ["A", "B", "C", "D"],
            min_raw_counts=0,
        )

    # 2. Misaligned MuData obs_names rejected by setup_mudata
    adata = synthetic_multidonor_citeseq["adata"].copy()
    rna = AnnData(X=adata.layers["counts"].copy(), obs=adata.obs.copy(), var=adata.var.copy())
    prot = AnnData(
        X=adata.obsm["protein"].to_numpy(dtype=np.float32),
        obs=adata.obs.iloc[::-1].copy(),
        var=pd.DataFrame(index=adata.obsm["protein"].columns),
    )
    bad_md = md.MuData({"rna": rna, "prot": prot})
    with pytest.raises(ValueError, match="obs_names do not match"):
        HDProVI.setup_mudata(
            bad_md,
            sample_key="sample",
            batch_key="batch",
            modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
        )

    # 3. ambient_isotype partial-panel no-isotype sample gets nonspecific == 0 under ambient_indexing == 'batch'
    #    AND explicit measured_proteins_by_sample overrides protein_batch_mask AND sparse protein size factor works
    sub = adata[adata.obs["sample"].isin(["S_0", "S_1"])].copy()
    sub.obs["sample"] = sub.obs["sample"].cat.remove_unused_categories()
    sub.obs["batch"] = sub.obs["batch"].cat.remove_unused_categories()
    # Make S_1 have all-zero protein counts while keeping its measured mask explicit (no isotypes)
    prots = list(sub.obsm["protein"].columns)
    iso = list(synthetic_multidonor_citeseq["isotype_names"])
    non_iso = [p for p in prots if p not in iso]
    sub_prot = sub.obsm["protein"].copy()
    sub_prot.loc[sub.obs["sample"] == "S_1", iso] = 0.0
    sub.obsm["protein"] = sub_prot

    HDProVI.setup_anndata(
        sub,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    pooled_amb = AmbientProfile(
        feature_names=prots,
        profile=np.full(len(prots), 1.0 / len(prots)),
        log1p_mean=np.zeros(len(prots)),
        log1p_sd=np.ones(len(prots)),
        dsb_log_mean=np.zeros(len(prots)),
        dsb_log_sd=np.ones(len(prots)),
        n_cell_free=100,
    )
    m_batch_amb = HDProVI(
        sub,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=pooled_amb,
        isotype_names=iso,
        measured_proteins_by_sample={"S_0": prots, "S_1": non_iso},
        use_observed_lib_size=False,
        n_latent=4,
        n_latent_u=4,
    )
    assert m_batch_amb.module.ambient_indexing == "batch"
    m_batch_amb.train(max_epochs=2, accelerator="cpu", batch_size=32)
    dec = m_batch_amb.get_protein_noise_decomposition(sub, n_draws=2, impute_unmeasured=True)
    s1_rows = sub.obs["sample"].astype(str).to_numpy() == "S_1"
    ns_s1 = dec["nonspecific"].to_numpy()[s1_rows]
    assert np.isfinite(ns_s1).all() and (ns_s1 > 0.0).all()
    # Constant within each batch because S_1 has 0 measured isotypes (inherits batch baseline eff * softplus(eta))
    b_s1 = sub.obs["batch"].astype(str).to_numpy()[s1_rows]
    for bv in np.unique(b_s1):
        sub_ns = ns_s1[b_s1 == bv]
        np.testing.assert_allclose(sub_ns, np.broadcast_to(sub_ns[:1], sub_ns.shape), rtol=1e-5, atol=1e-5)

    # Sparse protein matrix size_factor="total_adt" works
    sub_sp = sub.copy()
    sub_sp.obsm["protein"] = sparse.csr_matrix(sub.obsm["protein"].to_numpy(dtype=np.float32))
    sf = m_batch_amb._protein_size_factor(sub_sp)
    assert sf.shape == (sub_sp.n_obs,) and np.isfinite(sf).all()

    # 4. Lane-indexed ambient profile + sample-subset HDProVI.load() succeeds cleanly
    sub2 = adata[adata.obs["sample"].isin(["S_0", "S_1", "S_2", "S_3"])].copy()
    sub2.obs["sample"] = sub2.obs["sample"].cat.remove_unused_categories()
    sub2.obs["lane"] = sub2.obs["sample"].map({"S_0": "L0", "S_1": "L0", "S_2": "L1", "S_3": "L1"}).astype(str)
    lanes = synthetic_multidonor_citeseq["lanes"]
    lane_amb = estimate_adt_ambient_per_sample(
        {"L0": lanes["S_0"], "L1": lanes["S_2"]},
        adt_features=prots,
        index_key="lane",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        sub2,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    m_lane = HDProVI(
        sub2,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=lane_amb,
        isotype_names=iso,
        n_latent=4,
        n_latent_u=4,
    )
    m_lane.train(max_epochs=2, accelerator="cpu", batch_size=64)
    save_dir = tmp_path / "lane_model"
    m_lane.save(save_dir, overwrite=True)
    subset_s0 = sub2[sub2.obs["sample"] == "S_0"].copy()
    loaded_sub = HDProVI.load(save_dir, adata=subset_s0)
    assert np.isfinite(loaded_sub.get_latent_representation(subset_s0)).all()

    # Multi-row AmbientProfile without index_key is rejected by HDProVI
    multi_no_key = AmbientProfile(
        feature_names=prots,
        profile=np.full((2, len(prots)), 1.0 / len(prots)),
        log1p_mean=np.zeros((2, len(prots))),
        log1p_sd=np.ones((2, len(prots))),
        dsb_log_mean=np.zeros((2, len(prots))),
        dsb_log_sd=np.ones((2, len(prots))),
        n_cell_free=100,
        index=("a", "b"),
        index_key=None,
    )
    sub2_fresh = sub2.copy()
    sub2_fresh.uns.pop("_scvi_uuid", None)
    HDProVI.setup_anndata(
        sub2_fresh,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    with pytest.raises(AmbientProfileError, match="index_key"):
        HDProVI(
            sub2_fresh,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=multi_no_key,
            isotype_names=iso,
            n_latent=4,
            n_latent_u=4,
        )
