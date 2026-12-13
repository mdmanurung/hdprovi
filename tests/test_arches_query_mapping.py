"""Phase 6 tests for surgical ArchesMixin query-to-reference mapping (CITE-seq, partial-panel, RNA-only, MuData)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
import torch
from anndata import AnnData

from hdprovi import AmbientProfileError, HDProVI, estimate_adt_ambient_per_sample


def _fit_reference_model(
    fixture: dict, *, u_encoder_mode: Literal["sample_conditioned", "sample_blind"] = "sample_conditioned"
):
    adata = fixture["adata"].copy()
    lanes = fixture["lanes"]
    adt_features = fixture["adt_features"]
    isotype_names = fixture["isotype_names"]

    # Reference uses 6 samples (S_0..S_5); hold out S_6, S_7 as unseen query donors!
    ref_samples = [f"S_{i}" for i in range(6)]
    query_samples = ["S_6", "S_7"]

    ref_adata = adata[adata.obs["sample"].isin(ref_samples)].copy()
    ref_adata.obs["sample"] = ref_adata.obs["sample"].cat.remove_unused_categories()
    query_adata = adata[adata.obs["sample"].isin(query_samples)].copy()
    query_adata.obs["sample"] = query_adata.obs["sample"].cat.remove_unused_categories()

    ref_ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in ref_samples},
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
    )
    query_ambient = estimate_adt_ambient_per_sample(
        {sid: lanes[sid] for sid in query_samples},
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
    )

    HDProVI.setup_anndata(
        ref_adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    ref_model = HDProVI(
        ref_adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ref_ambient,
        isotype_names=isotype_names,
        u_encoder_mode=u_encoder_mode,
        n_latent=6,
        n_latent_u=6,
        n_latent_sample=4,
    )
    ref_model.train(max_epochs=4, accelerator="cpu", batch_size=64)
    return ref_model, ref_adata, query_adata, query_ambient


def test_arches_citeseq_query_preserves_reference_weights_and_both_sample_tables(
    synthetic_multidonor_citeseq, tmp_path
):
    """Surgical query mapping freezes ref weights & [:S_ref] rows of BOTH sample tables bit-identically."""
    ref_model, _, query_adata, query_ambient = _fit_reference_model(
        synthetic_multidonor_citeseq, u_encoder_mode="sample_conditioned"
    )
    n_ref = len(ref_model.sample_order)
    assert n_ref == 6

    # Snapshot reference backbone weights and [:n_ref] rows of BOTH sample embedding tables
    ref_qu_embed = ref_model.module.qu.sample_embed.weight.detach().clone()
    ref_qz_embed = ref_model.module.qz.embedding.weight.detach().clone()
    ref_decoder_w = next(ref_model.module.decoder.parameters()).detach().clone()

    # Scramble query gene order, drop 2 genes, add 2 extra genes, and drop 3 proteins (partial panel!)
    rng = np.random.default_rng(0)
    keep_genes = list(query_adata.var_names[:-2])
    rng.shuffle(keep_genes)
    scrambled_q = query_adata[:, keep_genes].copy()
    extra_x = np.zeros((scrambled_q.n_obs, 2), dtype=np.float32)
    q_partial = AnnData(
        X=np.hstack([scrambled_q.layers["counts"], extra_x]),
        obs=scrambled_q.obs.copy(),
        var=scrambled_q.var.reindex(keep_genes + ["EXTRA_G1", "EXTRA_G2"]),
    )
    q_partial.layers["counts"] = q_partial.X.copy()
    partial_prots = list(query_adata.obsm["protein"].columns[:6])  # partial panel, no isotypes!
    q_partial.obsm["protein"] = query_adata.obsm["protein"][partial_prots].copy()

    # Prepare query against reference model
    prepared = HDProVI.prepare_query_anndata(q_partial, ref_model)
    assert list(prepared.var_names) == list(ref_model.adata.var_names)
    assert list(prepared.obsm["protein"].columns) == list(
        ref_model.adata_manager.get_state_registry("proteins").column_names
    )
    assert prepared.uns["_hdprovi_query_measured_proteins"] == partial_prots

    # Missing ambient_profile for CITE-seq query fails closed
    with pytest.raises(AmbientProfileError, match="ambient_profile"):
        HDProVI.load_query_data(prepared, ref_model)

    # Map query from saved checkpoint path on disk
    ref_dir = tmp_path / "ref_v2"
    ref_model.save(ref_dir, overwrite=True)
    q_model = HDProVI.load_query_data(prepared, ref_dir, ambient_profile=query_ambient)
    assert q_model.module.qz.embedding.weight.shape[0] == n_ref + 2
    assert q_model.module.qu.sample_embed.weight.shape[0] == n_ref + 2

    q_qu_new_before = q_model.module.qu.sample_embed.weight.detach()[n_ref:].clone()
    q_qz_new_before = q_model.module.qz.embedding.weight.detach()[n_ref:].clone()

    q_model.train(max_epochs=6, accelerator="cpu", batch_size=32, lr=1e-2)

    # Reference weights & [:n_ref] rows of BOTH sample tables are BIT-IDENTICAL
    torch.testing.assert_close(q_model.module.qu.sample_embed.weight.detach()[:n_ref], ref_qu_embed, rtol=0.0, atol=0.0)
    torch.testing.assert_close(q_model.module.qz.embedding.weight.detach()[:n_ref], ref_qz_embed, rtol=0.0, atol=0.0)
    torch.testing.assert_close(next(q_model.module.decoder.parameters()).detach(), ref_decoder_w, rtol=0.0, atol=0.0)

    # New query sample rows [n_ref:] ACTUALLY UPDATED during training!
    assert not torch.allclose(q_model.module.qu.sample_embed.weight.detach()[n_ref:], q_qu_new_before)
    assert not torch.allclose(q_model.module.qz.embedding.weight.detach()[n_ref:], q_qz_new_before)

    # Finite latent u, finite imputed unmeasured native proteins, and OOD diagnostics
    u_q = q_model.get_latent_representation(prepared, give_z=False)
    assert np.isfinite(u_q).all()
    decomp_imp = q_model.get_protein_noise_decomposition(prepared, n_samples=3, mask_unmeasured=False)
    assert np.isfinite(decomp_imp["native"].to_numpy()).all()
    ood = q_model.get_query_ood_diagnostics(prepared)
    assert {"knn_distance_to_ref", "ref_threshold", "is_ood"} <= set(ood.columns)
    assert np.isfinite(ood["knn_distance_to_ref"].to_numpy()).all()


def test_arches_rna_only_query_needs_no_ambient_profile_and_imputes_proteins(synthetic_multidonor_citeseq):
    """RNA-only query maps into ambient_isotype reference without ambient_profile and imputes native protein."""
    ref_model, _, query_adata, _ = _fit_reference_model(synthetic_multidonor_citeseq)
    rna_only_q = AnnData(
        X=query_adata.X.copy(),
        obs=query_adata.obs.copy(),
        var=query_adata.var.copy(),
    )
    rna_only_q.layers["counts"] = query_adata.layers["counts"].copy()

    prepared = HDProVI.prepare_query_anndata(rna_only_q, ref_model)
    assert prepared.uns["_hdprovi_query_measured_proteins"] == []

    # RNA-only query requires NO ambient_profile!
    q_model = HDProVI.load_query_data(prepared, ref_model)
    assert q_model.sample_noise_modes_["S_6"] == "rna_only"
    assert q_model.sample_noise_modes_["S_7"] == "rna_only"

    q_model.train(max_epochs=4, accelerator="cpu", batch_size=32)

    u_q = q_model.get_latent_representation(prepared, give_z=False)
    assert np.isfinite(u_q).all()
    decomp_masked = q_model.get_protein_noise_decomposition(prepared, n_samples=3, mask_unmeasured=True)
    assert decomp_masked["native"].isna().all().all()
    decomp_imputed = q_model.get_protein_noise_decomposition(prepared, n_samples=3, mask_unmeasured=False)
    assert np.isfinite(decomp_imputed["native"].to_numpy()).all()

    ood = q_model.get_query_ood_diagnostics(prepared)
    assert len(ood) == prepared.n_obs


def test_arches_prepare_query_mudata(synthetic_mixed_panel_mudata):
    """prepare_query_mudata aligns genes and creates zero-filled prot modality for RNA-only MuData."""
    import mudata as md

    mdata = synthetic_mixed_panel_mudata["mdata"]
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    ref_model = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref_model.train(max_epochs=2, accelerator="cpu", batch_size=64)

    # Build an RNA-only query MuData (no 'prot' modality at all!)
    q_rna = mdata.mod["rna"][:30].copy()
    q_rna.obs["sample"] = "Q_RNA_ONLY"
    q_md = md.MuData({"rna": q_rna})

    prepared_md = HDProVI.prepare_query_mudata(q_md, ref_model)
    assert "prot" in prepared_md.mod
    assert prepared_md.mod["prot"].n_vars == mdata.mod["prot"].n_vars
    assert prepared_md.uns["_hdprovi_query_measured_proteins"] == []

    q_model = HDProVI.load_query_data(prepared_md, ref_model)
    q_model.train(max_epochs=2, accelerator="cpu", batch_size=16)
    assert np.isfinite(q_model.get_latent_representation(prepared_md, give_z=False)).all()


def test_audit_regressions_arches_save_reload_vamp_pz_scale_and_mudata(synthetic_multidonor_citeseq, tmp_path):
    """Regressions for Batch 5 Arches findings: query save/reload, u_prior_scales & pz_scale frozen, Vamp preserved, caller obs unmutated."""
    import mudata as md
    import pandas as pd

    from hdprovi import AmbientProfile, estimate_adt_ambient_per_sample

    adata = synthetic_multidonor_citeseq["adata"].copy()
    lanes = synthetic_multidonor_citeseq["lanes"]
    prots = list(synthetic_multidonor_citeseq["adt_features"])
    iso = list(synthetic_multidonor_citeseq["isotype_names"])
    ref_samples = [f"S_{i}" for i in range(6)]
    query_samples = ["S_6", "S_7"]

    ref_ad = adata[adata.obs["sample"].isin(ref_samples)].copy()
    ref_ad.obs["sample"] = ref_ad.obs["sample"].cat.remove_unused_categories()
    q_ad = adata[adata.obs["sample"].isin(query_samples)].copy()
    q_ad.obs["sample"] = q_ad.obs["sample"].cat.remove_unused_categories()

    ref_amb = estimate_adt_ambient_per_sample(
        {s: lanes[s] for s in ref_samples}, adt_features=prots, index_key="sample", method="umi_window"
    )
    q_amb = estimate_adt_ambient_per_sample(
        {s: lanes[s] for s in query_samples}, adt_features=prots, index_key="sample", method="umi_window"
    )

    # 1. Frozen u_prior_scales & pz_scale + query save/load round-trip + disk ref log_scale + get_local_sample_distances
    HDProVI.setup_anndata(
        ref_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_m = HDProVI(
        ref_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ref_amb,
        isotype_names=iso,
        learn_z_u_prior_scale=True,
        n_latent=4,
        n_latent_u=4,
        n_latent_sample=4,
    )
    ref_m.train(max_epochs=2, accelerator="cpu", batch_size=64)
    ref_dir = tmp_path / "ref_saved"
    ref_m.save(ref_dir, overwrite=True)

    u_scales_before = ref_m.module.u_prior_scales.detach().clone()
    pz_scale_before = ref_m.module.pz_scale.detach().clone()
    ref_log_scales_before = ref_m.module.sample_ambient_log_scale.detach().cpu().numpy().copy()

    prepared = HDProVI.prepare_query_anndata(q_ad, ref_dir)
    orig_sample_dtype = prepared.obs["sample"].copy()

    # Colliding sample IDs rejected
    collide = prepared.copy()
    collide.obs["sample"] = "S_0"
    with pytest.raises(ValueError, match="collide"):
        HDProVI.load_query_data(collide, ref_dir, ambient_profile=q_amb)

    # Load from disk checkpoint -> preserves ref sample_ambient_log_scale & does NOT mutate prepared.obs
    q_m = HDProVI.load_query_data(prepared, ref_dir, ambient_profile=q_amb)
    # scvi-tools unfrozen=True unfreezes all backbone parameters cleanly
    q_unfrozen = HDProVI.load_query_data(prepared, ref_dir, ambient_profile=q_amb, unfrozen=True)
    assert all(p.requires_grad for p in q_unfrozen.module.decoder.parameters())
    pd.testing.assert_series_equal(prepared.obs["sample"], orig_sample_dtype)
    np.testing.assert_allclose(
        q_m.module.sample_ambient_log_scale.detach().cpu().numpy()[: len(ref_samples)],
        ref_log_scales_before,
        rtol=1e-5,
        atol=1e-5,
    )
    q_m.train(max_epochs=3, accelerator="cpu", batch_size=32, lr=1e-2)

    # u_prior_scales and pz_scale remain bit-identical after query training
    torch.testing.assert_close(q_m.module.u_prior_scales.detach(), u_scales_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(q_m.module.pz_scale.detach(), pz_scale_before, rtol=0.0, atol=0.0)

    # get_local_sample_distances works on trained query model without untrained-target failure
    dists = q_m.get_local_sample_distances(q_m.adata, indices=np.arange(10), keep_cell=True)
    assert np.isfinite(dists.values).all()

    # Save and reload trained ambient_isotype query model cleanly (no ambient_profile shape mismatch)
    q_dir = tmp_path / "query_saved"
    q_m.save(q_dir, overwrite=True)
    reloaded = HDProVI.load(q_dir, adata=q_m.adata)
    assert getattr(reloaded, "_is_query_model", False) is True
    assert getattr(reloaded, "_n_ref_samples", 0) == len(ref_samples)
    np.testing.assert_allclose(
        reloaded.get_latent_representation(q_m.adata, give_z=False),
        q_m.get_latent_representation(q_m.adata, give_z=False),
        rtol=1e-5,
        atol=1e-5,
    )

    # 2. Data-initialized Vamp reference preserves u_vamp_pseudo bit-identically across query_model.train()
    ref_vamp_ad = ref_ad.copy()
    HDProVI.setup_anndata(
        ref_vamp_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_vamp = HDProVI(
        ref_vamp_ad,
        sample_key="sample",
        protein_noise_model="totalvi",
        u_prior="vamp",
        u_prior_mixture_k=6,
        init_prior_from_data=True,
        freeze_prior_after_init=True,
        n_latent=4,
        n_latent_u=4,
    )
    ref_vamp.train(max_epochs=2, accelerator="cpu", batch_size=64)
    vamp_before = ref_vamp.module.u_vamp_pseudo.detach().clone()
    q_vamp = HDProVI.load_query_data(HDProVI.prepare_query_anndata(q_ad, ref_vamp), ref_vamp)
    q_vamp.train(max_epochs=2, accelerator="cpu", batch_size=32)
    torch.testing.assert_close(q_vamp.module.u_vamp_pseudo.detach(), vamp_before, rtol=0.0, atol=0.0)

    # 3. In-memory batch-dict reference preserves per-batch ambient composition (not zeros)
    b_amb = {
        str(b): AmbientProfile(
            feature_names=prots,
            profile=np.full(len(prots), 1.0 / len(prots)),
            log1p_mean=np.zeros(len(prots)),
            log1p_sd=np.ones(len(prots)),
            dsb_log_mean=np.zeros(len(prots)),
            dsb_log_sd=np.ones(len(prots)),
            n_cell_free=100,
        )
        for b in ref_ad.obs["batch"].cat.categories
    }
    ref_bd_ad = ref_ad.copy()
    HDProVI.setup_anndata(
        ref_bd_ad, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_bd = HDProVI(
        ref_bd_ad,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=b_amb,
        isotype_names=iso,
        n_latent=4,
        n_latent_u=4,
    )
    ref_bd.train(max_epochs=1, accelerator="cpu", batch_size=64)
    q_bd = HDProVI.load_query_data(HDProVI.prepare_query_anndata(q_ad, ref_bd), ref_bd, ambient_profile=q_amb)
    assert np.all(q_bd.module.sample_ambient_rates.detach().cpu().numpy()[: len(ref_samples)].sum(axis=1) > 0.99)

    # 4. prepare_query_mudata preserves top-level mdata.obs and works with top-level sample_key
    rna_mod = AnnData(X=ref_ad.layers["counts"].copy(), obs=pd.DataFrame(index=ref_ad.obs_names), var=ref_ad.var.copy())
    prot_mod = AnnData(
        X=ref_ad.obsm["protein"].to_numpy(dtype=np.float32),
        obs=pd.DataFrame(index=ref_ad.obs_names),
        var=pd.DataFrame(index=ref_ad.obsm["protein"].columns),
    )
    ref_md = md.MuData({"rna": rna_mod, "prot": prot_mod})
    ref_md.obs["sample"] = ref_ad.obs["sample"].copy()
    ref_md.obs["batch"] = ref_ad.obs["batch"].copy()
    HDProVI.setup_mudata(
        ref_md, sample_key="sample", batch_key="batch", modalities={"rna_layer": "rna", "protein_layer": "prot"}
    )
    ref_md_m = HDProVI(ref_md, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    ref_md_m.train(max_epochs=1, accelerator="cpu", batch_size=64)

    q_md = md.MuData(
        {"rna": AnnData(X=q_ad.layers["counts"].copy(), obs=pd.DataFrame(index=q_ad.obs_names), var=q_ad.var.copy())}
    )
    q_md.obs["sample"] = q_ad.obs["sample"].copy()
    q_md.obs["batch"] = q_ad.obs["batch"].copy()
    q_md.uns["custom_note"] = "keep_me"
    prep_md = HDProVI.prepare_query_mudata(q_md, ref_md_m)
    assert "sample" in prep_md.obs.columns
    assert prep_md.uns["custom_note"] == "keep_me"
    q_md_m = HDProVI.load_query_data(prep_md, ref_md_m)
    q_md_m.train(max_epochs=1, accelerator="cpu", batch_size=32)
    assert np.isfinite(q_md_m.get_latent_representation(q_md_m.adata, give_z=False)).all()
