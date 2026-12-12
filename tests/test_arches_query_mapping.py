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
