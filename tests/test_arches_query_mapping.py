"""Phase 6 tests for surgical ArchesMixin query-to-reference mapping (CITE-seq, partial-panel, RNA-only, MuData)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
import torch
from anndata import AnnData
from lightning.pytorch.callbacks import Callback

from hdprovi import AmbientProfile, AmbientProfileError, HDProVI, estimate_adt_ambient_per_sample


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
    decomp_imp = q_model.get_protein_noise_decomposition(prepared, n_draws=3, impute_unmeasured=True)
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
    decomp_masked = q_model.get_protein_noise_decomposition(prepared, n_draws=3, impute_unmeasured=False)
    assert decomp_masked["native"].isna().all().all()
    decomp_imputed = q_model.get_protein_noise_decomposition(prepared, n_draws=3, impute_unmeasured=True)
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
    assert np.isfinite(dists["cell"].values).all()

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


def test_ood_compares_with_the_reference_after_path_mapping_and_reload(synthetic_multidonor_citeseq, tmp_path):
    """A saved-folder reference and a reloaded query model give the scores of the in-memory reference."""
    ref_model, _, query_adata, _ = _fit_reference_model(synthetic_multidonor_citeseq)
    rna_only_q = AnnData(X=query_adata.X.copy(), obs=query_adata.obs.copy(), var=query_adata.var.copy())
    rna_only_q.layers["counts"] = query_adata.layers["counts"].copy()
    prepared = HDProVI.prepare_query_anndata(rna_only_q, ref_model)
    ref_dir = tmp_path / "ref"
    ref_model.save(ref_dir, overwrite=True)

    def mapped(reference):
        query_model = HDProVI.load_query_data(prepared, reference)
        query_model.train(max_epochs=1, accelerator="cpu", batch_size=32)
        return query_model

    from_instance = mapped(ref_model).get_query_ood_diagnostics(prepared)
    q_model = mapped(ref_dir)
    from_path = q_model.get_query_ood_diagnostics(prepared)
    np.testing.assert_allclose(from_path["ref_threshold"], from_instance["ref_threshold"], rtol=1e-5)

    q_dir = tmp_path / "query"
    q_model.save(q_dir, overwrite=True)
    reloaded = HDProVI.load(q_dir, adata=prepared).get_query_ood_diagnostics(prepared)
    np.testing.assert_allclose(reloaded["ref_threshold"], from_path["ref_threshold"], rtol=1e-5)

    (ref_dir / "ref_u_posterior.npy").unlink()  # a folder saved before the reference u was stored
    with pytest.raises(ValueError, match="reference"):
        mapped(ref_dir).get_query_ood_diagnostics(prepared)


def test_stored_reference_u_is_never_stale_or_rebuilt_from_a_subset(synthetic_multidonor_citeseq, tmp_path):
    """Training refreshes it, an instance uses it, a subset cannot recreate it, conversion drops a stale file."""
    ref_model, ref_adata, _, _ = _fit_reference_model(synthetic_multidonor_citeseq)
    subset = ref_adata[::4].copy()
    ref_dir = tmp_path / "ref"
    ref_model.save(ref_dir, overwrite=True)
    stored = np.load(ref_dir / "ref_u_posterior.npy")

    # training after a load changes u, so the saved array must change with it
    trained = HDProVI.load(ref_dir, adata=ref_adata.copy())
    trained.train(max_epochs=1, accelerator="cpu", batch_size=64)
    trained.save(tmp_path / "retrained", overwrite=True)
    np.testing.assert_allclose(
        np.load(tmp_path / "retrained" / "ref_u_posterior.npy"),
        trained.get_latent_representation(trained.adata, give_z=False),
        rtol=1e-5,
    )

    # an instance loaded on a subset still carries the stored u
    on_subset = HDProVI.load(ref_dir, adata=subset.copy())
    on_subset.save(tmp_path / "from_subset", overwrite=True)
    np.testing.assert_array_equal(np.load(tmp_path / "from_subset" / "ref_u_posterior.npy"), stored)

    # a folder without the file: training data rebuilds it, a subset does not
    (ref_dir / "ref_u_posterior.npy").unlink()
    HDProVI.load(ref_dir, adata=subset.copy()).save(tmp_path / "old_subset", overwrite=True)
    assert not (tmp_path / "old_subset" / "ref_u_posterior.npy").exists()
    HDProVI.load(ref_dir, adata=ref_adata.copy()).save(tmp_path / "old_full", overwrite=True)
    np.testing.assert_allclose(np.load(tmp_path / "old_full" / "ref_u_posterior.npy"), stored, rtol=1e-5)

    # conversion into a used folder leaves no other model's array behind
    out = tmp_path / "converted"
    out.mkdir()
    np.save(out / "ref_u_posterior.npy", np.zeros((3, 6), dtype=np.float32))
    HDProVI.convert_legacy_save(ref_dir, out, overwrite=True)
    assert not (out / "ref_u_posterior.npy").exists()


def test_batch_indexed_reference_keeps_each_samples_ambient_rates_from_a_saved_folder(
    synthetic_multidonor_citeseq, tmp_path
):
    """A saved-folder reference with one profile per batch gives the rates of the in-memory reference."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    ref_adata = adata[adata.obs["sample"].isin([f"S_{i}" for i in range(6)])].copy()
    query = adata[adata.obs["sample"].isin(["S_6", "S_7"])].copy()
    for part in (ref_adata, query):
        part.obs["sample"] = part.obs["sample"].cat.remove_unused_categories()
    ref_adata.obs["batch"] = ref_adata.obs["batch"].cat.remove_unused_categories()
    proteins = list(ref_adata.obsm["protein"].columns)
    profiles = {}
    for i, batch in enumerate(ref_adata.obs["batch"].cat.categories):
        p = np.random.default_rng(i).dirichlet(np.ones(len(proteins)))
        profiles[str(batch)] = AmbientProfile(proteins, p, p, p, p, p, 100)
    assert len(profiles) > 1

    HDProVI.setup_anndata(
        ref_adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    ref_model = HDProVI(
        ref_adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=profiles,
        isotype_names=synthetic_multidonor_citeseq["isotype_names"],
        n_latent=6,
        n_latent_u=6,
    )
    ref_model.train(max_epochs=1, accelerator="cpu", batch_size=64)
    ref_dir = tmp_path / "ref"
    ref_model.save(ref_dir, overwrite=True)

    rna_only = AnnData(X=query.layers["counts"].copy(), obs=query.obs.copy(), var=query.var.copy())
    rna_only.layers["counts"] = rna_only.X.copy()
    prepared = HDProVI.prepare_query_anndata(rna_only, ref_model)
    from_instance = HDProVI.load_query_data(prepared, ref_model).module.sample_ambient_rates[:6]
    from_path = HDProVI.load_query_data(prepared, ref_dir).module.sample_ambient_rates[:6]
    torch.testing.assert_close(from_path, from_instance)
    # an instance loaded on one sample's cells still knows the other samples' batches
    one_sample = ref_adata[ref_adata.obs["sample"] == "S_0"].copy()
    on_subset = HDProVI.load(ref_dir, adata=one_sample)
    torch.testing.assert_close(
        HDProVI.load_query_data(prepared, on_subset).module.sample_ambient_rates[:6], from_instance
    )

    # a folder without the sample-to-batch record cannot be mapped by path
    payload = torch.load(ref_dir / "model.pt", map_location="cpu", weights_only=False)
    del payload["attr_dict"]["sample_modal_batch_"]
    torch.save(payload, ref_dir / "model.pt")
    with pytest.raises(AmbientProfileError, match="loaded model"):
        HDProVI.load_query_data(prepared, ref_dir)


def test_saved_reference_edge_cases(synthetic_multidonor_citeseq, tmp_path):
    """One batch per sample, one batch in all, an encoder override, a checkpoint mid-training, a query as reference."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    ref = adata[adata.obs["sample"].isin([f"S_{i}" for i in range(6)])].copy()
    query = adata[adata.obs["sample"].isin(["S_6", "S_7"])].copy()
    for part in (ref, query):
        part.obs["sample"] = part.obs["sample"].cat.remove_unused_categories()
    proteins = list(ref.obsm["protein"].columns)
    rna_only = AnnData(X=query.layers["counts"].copy(), obs=query.obs.copy(), var=query.var.copy())
    rna_only.layers["counts"] = rna_only.X.copy()

    def fit(batch_of_sample):
        part = ref.copy()
        part.obs["batch"] = part.obs["sample"].astype(str).map(batch_of_sample).astype("category")
        profiles = {}
        for i, batch in enumerate(part.obs["batch"].cat.categories):
            p = np.random.default_rng(i).dirichlet(np.ones(len(proteins)))
            profiles[batch] = AmbientProfile(proteins, p, p, p, p, p, 100)
        HDProVI.setup_anndata(
            part, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
        )
        model = HDProVI(
            part,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=profiles,
            isotype_names=synthetic_multidonor_citeseq["isotype_names"],
            n_latent=6,
            n_latent_u=6,
        )
        model.train(max_epochs=1, accelerator="cpu", batch_size=64)
        return model

    def rates(reference, prepared):
        return HDProVI.load_query_data(prepared, reference).module.sample_ambient_rates[:6]

    # as many batches as samples, in reverse order: rows must not be read as one per sample
    crossed = fit({f"S_{i}": f"B_{5 - i}" for i in range(6)})
    prepared = HDProVI.prepare_query_anndata(rna_only, crossed)
    crossed.save(tmp_path / "crossed", overwrite=True)
    torch.testing.assert_close(rates(tmp_path / "crossed", prepared), rates(crossed, prepared))

    # one batch: there is nothing to choose, so a folder without the sample record still maps
    single = fit({f"S_{i}": "B_0" for i in range(6)})
    prepared = HDProVI.prepare_query_anndata(rna_only, single)
    single.save(tmp_path / "single", overwrite=True)
    payload = torch.load(tmp_path / "single" / "model.pt", map_location="cpu", weights_only=False)
    del payload["attr_dict"]["sample_modal_batch_"]
    torch.save(payload, tmp_path / "single" / "model.pt")
    torch.testing.assert_close(rates(tmp_path / "single", prepared), rates(single, prepared))

    # a different u encoder makes the stored u wrong
    crossed_dir = tmp_path / "crossed"
    other = HDProVI.load(
        crossed_dir, adata=crossed.adata, u_encoder_mode_override="sample_blind", allow_semantic_override=True
    )
    assert getattr(other, "_ref_u_posterior_loc", None) is None

    # a folder written while training continues holds no old u
    resumed = HDProVI.load(crossed_dir, adata=crossed.adata.copy())
    seen = []

    class SaveMidway(Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            resumed.save(tmp_path / f"mid{len(seen)}", overwrite=True)
            seen.append(tmp_path / f"mid{len(seen)}" / "ref_u_posterior.npy")

    resumed.train(max_epochs=1, accelerator="cpu", batch_size=64, callbacks=[SaveMidway()])
    assert seen and not seen[0].exists()

    # a query model without stored reference u cannot pass its own cells on as the reference
    prepared = HDProVI.prepare_query_anndata(rna_only, crossed)
    first = HDProVI.load_query_data(prepared, crossed)
    first.train(max_epochs=1, accelerator="cpu", batch_size=32)
    first.save(tmp_path / "first", overwrite=True)
    (tmp_path / "first" / "ref_u_posterior.npy").unlink()
    old_query = HDProVI.load(tmp_path / "first", adata=prepared)
    more = rna_only.copy()
    more.obs["sample"] = more.obs["sample"].astype(str).map({"S_6": "T_6", "S_7": "T_7"}).astype("category")
    second = HDProVI.load_query_data(HDProVI.prepare_query_anndata(more, old_query), old_query)
    assert second._ref_u_posterior_loc is None


def test_query_mapping_across_ambient_indexings_and_interrupted_training(synthetic_multidonor_citeseq, tmp_path):
    """Pooled and lane-indexed profiles, a failed fit, training reference rows, and save() leaving the RNG alone."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    ref = adata[adata.obs["sample"].isin([f"S_{i}" for i in range(6)])].copy()
    query = adata[adata.obs["sample"].isin(["S_6", "S_7"])].copy()
    for part in (ref, query):
        part.obs["sample"] = part.obs["sample"].cat.remove_unused_categories()
    ref.obs["batch"] = ref.obs["sample"].astype(str).map(lambda s: "B_0" if s < "S_3" else "B_1").astype("category")
    ref.obs["lane"] = ref.obs["sample"].astype(str).map(lambda s: f"L_{int(s[-1]) % 3}").astype("category")
    proteins = list(ref.obsm["protein"].columns)
    rna_only = AnnData(X=query.layers["counts"].copy(), obs=query.obs.copy(), var=query.var.copy())
    rna_only.layers["counts"] = rna_only.X.copy()
    p = np.random.default_rng(0).dirichlet(np.ones(len(proteins)))
    pooled = AmbientProfile(proteins, p, p, p, p, p, 100)
    lanes = np.stack([np.random.default_rng(i).dirichlet(np.ones(len(proteins))) for i in range(3)])
    by_lane = AmbientProfile(
        proteins,
        lanes,
        lanes,
        lanes,
        lanes,
        lanes,
        300,
        droplet_counts=lanes * np.array([[1e3], [1e4], [1e5]]),
        index=("L_0", "L_1", "L_2"),
        index_key="lane",
        n_empty_droplets={"L_0": 100, "L_1": 100, "L_2": 100},
    )

    def fit(profile):
        part = ref.copy()
        HDProVI.setup_anndata(
            part, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
        )
        model = HDProVI(
            part,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=profile,
            isotype_names=synthetic_multidonor_citeseq["isotype_names"],
            n_latent=6,
            n_latent_u=6,
        )
        model.train(max_epochs=1, accelerator="cpu", batch_size=64)
        return model

    for name, profile in (("pooled", pooled), ("lane", by_lane)):
        model = fit(profile)
        model.save(tmp_path / name, overwrite=True)
        prepared = HDProVI.prepare_query_anndata(rna_only, model)
        from_instance = HDProVI.load_query_data(prepared, model).module
        from_path = HDProVI.load_query_data(prepared, tmp_path / name).module
        torch.testing.assert_close(from_path.sample_ambient_rates[:6], from_instance.sample_ambient_rates[:6])
        torch.testing.assert_close(from_path.sample_ambient_log_scale[:6], from_instance.sample_ambient_log_scale[:6])

    # save() must not move the global random stream
    torch.manual_seed(1)
    without = torch.rand(3)
    torch.manual_seed(1)
    model.save(tmp_path / "rng", overwrite=True)
    torch.testing.assert_close(torch.rand(3), without)

    # a fit that fails on a subset leaves that subset unable to stand in for the reference
    (tmp_path / "pooled" / "ref_u_posterior.npy").unlink()
    on_subset = HDProVI.load(tmp_path / "pooled", adata=fit(pooled).adata[::4].copy())
    assert on_subset._ref_u_posterior_loc is None
    with pytest.raises(TypeError):
        on_subset.train(max_epochs=1, accelerator="cpu", not_an_argument=1)
    assert on_subset._ref_u_posterior_loc is None

    # training the reference rows makes a query model's stored reference u stale
    model = fit(pooled)
    prepared = HDProVI.prepare_query_anndata(rna_only, model)
    query_model = HDProVI.load_query_data(prepared, model, freeze_reference_samples=False)
    query_model.train(max_epochs=1, accelerator="cpu", batch_size=32)
    assert query_model._ref_u_posterior_loc is None


# ---------------------------------------------------------------------------
# One reference record: a model, its saved folder and a reload give the same thing
# ---------------------------------------------------------------------------

_REF_SAMPLES = [f"S_{i}" for i in range(6)]


def _split(fixture: dict) -> tuple[AnnData, AnnData]:
    """Reference cells (S_0..S_5, batches B_0 = S_0..S_2 and B_1 = S_3..S_5) and an RNA-only query (S_6, S_7)."""
    adata = fixture["adata"]
    ref = adata[adata.obs["sample"].isin(_REF_SAMPLES)].copy()
    query = adata[adata.obs["sample"].isin(["S_6", "S_7"])].copy()
    for part in (ref, query):
        part.obs["sample"] = part.obs["sample"].cat.remove_unused_categories()
    ref.obs["batch"] = ref.obs["sample"].astype(str).map(lambda s: "B_0" if s < "S_3" else "B_1").astype("category")
    ref.obs["lane"] = ref.obs["sample"].astype(str).map(lambda s: f"L_{int(s[-1]) // 2}").astype("category")
    rna_only = AnnData(X=query.layers["counts"].copy(), obs=query.obs.copy(), var=query.var.copy())
    rna_only.layers["counts"] = rna_only.X.copy()
    return ref, rna_only


def _profile(proteins, seed: int, **kwargs) -> AmbientProfile:
    p = np.random.default_rng(seed).dirichlet(np.ones(len(proteins)))
    return AmbientProfile(proteins, p, p, p, p, p, 100, droplet_counts=p * 2e4, **kwargs)


def _fit(fixture: dict, adata: AnnData, profile, **kwargs) -> HDProVI:
    adata = adata.copy()
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    if profile is not None:
        kwargs.update(
            protein_noise_model="ambient_isotype",
            ambient_profile=profile,
            isotype_names=fixture["isotype_names"],
        )
    model = HDProVI(adata, sample_key="sample", n_latent=6, n_latent_u=6, **kwargs)
    model.train(max_epochs=1, accelerator="cpu", batch_size=64)
    return model


def _per_batch(adata: AnnData) -> dict:
    proteins = list(adata.obsm["protein"].columns)
    return {"B_0": _profile(proteins, 0), "B_1": _profile(proteins, 1)}


def _lane_indexed(adata: AnnData) -> AmbientProfile:
    proteins = list(adata.obsm["protein"].columns)
    p = np.stack([np.random.default_rng(i).dirichlet(np.ones(len(proteins))) for i in range(3)])
    return AmbientProfile(
        proteins,
        p,
        p,
        p,
        p,
        p,
        300,
        droplet_counts=p * np.array([[1e3], [1e4], [1e5]]),
        index=("L_0", "L_1", "L_2"),
        index_key="lane",
        n_empty_droplets={"L_0": 100, "L_1": 100, "L_2": 100},
    )


def _strip_to_old_format(folder) -> None:
    """Make a saved folder look like one written by an early 2.0.0 build: no record of the data beyond the checkpoint."""
    payload = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    for name in ("sample_modal_batch_", "ambient_log_scale_by_sample_", "training_cells_sha256_", "ref_u_unknown_"):
        payload["attr_dict"].pop(name, None)
    torch.save(payload, folder / "model.pt")
    (folder / "ref_u_posterior.npy").unlink(missing_ok=True)


def _ref_u(model: HDProVI):
    return getattr(model, "_ref_u_posterior_loc", None)


def test_save_never_runs_inference_on_the_training_data(synthetic_multidonor_citeseq, tmp_path):
    """save() writes a complete folder after the AnnData changed in place, and leaves random state alone."""
    ref, _ = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    original = model.adata.copy()
    u = model.get_latent_representation(give_z=False)
    del model.adata.layers["counts"]

    np.random.seed(0)
    torch.manual_seed(0)
    expected = np.random.rand(3), torch.rand(3)
    np.random.seed(0)
    torch.manual_seed(0)
    model.save(tmp_path / "m")
    np.testing.assert_array_equal(np.random.rand(3), expected[0])
    torch.testing.assert_close(torch.rand(3), expected[1])

    np.testing.assert_allclose(np.load(tmp_path / "m" / "ref_u_posterior.npy"), u, rtol=1e-5)
    HDProVI.load(tmp_path / "m", adata=original)

    # genes cut in place no longer fit the weights: nothing is written
    model.adata._inplace_subset_var(model.adata.var_names[:-1])
    with pytest.raises(ValueError, match="nothing was saved"):
        model.save(tmp_path / "cut")
    assert not (tmp_path / "cut").exists()


@pytest.mark.parametrize("bad", [{"batch_size": -5}, {"not_an_argument": 1}, {"plan_kwargs": {"bogus": 1}}])
def test_failed_train_leaves_the_model_unchanged(synthetic_multidonor_citeseq, tmp_path, bad):
    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    model.save(tmp_path / "ref")
    loaded = HDProVI.load(tmp_path / "ref", adata=model.adata.copy())
    prepared = HDProVI.prepare_query_anndata(query, model)
    unfrozen = HDProVI.load_query_data(prepared, model, freeze_encoder=False)

    for name, target in (("loaded", loaded), ("query", unfrozen)):
        before = np.array(_ref_u(target))
        weights = {key: value.clone() for key, value in target.module.state_dict().items()}
        with pytest.raises((TypeError, ValueError)):
            target.train(max_epochs=1, accelerator="cpu", **bad)
        for key, value in target.module.state_dict().items():
            torch.testing.assert_close(value, weights[key], msg=key)
        np.testing.assert_array_equal(_ref_u(target), before)
        target.save(tmp_path / name)
        np.testing.assert_array_equal(np.load(tmp_path / name / "ref_u_posterior.npy"), before)


def test_failed_train_does_not_fix_the_vamp_split(synthetic_multidonor_citeseq):
    ref, _ = _split(synthetic_multidonor_citeseq)
    HDProVI.setup_anndata(
        ref, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = HDProVI(
        ref, sample_key="sample", n_latent=6, n_latent_u=6, u_prior="vamp", u_prior_mixture_k=4,
        init_prior_from_data=True,
    )  # fmt: skip
    pseudo = model.module.u_vamp_pseudo.detach().clone()
    with pytest.raises(TypeError):
        model.train(max_epochs=1, accelerator="cpu", not_an_argument=1)
    assert model.vamp_training_indices_sha256_ is None
    torch.testing.assert_close(model.module.u_vamp_pseudo.detach(), pseudo)
    model.train(max_epochs=1, accelerator="cpu", batch_size=64, train_size=0.8)


def test_query_keeps_reference_u_when_the_u_encoder_did_not_change(synthetic_multidonor_citeseq):
    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None, u_encoder_mode="sample_blind")
    prepared = HDProVI.prepare_query_anndata(query, model)
    q_model = HDProVI.load_query_data(prepared, model, freeze_reference_samples=False)
    q_model.train(max_epochs=1, accelerator="cpu", batch_size=32)
    np.testing.assert_array_equal(_ref_u(q_model), _ref_u(model))
    q_model.get_query_ood_diagnostics(prepared)


def test_other_cells_with_the_same_count_are_not_the_reference(synthetic_multidonor_citeseq, tmp_path):
    ref, _ = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    model.save(tmp_path / "ref")
    (tmp_path / "ref" / "ref_u_posterior.npy").unlink()

    reordered = model.adata[::-1].copy()  # the same cells in another order are the reference
    assert _ref_u(HDProVI.load(tmp_path / "ref", adata=reordered)) is not None

    others = model.adata.copy()
    others.obs_names = [f"other_{i}" for i in range(others.n_obs)]
    on_others = HDProVI.load(tmp_path / "ref", adata=others)
    with pytest.raises(ValueError, match="reference"):
        on_others.get_query_ood_diagnostics()
    on_others.save(tmp_path / "again")
    assert not (tmp_path / "again" / "ref_u_posterior.npy").exists()

    # a folder that does not record its cells: only its own saved AnnData can stand in for them
    model.save(tmp_path / "own", save_anndata=True)
    _strip_to_old_format(tmp_path / "own")
    assert _ref_u(HDProVI.load(tmp_path / "own")) is not None
    assert _ref_u(HDProVI.load(tmp_path / "own", adata=others.copy())) is None


@pytest.mark.parametrize("profile_of", [_per_batch, _lane_indexed], ids=["per_batch", "lane"])
def test_model_loaded_on_a_subset_gives_the_same_reference(synthetic_multidonor_citeseq, tmp_path, profile_of):
    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, profile_of(ref))
    model.save(tmp_path / "ref")
    prepared = HDProVI.prepare_query_anndata(query, model)
    subset = model.adata[model.adata.obs["sample"] != "S_0"].copy()
    on_subset = HDProVI.load(tmp_path / "ref", adata=subset)

    want = HDProVI.load_query_data(prepared, model).module
    got = HDProVI.load_query_data(prepared, on_subset).module
    for name in ("sample_ambient_rates", "sample_ambient_log_scale"):
        torch.testing.assert_close(getattr(got, name)[:6], getattr(want, name)[:6])
        torch.testing.assert_close(getattr(on_subset.module, name)[:6], getattr(model.module, name)[:6])


def test_old_per_batch_folder_loaded_on_a_subset_raises_then_recovers(synthetic_multidonor_citeseq, tmp_path):
    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, _per_batch(ref))
    model.save(tmp_path / "old")
    _strip_to_old_format(tmp_path / "old")
    prepared = HDProVI.prepare_query_anndata(query, model)
    want = HDProVI.load_query_data(prepared, model).module.sample_ambient_rates[:6]

    every_sample = model.adata[::2].copy()  # half the cells, every sample: the batch of each is still known
    on_half = HDProVI.load(tmp_path / "old", adata=every_sample)
    torch.testing.assert_close(HDProVI.load_query_data(prepared, on_half).module.sample_ambient_rates[:6], want)

    on_subset = HDProVI.load(tmp_path / "old", adata=model.adata[model.adata.obs["sample"] != "S_3"].copy())
    with pytest.raises(AmbientProfileError, match="S_3"):
        HDProVI.load_query_data(prepared, on_subset)
    on_subset.save(tmp_path / "resaved")
    with pytest.raises(AmbientProfileError, match="S_3"):
        HDProVI.load_query_data(prepared, tmp_path / "resaved")
    recovered = HDProVI.load(tmp_path / "resaved", adata=model.adata.copy())
    torch.testing.assert_close(HDProVI.load_query_data(prepared, recovered).module.sample_ambient_rates[:6], want)


def test_new_sample_rows_do_not_depend_on_how_the_reference_was_obtained(synthetic_multidonor_citeseq, tmp_path):
    from scvi import settings

    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, _per_batch(ref))
    model.save(tmp_path / "ref")
    loaded = HDProVI.load(tmp_path / "ref", adata=model.adata.copy())
    prepared = HDProVI.prepare_query_anndata(query, model)

    states = []
    for reference in (model, loaded, tmp_path / "ref"):
        settings.seed = 0
        states.append(HDProVI.load_query_data(prepared, reference).module.state_dict())
    for other in states[1:]:
        for name, value in states[0].items():
            torch.testing.assert_close(other[name], value, msg=name)


@pytest.mark.parametrize("indexing", ["pooled", "per_batch"])
def test_query_copy_of_a_reference_sample_decodes_like_it(synthetic_multidonor_citeseq, indexing):
    """A batch-indexed reference uses no per-sample ambient scale, so the query gets none either."""
    ref, _ = _split(synthetic_multidonor_citeseq)
    proteins = list(ref.obsm["protein"].columns)
    profile = _profile(proteins, 0) if indexing == "pooled" else _per_batch(ref)
    model = _fit(synthetic_multidonor_citeseq, ref, profile)
    of_s0 = profile if indexing == "pooled" else profile["B_0"]

    def copy_of_s0(name):
        copy = ref[ref.obs["sample"] == "S_0"].copy()
        copy.obs["sample"] = name
        droplets = AmbientProfile(
            proteins,
            np.atleast_2d(of_s0.profile),
            np.atleast_2d(of_s0.log1p_mean),
            np.atleast_2d(of_s0.log1p_sd),
            np.atleast_2d(of_s0.dsb_log_mean),
            np.atleast_2d(of_s0.dsb_log_sd),
            100,
            droplet_counts=np.atleast_2d(of_s0.droplet_counts),
            index=(name,),
            index_key="sample",
            n_empty_droplets={name: 100},
        )
        return HDProVI.prepare_query_anndata(copy, model), droplets

    def ambient(of_model, adata, cells):
        torch.manual_seed(0)
        return of_model.get_protein_noise_decomposition(adata, indices=cells)["ambient"].to_numpy()

    want = ambient(model, model.adata, np.flatnonzero(model.adata.obs["sample"] == "S_0"))
    prepared, droplets = copy_of_s0("Q_0")
    q_model = HDProVI.load_query_data(prepared, model, ambient_profile=droplets)
    q_model.train(max_epochs=1, accelerator="cpu", batch_size=32)
    np.testing.assert_allclose(ambient(q_model, q_model.adata, np.arange(q_model.adata.n_obs)), want, rtol=1e-4)

    # and a second round of mapping, with the query model as the reference
    prepared, droplets = copy_of_s0("R_0")
    second = HDProVI.load_query_data(prepared, q_model, ambient_profile=droplets)
    torch.testing.assert_close(second.module.sample_ambient_log_scale, torch.zeros(8))


def test_converting_a_query_folder_keeps_it_a_query_model(synthetic_multidonor_citeseq, tmp_path):
    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    prepared = HDProVI.prepare_query_anndata(query, model)
    q_model = HDProVI.load_query_data(prepared, model)
    q_model.train(max_epochs=1, accelerator="cpu", batch_size=32)
    q_model.save(tmp_path / "query")
    HDProVI.convert_legacy_save(tmp_path / "query", tmp_path / "converted")
    converted = HDProVI.load(tmp_path / "converted", adata=prepared)
    assert converted._is_query_model and converted._n_ref_samples == 6


# ---------------------------------------------------------------------------
# Review follow-ups
# ---------------------------------------------------------------------------


def test_cells_of_an_unrecorded_folder_stay_unverified_after_a_resave(synthetic_multidonor_citeseq, tmp_path):
    ref, _ = _split(synthetic_multidonor_citeseq)
    _fit(synthetic_multidonor_citeseq, ref, None).save(tmp_path / "old")
    _strip_to_old_format(tmp_path / "old")
    other = ref[ref.obs["sample"] != "S_3"].copy()
    other.obs["sample"] = other.obs["sample"].astype(str).astype("category")
    other.obs_names = [f"other_{i}" for i in range(other.n_obs)]
    HDProVI.load(tmp_path / "old", adata=other).save(tmp_path / "resaved", save_anndata=True)
    reloaded = HDProVI.load(tmp_path / "resaved")
    assert _ref_u(reloaded) is None
    with_reference = HDProVI.load(tmp_path / "resaved", adata=ref)
    assert _ref_u(with_reference) is None
    with_reference.train(max_epochs=1, accelerator="cpu", batch_size=64)  # only training replaces the mark
    assert _ref_u(with_reference) is not None


@pytest.mark.parametrize("mapped", [False, True])
def test_query_mapping_refuses_an_untrained_reference(synthetic_multidonor_citeseq, tmp_path, mapped):
    ref, query = _split(synthetic_multidonor_citeseq)
    if mapped:  # a query model that was mapped and never trained
        model = _fit(synthetic_multidonor_citeseq, ref, None)
        first = HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, model), model)
        query.obs["sample"] = ("R_" + query.obs["sample"].astype(str)).astype("category")
        model = first
    else:
        HDProVI.setup_anndata(
            ref, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
        )
        model = HDProVI(ref, sample_key="sample", n_latent=6, n_latent_u=6)
    prepared = HDProVI.prepare_query_anndata(query, model)
    with pytest.raises(RuntimeError, match="untrained"):
        HDProVI.load_query_data(prepared, model)
    model.save(tmp_path / "untrained")
    with pytest.raises(RuntimeError, match="untrained"):
        HDProVI.load_query_data(prepared, tmp_path / "untrained")


def test_query_model_keeps_the_reference_adversarial_setting(synthetic_multidonor_citeseq, tmp_path):
    ref, query = _split(synthetic_multidonor_citeseq)
    protein = ref.obsm["protein"].copy()
    protein.loc[ref.obs["batch"] == "B_0", protein.columns[0]] = 0
    ref.obsm["protein"] = protein
    with pytest.warns(UserWarning, match="all 0 counts"):
        model = _fit(synthetic_multidonor_citeseq, ref, None)
    assert model._use_adversarial_classifier
    model.save(tmp_path / "ref")
    prepared = HDProVI.prepare_query_anndata(query, model)
    for reference in (model, tmp_path / "ref"):
        assert HDProVI.load_query_data(prepared, reference)._use_adversarial_classifier

    # and through a query model used as the reference
    q_model = HDProVI.load_query_data(prepared, model)
    q_model.train(max_epochs=1, accelerator="cpu", batch_size=32)
    query.obs["sample"] = ("R_" + query.obs["sample"].astype(str)).astype("category")
    second = HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, q_model), q_model)
    assert second._use_adversarial_classifier


def test_ambient_settings_with_numpy_scalars_save_and_map(synthetic_multidonor_citeseq, tmp_path):
    ref, query = _split(synthetic_multidonor_citeseq)
    settings = {"min_raw_counts": np.int64(2), "umi_bounds": (np.int64(1), np.int64(9)), "w": np.ones(2)}
    profile = _profile(list(ref.obsm["protein"].columns), 0, settings=settings)
    model = _fit(synthetic_multidonor_citeseq, ref, profile)
    model.save(tmp_path / "m")
    HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, model), model)


def test_gene_rename_saves_but_reorder_and_removal_do_not(synthetic_multidonor_citeseq, tmp_path):
    ref, query = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    u = model.get_latent_representation(give_z=False)
    prepared = HDProVI.prepare_query_anndata(query, model)
    original = list(model.adata.var_names)

    model.adata.var_names = [f"symbol_{g}" for g in original]
    model.save(tmp_path / "renamed", save_anndata=True)
    np.testing.assert_allclose(HDProVI.load(tmp_path / "renamed").get_latent_representation(give_z=False), u)
    HDProVI.load_query_data(prepared, model)

    model.adata.var_names = original[::-1]
    with pytest.raises(ValueError, match="nothing was saved"):
        model.save(tmp_path / "reordered")
    assert not (tmp_path / "reordered").exists()


def test_diverged_fit_returns_with_a_warning(synthetic_multidonor_citeseq):
    ref, _ = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    with pytest.warns(UserWarning, match="diverged"):
        model.train(max_epochs=2, lr=1e30, accelerator="cpu", batch_size=64)
    assert _ref_u(model) is None


def test_missing_reference_u_message_names_training_checkpoints(synthetic_multidonor_citeseq):
    ref, _ = _split(synthetic_multidonor_citeseq)
    model = _fit(synthetic_multidonor_citeseq, ref, None)
    model._ref_u_posterior_loc = None
    with pytest.raises(ValueError, match="checkpoint written during training"):
        model.get_query_ood_diagnostics(ref)
