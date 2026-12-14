"""Phase 1 tests for v2.0 checkpoint serialization, feature-digest validation, and legacy unpickling."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData

from hdprovi import AmbientProfile, HDProVI
from hdprovi._constants import CHECKPOINT_VERSION
from hdprovi._exceptions import FeatureMismatchError
from hdprovi.model._migration import AMBIENT_FILENAME, MASK_FILENAME, META_FILENAME
from hdprovi.preprocessing import estimate_adt_ambient_per_sample


@pytest.mark.parametrize("noise_model", ["totalvi", "ambient", "ambient_isotype"])
def test_v2_save_load_bit_identical_across_noise_modes(synthetic_multidonor_citeseq, noise_model, tmp_path):
    adata = synthetic_multidonor_citeseq["adata"].copy()
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    isotypes = synthetic_multidonor_citeseq["isotype_names"]

    ambient_profile = None
    isotype_names = None
    if noise_model != "totalvi":
        ambient_profile = estimate_adt_ambient_per_sample(
            synthetic_multidonor_citeseq["lanes"],
            adt_features=adt_features,
            index_key="sample",
            prob=0.5,
        )
    if noise_model == "ambient_isotype":
        isotype_names = isotypes

    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model=noise_model,
        ambient_profile=ambient_profile,
        isotype_names=isotype_names,
        n_latent=6,
        n_latent_u=4,
    )
    model.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)

    save_dir = tmp_path / f"ckpt_{noise_model}"
    model.save(save_dir, save_anndata=False)

    assert (save_dir / META_FILENAME).exists()
    assert (save_dir / MASK_FILENAME).exists()
    meta = json.loads((save_dir / META_FILENAME).read_text(encoding="utf-8"))
    assert meta["checkpoint_version"] == CHECKPOINT_VERSION
    assert meta["protein_names"] == adt_features
    assert meta["protein_noise_model"] == noise_model
    if noise_model != "totalvi":
        assert (save_dir / AMBIENT_FILENAME).exists()
    else:
        assert not (save_dir / AMBIENT_FILENAME).exists()

    reloaded = HDProVI.load(save_dir, adata=adata, accelerator="cpu")
    orig_state = model.module.state_dict()
    load_state = reloaded.module.state_dict()
    assert orig_state.keys() == load_state.keys()
    for key in orig_state:
        assert torch.equal(orig_state[key], load_state[key]), f"Mismatch on parameter {key}"

    np.testing.assert_array_equal(
        model.get_latent_representation(give_mean=True),
        reloaded.get_latent_representation(give_mean=True),
    )
    assert reloaded.module.feature_digest == model.module.feature_digest
    assert torch.equal(reloaded.module.sample_protein_mask, model.module.sample_protein_mask)


def test_v2_load_raises_feature_mismatch_on_permuted_proteins(synthetic_multidonor_citeseq, tmp_path):
    adata = synthetic_multidonor_citeseq["adata"].copy()
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    isotypes = synthetic_multidonor_citeseq["isotype_names"]
    ambient_profile = estimate_adt_ambient_per_sample(
        synthetic_multidonor_citeseq["lanes"],
        adt_features=adt_features,
        index_key="sample",
        prob=0.5,
    )

    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    model = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient_profile,
        isotype_names=isotypes,
        n_latent=6,
        n_latent_u=4,
    )
    model.is_trained_ = True
    save_dir = tmp_path / "ckpt_perm"
    model.save(save_dir, save_anndata=False)

    permuted = adata.copy()
    permuted.obsm["protein"] = permuted.obsm["protein"][list(reversed(adt_features))]
    with pytest.raises(FeatureMismatchError, match="Protein feature names or order"):
        HDProVI.load(save_dir, adata=permuted, accelerator="cpu")


def test_convert_legacy_save_migrates_oracle_and_rejects_corrupt(tmp_path):
    """HDProVI.convert_legacy_save() migrates legacy MrTotalVI oracle to v2.0 sidecars and reloads bit-identically."""
    from pathlib import Path

    import anndata as ad

    from hdprovi import CheckpointMigrationError

    oracle_root = Path(__file__).parent / "legacy_oracle" / "d8c8e997" / "mrtotalvi"
    ckpt_dir = oracle_root / "checkpoint"
    adata = ad.read_h5ad(ckpt_dir / "adata.h5ad")

    orig = HDProVI.load(ckpt_dir, adata=adata, accelerator="cpu")

    out_dir = tmp_path / "migrated_v2"
    migrated_path = HDProVI.convert_legacy_save(ckpt_dir, out_dir)
    assert migrated_path == out_dir
    assert (out_dir / META_FILENAME).exists()
    assert (out_dir / MASK_FILENAME).exists()

    meta = json.loads((out_dir / META_FILENAME).read_text(encoding="utf-8"))
    assert meta["checkpoint_version"] == CHECKPOINT_VERSION

    reloaded = HDProVI.load(out_dir, adata=adata, accelerator="cpu")
    orig_sd = orig.module.state_dict()
    reloaded_sd = reloaded.module.state_dict()
    assert set(orig_sd.keys()) == set(reloaded_sd.keys())
    for k in orig_sd:
        np.testing.assert_array_equal(orig_sd[k].cpu().numpy(), reloaded_sd[k].cpu().numpy())

    orig.is_trained_ = True
    reloaded.is_trained_ = True
    orig_u = orig.get_latent_representation(adata, give_mean=True, give_z=False)
    reloaded_u = reloaded.get_latent_representation(adata, give_mean=True, give_z=False)
    np.testing.assert_array_equal(orig_u, reloaded_u)

    # Non-empty output dir without overwrite raises CheckpointMigrationError
    with pytest.raises(CheckpointMigrationError, match="already exists"):
        HDProVI.convert_legacy_save(ckpt_dir, out_dir, overwrite=False)

    # Corrupt checkpoint raises CheckpointMigrationError
    bad_dir = tmp_path / "bad_ckpt"
    bad_dir.mkdir()
    torch.save({"not_a_checkpoint": True}, bad_dir / "model.pt")
    with pytest.raises(CheckpointMigrationError, match="missing required keys"):
        HDProVI.convert_legacy_save(bad_dir, tmp_path / "bad_out")


def test_audit_regressions_v2_sidecar_no_pickle_gene_digest_and_legacy_batch_dict(
    synthetic_multidonor_citeseq, tmp_path
):
    """Regressions for Batch 5 migration findings: allow_pickle=False npz, gene digest check, legacy per-batch dict droplet_counts."""
    import json

    from hdprovi import AmbientProfile, FeatureMismatchError
    from hdprovi.model._migration import MASK_FILENAME, META_FILENAME, read_v2_sidecars

    adata = synthetic_multidonor_citeseq["adata"][:120].copy()
    adata.obs["sample"] = adata.obs["sample"].cat.remove_unused_categories()
    adata.obs["batch"] = adata.obs["batch"].cat.remove_unused_categories()
    prots = list(adata.obsm["protein"].columns)
    iso = list(synthetic_multidonor_citeseq["isotype_names"])
    b_amb = {
        str(b): AmbientProfile(
            feature_names=prots,
            profile=np.random.default_rng(i).dirichlet(np.ones(len(prots))),
            log1p_mean=np.zeros(len(prots)),
            log1p_sd=np.ones(len(prots)),
            dsb_log_mean=np.zeros(len(prots)),
            dsb_log_sd=np.ones(len(prots)),
            n_cell_free=75,
            droplet_counts=np.full(len(prots), 15.0),
        )
        for i, b in enumerate(adata.obs["batch"].cat.categories)
    }
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    m = HDProVI(
        adata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=b_amb,
        isotype_names=iso,
        n_latent=4,
        n_latent_u=4,
    )
    m.train(max_epochs=1, accelerator="cpu", batch_size=64)

    # 1. v2 sidecar NPZ loads cleanly with allow_pickle=False
    v2_dir = tmp_path / "v2_nopickle"
    m.save(v2_dir, overwrite=True, save_anndata=True)
    with np.load(v2_dir / MASK_FILENAME, allow_pickle=False) as npz:
        assert npz["mask"].dtype == bool
        assert npz["sample_names"].dtype.kind in ("U", "S")
        assert npz["protein_names"].dtype.kind in ("U", "S")

    # 2. Corrupted gene_feature_digest raises FeatureMismatchError
    meta_path = v2_dir / META_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["gene_feature_digest"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(FeatureMismatchError, match="gene_feature_digest"):
        read_v2_sidecars(v2_dir)

    # 3. convert_legacy_save preserves droplet_counts, n_empty_droplets, and copies adata.h5ad
    legacy_dir = tmp_path / "legacy_batch_dict"
    m.save(legacy_dir, overwrite=True, save_anndata=True)
    for fname in ("hdprovi_meta.json", "ambient_profile.json", "sample_protein_mask.npz"):
        (legacy_dir / fname).unlink(missing_ok=True)
    # Put per-batch dict back into saved init_params_ to exercise the dict->AmbientProfile migration path
    payload = torch.load(legacy_dir / "model.pt", map_location="cpu", weights_only=False)
    payload["attr_dict"]["init_params_"]["non_kwargs"]["ambient_profile"] = b_amb
    torch.save(payload, legacy_dir / "model.pt")

    migrated_dir = tmp_path / "migrated_batch_dict"
    HDProVI.convert_legacy_save(legacy_dir, migrated_dir)
    assert (migrated_dir / "adata.h5ad").exists()
    _, mig_amb, _ = read_v2_sidecars(migrated_dir)
    assert mig_amb is not None
    assert mig_amb.droplet_counts is not None
    assert mig_amb.n_empty_droplets is not None
    assert all(v == 75 for v in mig_amb.n_empty_droplets.values())

    # 4. The converted folder loads and decodes the same ambient counts as the source model
    reloaded = HDProVI.load(migrated_dir)
    torch.testing.assert_close(reloaded.module.ambient_profile, m.module.ambient_profile)
    assert reloaded.module.ambient_indexing == "batch"


def _mudata_model(fixture, noise_model, **model_kwargs):
    import mudata as md

    adata = fixture["adata"]
    rna = AnnData(X=adata.layers["counts"].copy(), obs=adata.obs.copy(), var=adata.var.copy())
    proteins = adata.obsm["protein"]
    prot = AnnData(X=proteins.to_numpy().copy(), obs=adata.obs[[]].copy(), var=pd.DataFrame(index=proteins.columns))
    mdata = md.MuData({"rna": rna, "prot": prot})
    mdata.obs["sample"] = adata.obs["sample"]
    mdata.obs["batch"] = adata.obs["batch"]
    HDProVI.setup_mudata(
        mdata, sample_key="sample", batch_key="batch", modalities={"rna_layer": "rna", "protein_layer": "prot"}
    )
    kwargs = {"protein_noise_model": noise_model}
    if noise_model != "totalvi":
        ambient = np.random.default_rng(0).dirichlet(np.ones(proteins.shape[1]))
        kwargs["ambient_profile"] = AmbientProfile(list(proteins.columns), *([ambient] * 5), 100)
        kwargs["isotype_names"] = fixture["isotype_names"]
    model = HDProVI(mdata, sample_key="sample", n_latent=6, n_latent_u=6, **kwargs, **model_kwargs)
    model.train(max_epochs=1, accelerator="cpu", batch_size=64)
    return model, mdata


@pytest.mark.parametrize("noise_model", ["totalvi", "ambient_isotype"])
def test_mudata_model_saves_and_loads_more_than_once(synthetic_multidonor_citeseq, noise_model, tmp_path):
    model, mdata = _mudata_model(synthetic_multidonor_citeseq, noise_model)
    model.save(tmp_path / "one")
    HDProVI.load(tmp_path / "one", adata=mdata.copy()).save(tmp_path / "two", save_anndata=True)
    HDProVI.load(tmp_path / "two").save(tmp_path / "three")
    HDProVI.load(tmp_path / "three", adata=mdata.copy())

    # a folder already broken this way (scvi's transfer argument stored as a setup argument) is repaired
    payload = torch.load(tmp_path / "three" / "model.pt", map_location="cpu", weights_only=False)
    registry = payload["attr_dict"]["registry_"]
    registry["setup_args"]["source_registry"] = {}
    torch.save(payload, tmp_path / "three" / "model.pt")
    with pytest.raises(TypeError, match="source_registry"):
        HDProVI.load(tmp_path / "three", adata=mdata.copy())
    HDProVI.convert_legacy_save(tmp_path / "three", tmp_path / "repaired")
    HDProVI.load(tmp_path / "repaired", adata=mdata.copy())
    HDProVI.convert_legacy_save(tmp_path / "two", tmp_path / "two", overwrite=True)  # in place, with mdata.h5mu
    HDProVI.convert_legacy_save(tmp_path / "two", tmp_path / "with_data")
    HDProVI.load(tmp_path / "with_data")


def test_mudata_protein_rows_in_another_order_raise_at_inference(synthetic_multidonor_citeseq):
    model, mdata = _mudata_model(synthetic_multidonor_citeseq, "totalvi")
    shuffled = mdata.copy()
    shuffled.mod["prot"] = shuffled.mod["prot"][::-1].copy()
    with pytest.raises(ValueError, match="obs_names do not match"):
        model.get_latent_representation(shuffled)
    model.adata.mod["prot"] = model.adata.mod["prot"][::-1].copy()  # changed in place after setup
    with pytest.raises(ValueError, match="obs_names do not match"):
        model.get_latent_representation()


@pytest.mark.parametrize("sidecars", [True, False])
def test_converting_a_partial_panel_keeps_unmeasured_proteins(synthetic_multidonor_citeseq, tmp_path, sidecars):
    adata = synthetic_multidonor_citeseq["adata"]
    proteins = list(adata.obsm["protein"].columns)
    partial = adata.obs["sample"].astype(str).iloc[0]
    measured = {s: proteins[2:] if s == partial else proteins for s in adata.obs["sample"].astype(str).unique()}
    model, mdata = _mudata_model(synthetic_multidonor_citeseq, "totalvi", measured_proteins_by_sample=measured)
    mask = model.module.sample_protein_mask.numpy().copy()
    assert (~mask).sum() == 2
    model.save(tmp_path / "src")
    if not sidecars:  # a 1.0.0 folder
        for name in (META_FILENAME, MASK_FILENAME):
            (tmp_path / "src" / name).unlink()
    HDProVI.convert_legacy_save(tmp_path / "src", tmp_path / "out")
    converted = HDProVI.load(tmp_path / "out", adata=mdata.copy())
    np.testing.assert_array_equal(converted.module.sample_protein_mask.numpy(), mask)
