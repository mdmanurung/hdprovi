"""Phase 1 tests for v2.0 checkpoint serialization, feature-digest validation, and legacy unpickling."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from hdprovi import HDProVI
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
