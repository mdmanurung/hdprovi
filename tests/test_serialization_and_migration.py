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
            method="umi_window",
            umi_bounds=(2, 500),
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
        method="umi_window",
        umi_bounds=(2, 500),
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


def test_v2_default_checkpoint_loads_seamlessly_and_rejects_removed_nondefaults(synthetic_multidonor_citeseq, tmp_path):
    """v2.x checkpoints using removed default kwargs load bit-identically; non-default removed kwargs raise ValueError."""
    from hdprovi.model._migration import REMOVED_V2_INIT_DEFAULTS

    adata = synthetic_multidonor_citeseq["adata"].copy()
    adt_features = synthetic_multidonor_citeseq["adt_features"]
    isotypes = synthetic_multidonor_citeseq["isotype_names"]
    ambient_profile = estimate_adt_ambient_per_sample(
        synthetic_multidonor_citeseq["lanes"],
        adt_features=adt_features,
        index_key="sample",
        method="umi_window",
        umi_bounds=(2, 500),
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")

    # New calls passing removed v2 kwargs must fail fast with TypeError.
    with pytest.raises(TypeError, match="hierarchy_mode"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ambient_profile,
            isotype_names=isotypes,
            hierarchy_mode="legacy",
        )

    from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

    # Direct callers passing locked internal hyperparameters fail fast with TypeError.
    with pytest.raises(TypeError, match="locked"):
        HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ambient_profile,
            isotype_names=isotypes,
            efficiency_prior_mode="independent",
        )

    tok = _LOADING_CHECKPOINT.set(True)
    try:
        model = HDProVI(
            adata,
            sample_key="sample",
            protein_noise_model="ambient_isotype",
            ambient_profile=ambient_profile,
            isotype_names=isotypes,
            n_latent=6,
            n_latent_u=4,
            scale_global_priors_by_n_obs=False,
            efficiency_prior_mode="independent",
            fore_scale_min_margin=0.0,
        )
    finally:
        _LOADING_CHECKPOINT.reset(tok)
    model.train(max_epochs=2, accelerator="cpu", batch_size=64, early_stopping=False)
    save_dir = tmp_path / "v2_compat"
    model.save(save_dir, save_anndata=False)

    # Simulate a v2.0 checkpoint carrying all removed default init kwargs, checkpoint_version="2.0",
    # and omitting the v3.0 promoted-default keys (so load() must restore legacy v2.x defaults).
    meta_path = save_dir / META_FILENAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["checkpoint_version"] = "2.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    payload = torch.load(save_dir / "model.pt", map_location="cpu", weights_only=False)
    nk = payload["attr_dict"]["init_params_"]["non_kwargs"]
    mk = payload["attr_dict"]["init_params_"].get("kwargs", {}).get("model_kwargs", {})
    nk.update({k: vals[0] for k, vals in REMOVED_V2_INIT_DEFAULTS.items()})
    for v3_key in ("scale_global_priors_by_n_obs", "efficiency_prior_mode", "fore_scale_min_margin"):
        nk.pop(v3_key, None)
        mk.pop(v3_key, None)
    torch.save(payload, save_dir / "model.pt")

    reloaded = HDProVI.load(save_dir, adata=adata, accelerator="cpu")
    assert reloaded.module.scale_global_priors_by_n_obs is False
    assert reloaded.module.efficiency_prior_mode == "independent"
    assert reloaded.module.fore_scale_min_margin == pytest.approx(0.0)
    np.testing.assert_array_equal(
        model.get_latent_representation(give_mean=True),
        reloaded.get_latent_representation(give_mean=True),
    )

    # Simulate a v2.x checkpoint with a removed non-default option -> clear ValueError.
    payload["attr_dict"]["init_params_"]["non_kwargs"]["hierarchy_mode"] = "centered_v2"
    torch.save(payload, save_dir / "model.pt")
    with pytest.raises(ValueError, match="hierarchy_mode"):
        HDProVI.load(save_dir, adata=adata, accelerator="cpu")


def test_audit_regressions_v2_sidecar_no_pickle_gene_digest(synthetic_multidonor_citeseq, tmp_path):
    """Regressions for sidecar integrity: allow_pickle=False npz and gene_feature_digest validation."""
    from hdprovi.model._migration import read_v2_sidecars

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

    # 1. Sidecar NPZ loads cleanly with allow_pickle=False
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


def test_mudata_protein_rows_in_another_order_raise_at_inference(synthetic_multidonor_citeseq):
    model, mdata = _mudata_model(synthetic_multidonor_citeseq, "totalvi")
    shuffled = mdata.copy()
    shuffled.mod["prot"] = shuffled.mod["prot"][::-1].copy()
    with pytest.raises(ValueError, match="obs_names do not match"):
        model.get_latent_representation(shuffled)
    model.adata.mod["prot"] = model.adata.mod["prot"][::-1].copy()  # changed in place after setup
    with pytest.raises(ValueError, match="obs_names do not match"):
        model.get_latent_representation()


def test_saving_a_partial_panel_keeps_unmeasured_proteins(synthetic_multidonor_citeseq, tmp_path):
    adata = synthetic_multidonor_citeseq["adata"]
    proteins = list(adata.obsm["protein"].columns)
    partial = adata.obs["sample"].astype(str).iloc[0]
    measured = {s: proteins[2:] if s == partial else proteins for s in adata.obs["sample"].astype(str).unique()}
    model, mdata = _mudata_model(synthetic_multidonor_citeseq, "totalvi", measured_proteins_by_sample=measured)
    mask = model.module.sample_protein_mask.numpy().copy()
    assert (~mask).sum() == 2
    model.save(tmp_path / "src")
    reloaded = HDProVI.load(tmp_path / "src", adata=mdata.copy())
    np.testing.assert_array_equal(reloaded.module.sample_protein_mask.numpy(), mask)
