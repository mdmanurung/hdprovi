"""Regression tests for the query-mapping, setup-validation and save/load fixes (2026-12-15 review)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from anndata import AnnData
from scvi import REGISTRY_KEYS, settings

from hdprovi import AmbientProfile, HDProVI
from hdprovi._exceptions import CheckpointMigrationError, FeatureMismatchError

GENES = [f"G_{i}" for i in range(12)]
PROT = [f"P_{i}" for i in range(4)] + ["IgG1", "IgG2"]
ISO = ["IgG1", "IgG2"]


def _data(samples, batches, *, n=20, seed=0, tag="c", prot=PROT, **obs_cols):
    """``n`` cells per sample; a list batch splits that sample's cells over batches; extra obs per sample."""
    rng = np.random.default_rng(seed)
    rows, names = [], []
    for k, (s, b) in enumerate(zip(samples, batches, strict=True)):
        bs = b if isinstance(b, list) else [b]
        for i in range(n):
            row = {"sample": s, "batch": bs[i % len(bs)]}
            row.update({col: values[k] for col, values in obs_cols.items()})
            rows.append(row)
            names.append(f"{tag}{k}_{i}")
    obs = pd.DataFrame(rows, index=names)
    x = rng.poisson(3.0, (len(obs), len(GENES))).astype(np.float32)
    adata = AnnData(X=x, obs=obs, var=pd.DataFrame(index=GENES))
    adata.layers["counts"] = x.copy()
    if prot is not None:
        counts = rng.poisson(8.0, (len(obs), len(prot))).astype(np.float32) + 1
        adata.obsm["protein"] = pd.DataFrame(counts, index=names, columns=list(prot))
    return adata


def _profile(keys=None, *, index_key="sample", features=PROT, seed=0):
    rng = np.random.default_rng(seed)
    p = len(features)
    if keys is None:
        rates = rng.dirichlet(np.ones(p) * 5)
        return AmbientProfile(features, rates, rates, rates + 1, rates, rates + 1, 100, droplet_counts=rates * 1000)
    rates = np.stack([rng.dirichlet(np.ones(p) * 5) for _ in keys])
    keys = tuple(str(k) for k in keys)
    return AmbientProfile(
        features,
        rates,
        rates,
        rates + 1,
        rates,
        rates + 1,
        100 * len(keys),
        droplet_counts=rates * rng.uniform(100, 2000, (len(keys), 1)),
        index=keys,
        index_key=index_key,
        n_empty_droplets=dict.fromkeys(keys, 100),
    )


def _setup(adata, **kwargs):
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch", **kwargs
    )


def _model(adata, noise="totalvi", **kwargs):
    settings.seed = 0
    if noise != "totalvi":
        kwargs.setdefault("isotype_names", ISO)
    return HDProVI(
        adata, sample_key="sample", protein_noise_model=noise, n_latent=4, n_latent_u=4, n_latent_sample=3, **kwargs
    )


def _fit(model, epochs=1):
    settings.seed = 0
    model.train(max_epochs=epochs, accelerator="cpu", batch_size=64)
    return model


@pytest.fixture(scope="module")
def ref_str():
    adata = _data(["S0", "S1", "S2", "S3"], ["b0", "b1", "b0", "b1"], tag="r")
    _setup(adata)
    return _fit(_model(adata))


@pytest.fixture(scope="module")
def ref_int():
    """Numeric sample and batch ids, a categorical covariate and labels."""
    adata = _data([1, 2, 3, 4], [1, 2, 1, 2], tag="r", cov=["v1", "v2", "v3", "v4"], ct=["A", "B", "A", "B"])
    _setup(adata, categorical_covariate_keys=["cov"], labels_key="ct")
    return _fit(_model(adata))


@pytest.fixture(scope="module")
def ref_amb():
    adata = _data(["S0", "S1", "S2", "S3"], ["b0", "b1", "b0", "b1"], tag="r")
    _setup(adata)
    return _fit(_model(adata, "ambient_isotype", ambient_profile=_profile(["S0", "S1", "S2", "S3"])))


def _int_query(batch=2.0, cov=("v3", "v4"), ct=("B", "B")):
    return _data([101, 102], [batch, batch], tag="q", seed=1, cov=list(cov), ct=list(ct))


# Query category coding ---------------------------------------------------------------------------------------------


def test_query_without_batch_column_gets_the_reference_batch_with_a_warning(ref_str):
    """public #9 and #19: prepared carries the fallback batch, so the documented OOD call works."""
    query = _data(["Q0", "Q1"], ["x", "x"], tag="q", seed=1)
    del query.obs["batch"]
    with pytest.warns(UserWarning, match="lacks the reference batch column 'batch'"):
        prepared = HDProVI.prepare_query_anndata(query, ref_str)
    assert (prepared.obs["batch"].astype(str) == "b0").all()
    q_model = _fit(HDProVI.load_query_data(prepared, ref_str))
    assert len(q_model.get_query_ood_diagnostics(prepared)) == query.n_obs


def test_query_batches_match_reference_by_value_and_unknown_ones_warn(ref_int):
    """Part 2 #20 and case 7: batch 2.0 is reference batch 2; an unknown batch is not remapped silently."""
    q_model = HDProVI.load_query_data(HDProVI.prepare_query_anndata(_int_query(batch=2.0), ref_int), ref_int)
    codes = np.asarray(q_model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)).ravel()
    assert (codes == 1).all()
    with pytest.warns(UserWarning, match="batch the reference does not have"):
        HDProVI.prepare_query_anndata(_int_query(batch="bNEW"), ref_int)


def test_query_covariates_and_labels_take_the_reference_codes(ref_int):
    """Part 2 #16: covariate v3/v4 and label B keep their reference codes; an unseen level raises."""
    q_model = HDProVI.load_query_data(HDProVI.prepare_query_anndata(_int_query(), ref_int), ref_int)
    cov_codes = np.asarray(q_model.adata_manager.get_from_registry(REGISTRY_KEYS.CAT_COVS_KEY)).ravel()
    label_codes = np.asarray(q_model.adata_manager.get_from_registry(REGISTRY_KEYS.LABELS_KEY)).ravel()
    assert sorted(set(cov_codes.tolist())) == [2, 3]
    assert (label_codes == 1).all()
    with pytest.warns(UserWarning, match="labels the reference does not have"):
        relabelled = HDProVI.prepare_query_anndata(_int_query(ct=("T", "T")), ref_int)
    assert (relabelled.obs["ct_query"] == "T").all()
    with pytest.raises(ValueError, match="levels the reference does not have"):
        HDProVI.load_query_data(_int_query(cov=("v3", "v9")), ref_int)


def test_numeric_ids_work_on_prepared_query_and_reference_data(ref_int):
    """Part 2 #19 and #22: OOD on the prepared query, and decoding the reference data, with numeric ids."""
    prepared = HDProVI.prepare_query_anndata(_int_query(), ref_int)
    q_model = _fit(HDProVI.load_query_data(prepared, ref_int))
    assert len(q_model.get_query_ood_diagnostics(prepared)) == prepared.n_obs
    ref_data = ref_int.adata.copy()
    with pytest.warns(UserWarning, match="converted in place"):
        u = q_model.get_latent_representation(ref_data, give_z=False)
    assert u.shape == (ref_data.n_obs, 4)


def test_panel_key_reference_maps_an_anndata_query():
    """Case 1: the AnnData query keeps the reference panel axis instead of reading batch as panel."""
    adata = _data(["S0", "S1", "S2", "S3"], ["b0", "b1", "b2", "b1"], tag="r", panel=["p0", "p1", "p1", "p1"])
    _setup(adata, panel_key="panel")
    ref = _fit(_model(adata))
    query = _data(["Q0"], ["b2"], tag="q", seed=1, panel=["p1"])
    q_model = HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, ref), ref)
    assert (np.asarray(q_model.adata_manager.get_from_registry("panel")).ravel() == 1).all()


# Feature overlap and measured proteins -----------------------------------------------------------------------------


def test_zero_gene_overlap_raises_and_low_overlap_warns(ref_str):
    """public #12: no silent all-zero query."""
    query = _data(["Q0"], ["b0"], tag="q", seed=1)
    renamed = query.copy()
    renamed.var_names = [f"ENSG{i}" for i in range(len(GENES))]
    with pytest.raises(FeatureMismatchError, match="None of the reference genes"):
        HDProVI.prepare_query_anndata(renamed, ref_str)
    with pytest.warns(UserWarning, match="6 of 12 reference genes"):
        HDProVI.prepare_query_anndata(query[:, GENES[:6]].copy(), ref_str)
    other_proteins = query.copy()
    other_proteins.obsm["protein"].columns = [f"CD{i}" for i in range(len(PROT))]
    with pytest.warns(UserWarning, match="none matches a reference protein"):
        HDProVI.prepare_query_anndata(other_proteins, ref_str)


def test_rna_only_sample_of_a_prepared_mixed_query_is_unmeasured(ref_str):
    """Part 2 #17 and case 5: the all-zero donor gets no measured protein; the CITE-seq donor keeps all."""
    query = _data(["Q0", "Q1"], ["b0", "b1"], tag="q", seed=1)
    query.obsm["protein"].loc[query.obs["sample"] == "Q1"] = 0.0
    q_model = HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, ref_str), ref_str)
    mask = q_model.module.sample_protein_mask.cpu().numpy()
    assert mask[4].all() and not mask[5].any()


def test_preparing_twice_keeps_padded_proteins_unmeasured(ref_str):
    """Part 2 #18."""
    query = _data(["Q0"], ["b0"], tag="q", seed=1, prot=PROT[:2])
    once = HDProVI.prepare_query_anndata(query, ref_str)
    twice = HDProVI.prepare_query_anndata(once, ref_str)
    assert twice.uns["_hdprovi_query_measured_proteins"] == PROT[:2]


def test_unnamed_protein_array_is_aligned_by_its_uns_names():
    """Case 2: a permuted array named in uns is aligned, and an unprepared one is refused."""
    adata = _data(["S0", "S1", "S2", "S3"], ["b0", "b1", "b0", "b1"], tag="r")
    adata.obsm["protein"] = adata.obsm["protein"].to_numpy()
    adata.uns["protein_names"] = list(PROT)
    _setup(adata, protein_names_uns_key="protein_names")
    ref = _fit(_model(adata))
    query = _data(["Q0"], ["b0"], tag="q", seed=1)
    in_order = query.obsm["protein"].to_numpy().copy()
    query.obsm["protein"] = in_order[:, ::-1].copy()
    query.uns["protein_names"] = PROT[::-1]
    prepared = HDProVI.prepare_query_anndata(query, ref)
    np.testing.assert_array_equal(prepared.obsm["protein"].to_numpy(), in_order)
    with pytest.raises(FeatureMismatchError, match="reference order"):
        HDProVI.load_query_data(query, ref)


# Setup and transfer validation -------------------------------------------------------------------------------------


def test_reordered_protein_columns_after_setup_raise():
    """Part 1 #8: a protein axis reordered in place no longer trains or decodes silently."""
    adata = _data(["S0", "S1"], ["b0", "b1"], tag="r")
    _setup(adata)
    model = _fit(_model(adata))
    adata.obsm["protein"] = adata.obsm["protein"][PROT[::-1]].copy()
    with pytest.raises(FeatureMismatchError, match="reordered"):
        model.get_latent_representation()


def test_log_counts_are_refused_on_transfer():
    """Part 1 #9: new data are checked for raw counts, as setup checks them."""
    adata = _data(["S0", "S1"], ["b0", "b1"], tag="r")
    _setup(adata)
    model = _fit(_model(adata))
    logged = adata.copy()
    logged.obsm["protein"] = np.log1p(logged.obsm["protein"])
    with pytest.raises(ValueError, match="non-integer-like"):
        model.get_latent_representation(logged)


def test_setup_refuses_non_finite_covariates_and_size_factors():
    """Part 1 #4."""
    adata = _data(["S0", "S1"], ["b0", "b1"], tag="r", age=[30.0, np.nan], sf=[1.0, 0.0])
    with pytest.raises(ValueError, match="'age'"):
        _setup(adata, continuous_covariate_keys=["age"])
    with pytest.raises(ValueError, match="'sf'"):
        _setup(adata, size_factor_key="sf")


# Ambient profile keys ----------------------------------------------------------------------------------------------


def test_sample_indexed_profile_is_not_aliased_to_another_sample_key():
    """Part 1 #5: with sample_key='donor' and an obs 'sample' column, 'sample' rows are looked up through obs."""
    adata = _data(["1", "1", "2", "2"], ["b0", "b0", "b1", "b1"], tag="r")
    adata.obs["donor"] = adata.obs["sample"]
    adata.obs["sample"] = np.repeat(["1", "2", "3", "4"], 20)
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch"
    )
    settings.seed = 0
    with pytest.raises(ValueError, match="sample"):
        HDProVI(
            adata,
            sample_key="donor",
            protein_noise_model="ambient_isotype",
            isotype_names=ISO,
            ambient_profile=_profile(["1", "2", "3", "4"]),
        )


def test_float_sample_ids_find_their_ambient_rows():
    """Part 1 #6."""
    adata = _data([1.0, 2.0], ["b0", "b1"], tag="r")
    _setup(adata)
    profile = _profile(["1", "2"])
    model = _model(adata, "ambient_isotype", ambient_profile=profile)
    np.testing.assert_allclose(model.module.sample_ambient_rates.cpu().numpy(), profile.profile, rtol=1e-6)


def test_reference_sample_split_over_batches_warns_at_query_mapping():
    """Part 2 #6: a per-batch reference gives a split sample one row; the user is told."""
    adata = _data(["S0", "S1", "S2"], [["b0", "b1"], "b0", "b1"], tag="r")
    _setup(adata)
    ref = _fit(_model(adata, "ambient_isotype", ambient_profile={"b0": _profile(seed=1), "b1": _profile(seed=2)}))
    query = _data(["Q0"], ["b0"], tag="q", seed=1, prot=None)
    with pytest.warns(UserWarning, match="more than one batch"):
        HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, ref), ref)


def test_partial_panel_query_uses_a_profile_of_its_own_proteins(ref_amb):
    """public #10: the profile is padded to the reference axis; a missing measured protein raises."""
    measured = ["P_0", "P_1", "IgG1"]
    query = _data(["Q0"], ["b0"], tag="q", seed=1, prot=measured)
    prepared = HDProVI.prepare_query_anndata(query, ref_amb)
    q_model = HDProVI.load_query_data(prepared, ref_amb, ambient_profile=_profile(["Q0"], features=measured))
    rates = q_model.module.sample_ambient_rates.cpu().numpy()[-1]
    assert (rates[[PROT.index(p) for p in measured]] > 0).all()
    assert rates[[PROT.index(p) for p in PROT if p not in measured]].sum() == 0
    with pytest.raises(FeatureMismatchError, match="missing measured"):
        HDProVI.load_query_data(prepared, ref_amb, ambient_profile=_profile(["Q0"], features=["P_0", "P_1", "P_2"]))


# MuData ------------------------------------------------------------------------------------------------------------


def test_prepared_mudata_uses_reference_modality_names_and_obs_placement():
    """public #11, Part 2 #27, #28, and Part 1 #15 (MuData modality obs in latent distances)."""
    import mudata as md

    ref_ad = _data(["S0", "S1", "S2", "S3"], ["b0", "b1", "b0", "b1"], tag="r", ct=["A", "B", "A", "B"])
    rna = AnnData(X=ref_ad.layers["counts"].copy(), obs=ref_ad.obs.copy(), var=ref_ad.var.copy())
    prot = AnnData(X=ref_ad.obsm["protein"].to_numpy(), obs=pd.DataFrame(index=ref_ad.obs_names))
    prot.var_names = PROT
    mdata = md.MuData({"rna": rna, "prot": prot})
    HDProVI.setup_mudata(
        mdata,
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    ref = _fit(_model(mdata))
    distances = ref.get_local_sample_distances(groupby="ct", keep_cell=False)
    assert distances is not None

    q_ad = _data(["Q0", "Q1"], ["b0", "b1"], tag="q", seed=1)
    q_rna = AnnData(X=q_ad.layers["counts"].copy(), obs=pd.DataFrame(index=q_ad.obs_names), var=q_ad.var.copy())
    q_prot = AnnData(X=q_ad.obsm["protein"].to_numpy(), obs=pd.DataFrame(index=q_ad.obs_names))
    q_prot.var_names = PROT
    q_md = md.MuData({"gex": q_rna, "adt": q_prot})
    q_md.obs["sample"] = q_ad.obs["sample"].to_numpy()
    q_md.obs["batch"] = q_ad.obs["batch"].to_numpy()
    prepared = HDProVI.prepare_query_mudata(q_md, ref, rna_mod="gex", prot_mod="adt")
    assert sorted(prepared.mod) == ["prot", "rna"]
    q_model = _fit(HDProVI.load_query_data(prepared, ref))
    assert len(q_model.get_query_ood_diagnostics(prepared)) == q_ad.n_obs


# Migration and save/load -------------------------------------------------------------------------------------------


def test_convert_refuses_an_ambient_profile_that_differs_from_the_weights(ref_amb, tmp_path):
    """public #8 and case 8: the override would leave the weights' profile in place or an unloadable folder."""
    ref_amb.save(tmp_path / "src")
    with pytest.raises(CheckpointMigrationError, match="differs from the one the model was trained with"):
        HDProVI.convert_legacy_save(tmp_path / "src", tmp_path / "dst", ambient_profile=_profile(seed=5))
    assert not (tmp_path / "dst").exists()
    HDProVI.convert_legacy_save(tmp_path / "src", tmp_path / "same", ambient_profile=ref_amb._ambient_profile)


def test_removed_constructor_options_raise_a_migration_error(ref_str, tmp_path):
    """public R2 and Part 2 #26: a pre-release option names the problem in convert and load."""
    ref_str.save(tmp_path / "rc")
    payload = torch.load(tmp_path / "rc" / "model.pt", map_location="cpu", weights_only=False)
    payload["attr_dict"]["init_params_"]["kwargs"]["model_kwargs"]["sample_embedding_prior_scale"] = 1.0
    torch.save(payload, tmp_path / "rc" / "model.pt")
    with pytest.raises(CheckpointMigrationError, match="sample_embedding_prior_scale"):
        HDProVI.convert_legacy_save(tmp_path / "rc", tmp_path / "out")
    with pytest.raises(CheckpointMigrationError, match="sample_embedding_prior_scale"):
        HDProVI.load(tmp_path / "rc", adata=ref_str.adata.copy())


def test_save_drops_a_stale_data_file_and_load_checks_the_stored_u(ref_str, tmp_path):
    """Case 11."""
    folder = tmp_path / "m"
    ref_str.save(folder, save_anndata=True)
    ref_str.save(folder, overwrite=True, save_anndata=False)
    assert not (folder / "adata.h5ad").exists()
    np.save(folder / "ref_u_posterior.npy", np.zeros((7, 9), dtype=np.float32))
    with pytest.warns(UserWarning, match="ref_u_posterior.npy was ignored"):
        loaded = HDProVI.load(folder, adata=ref_str.adata.copy())
    assert loaded._ref_u_posterior_loc is None


def test_prefixed_folder_by_path_names_the_fix(ref_str, tmp_path):
    """Part 2 #24."""
    ref_str.save(tmp_path / "p", prefix="x_")
    query = _data(["Q0"], ["b0"], tag="q", seed=1)
    with pytest.raises(FeatureMismatchError, match="saved with prefix="):
        HDProVI.prepare_query_anndata(query, tmp_path / "p")


def test_reference_u_is_not_rebuilt_from_other_counts(ref_str, tmp_path):
    """Part 2 #9: the training-cell digest covers counts, so other counts under the same names do not pass."""
    folder = tmp_path / "noru"
    ref_str.save(folder)
    (folder / "ref_u_posterior.npy").unlink()
    same = HDProVI.load(folder, adata=ref_str.adata.copy())
    assert same._ref_u_posterior_loc is not None
    other = ref_str.adata.copy()
    other.layers["counts"] = other.layers["counts"] * 2
    other.X = other.layers["counts"].copy()
    assert HDProVI.load(folder, adata=other)._ref_u_posterior_loc is None


def test_summary_shows_the_requested_n_latent_sample():
    """Part 2 #30."""
    adata = _data(["S0", "S1"], ["b0", "b1"], tag="r")
    _setup(adata)
    assert "n_latent_sample: 3" in _model(adata)._model_summary_string


def test_frozen_batchnorm_statistics_do_not_move_in_query_training():
    """Case 3: reference cells decode as before with use_batch_norm='both', even with 1-cell trailing minibatch."""
    adata = _data(["S0", "S1", "S2", "S3"], ["b0", "b1", "b0", "b1"], tag="r")
    _setup(adata)
    ref = _fit(_model(adata, use_batch_norm="both"))
    query = _data(["Q0"], ["b0"], tag="q", seed=1, n=17)
    q_model = HDProVI.load_query_data(HDProVI.prepare_query_anndata(query, ref), ref)
    batchnorms = [
        m
        for part in (q_model.module.encoder, q_model.module.decoder)
        for m in part.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    assert batchnorms
    before = [
        (m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in batchnorms
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        settings.seed = 0
        q_model.train(max_epochs=1, accelerator="cpu", batch_size=16)
    for m, (mean, var, tracked) in zip(batchnorms, before, strict=True):
        assert torch.equal(m.running_mean, mean)
        assert torch.equal(m.running_var, var)
        assert torch.equal(m.num_batches_tracked, tracked)


def test_prepare_keeps_a_known_batch_column_as_is(ref_str):
    """A query whose batches all match the reference gets no extra column and no warning."""
    query = _data(["Q0"], ["b1"], tag="q", seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        prepared = HDProVI.prepare_query_anndata(query, ref_str)
    assert "batch_query" not in prepared.obs.columns
    assert (prepared.obs["batch"].astype(str) == "b1").all()


def test_group_d_prepare_query_validates_raw_counts_and_ood_tiers(ref_str):
    """prepare_query_anndata rejects log-transformed counts and OOD diagnostics expose distance_ratio & support_tier."""
    query = _data(["Q0"], ["b0"], tag="q", seed=1)
    bad_rna = query.copy()
    bad_rna.layers["counts"] = np.log1p(bad_rna.layers["counts"] + 0.5)
    with pytest.raises(ValueError, match="query RNA"):
        HDProVI.prepare_query_anndata(bad_rna, ref_str)

    bad_prot = query.copy()
    bad_prot.obsm["protein"] = np.log1p(bad_prot.obsm["protein"] + 0.5)
    with pytest.raises(ValueError, match="query protein"):
        HDProVI.prepare_query_anndata(bad_prot, ref_str)

    prepared = HDProVI.prepare_query_anndata(query, ref_str)
    q_model = _fit(HDProVI.load_query_data(prepared, ref_str))
    ood = q_model.get_query_ood_diagnostics(prepared)
    assert {"knn_distance_to_ref", "ref_threshold", "distance_ratio", "is_ood", "support_tier"} <= set(ood.columns)
    assert set(ood["support_tier"].astype(str)) <= {"in_support", "moderate_shift", "severe_ood"}
    assert np.isfinite(ood["distance_ratio"].to_numpy()).all()

    with pytest.raises(ValueError, match="k"):
        q_model.get_query_ood_diagnostics(prepared, k=0)
    with pytest.raises(ValueError, match="quantile"):
        q_model.get_query_ood_diagnostics(prepared, quantile=1.0)
    with pytest.raises(ValueError, match="severe_ratio"):
        q_model.get_query_ood_diagnostics(prepared, severe_ratio=0.9)
