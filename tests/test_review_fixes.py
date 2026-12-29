"""Regression tests for code-review fixes (DA, outlier pairs, backed order, seed combiner, getters)."""

from __future__ import annotations

import math
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import logsumexp

from hdprovi import HDProVI
from hdprovi.model._cohort import get_outlier_cell_sample_pairs
from hdprovi.model._v2_counterfactual import _validate_random_state
from tests.test_hdprovi import N_LATENT, _make_adata
from tests.test_minor_batch import _OutlierStub

# DA donor centering -----------------------------------------------------------


def test_da_donor_centering_ignores_one_cell_sample():
    """A one-cell own sample (NaN) must not NaN the other samples of its donor."""
    adata = _make_adata()
    is_d0 = adata.obs["sample"].eq("donor_0").to_numpy()
    keep = ~is_d0
    keep[np.flatnonzero(is_d0)[0]] = True  # donor_0 keeps one cell
    adata = adata[keep].copy()
    adata.obs["condition"] = np.where(adata.obs["sample"].isin(["donor_0", "donor_1"]), "a", "b")
    adata.obs["patient"] = adata.obs["condition"]
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein_expression",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(adata, sample_key="sample", n_latent=N_LATENT)
    model.is_trained_ = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = model.differential_abundance(
            sample_cov_keys=["condition"],
            donor_key="patient",
            omit_original_sample=False,
            batch_size=64,
        )
    lone = adata.obs_names[adata.obs["sample"] == "donor_0"][0]
    assert np.isnan(out["log_probs"].sel(cell_name=lone, sample="donor_0"))
    assert np.isfinite(out["condition_log_probs"].values).all()

    sample_info = adata.obs[["sample", "condition", "patient"]].drop_duplicates("sample")
    log_probs = out["log_probs"]
    centered = log_probs.copy()
    for patient in sample_info["patient"].unique():
        samples = sample_info.loc[sample_info["patient"] == patient, "sample"].tolist()
        block = log_probs.sel(sample=samples)
        centered.loc[{"sample": samples}] = block - block.mean("sample", skipna=True)
    for condition in ("a", "b"):
        samples = sample_info.loc[sample_info["condition"] == condition, "sample"].tolist()
        block = centered.sel(sample=samples).values
        usable = ~np.isnan(block)
        expected = logsumexp(np.where(usable, block, -np.inf), axis=1) - np.log(usable.sum(1))
        np.testing.assert_allclose(
            out["condition_log_probs"].sel(condition=condition).values,
            expected,
            rtol=1e-5,
            atol=1e-5,
        )


# Outlier cell-sample pairs ----------------------------------------------------


class _SortingLoaderStub(_OutlierStub):
    """A loader that returns cells in sorted index order."""

    def get_aggregated_posterior(self, adata, indices, batch_size):
        return super().get_aggregated_posterior(adata, np.sort(indices), batch_size)


def _outlier_data():
    rng = np.random.default_rng(0)
    labels = np.repeat(["s0", "s1", "s2"], 40)
    u = rng.normal(size=(labels.size, 2))
    obs = pd.DataFrame({"sample": labels}, index=[f"c{i}" for i in range(labels.size)])
    return u, labels, ad.AnnData(np.zeros((labels.size, 1), dtype=np.float32), obs=obs)


def test_outlier_subsample_is_independent_of_loader_order():
    u, labels, adata = _outlier_data()
    request = {"adata": adata, "sample_key": "sample", "subsample_size": 10, "random_state": 0, "batch_size": 50}
    as_given = get_outlier_cell_sample_pairs(_OutlierStub(u, labels), **request)
    sorted_loader = get_outlier_cell_sample_pairs(_SortingLoaderStub(u, labels), **request)
    np.testing.assert_array_equal(as_given["log_probs"].values, sorted_loader["log_probs"].values)


def test_outlier_pairs_absent_registered_sample_is_nan_inadmissible():
    u, labels, adata = _outlier_data()
    stub = _OutlierStub(u, labels)
    stub.sample_order = ["s0", "s1", "s2", "s_missing"]
    request = {"adata": adata, "sample_key": "sample", "subsample_size": None, "batch_size": 50}
    out = get_outlier_cell_sample_pairs(stub, **request)
    assert out["log_probs"].sel(sample="s_missing").isnull().all()
    assert not out["is_admissible"].sel(sample="s_missing").any()
    reference = get_outlier_cell_sample_pairs(_OutlierStub(u, labels), **request)
    np.testing.assert_array_equal(out["log_probs"].sel(sample=["s0", "s1", "s2"]).values, reference["log_probs"].values)


# Backed AnnData row order -----------------------------------------------------

BACKED_REQUEST = np.array([7, 2, 5, 0, 6, 1, 3, 4, 2])


@pytest.mark.parametrize("batch_size", [4, 256])
def test_backed_adata_returns_rows_in_request_order(tmp_path, batch_size):
    """scvi sorts backed minibatches; outputs must still follow the requested order."""
    from hdprovi.model._cohort import collect_u_posterior
    from tests.test_hdprovi_v2 import _make_v2_model

    model, adata = _make_v2_model()
    adata.write_h5ad(tmp_path / "a.h5ad")
    backed = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    model._validate_anndata(backed)
    ascending = np.arange(backed.n_obs)

    for give_z in (False, True):
        latent = model.get_latent_representation(
            adata=backed, indices=BACKED_REQUEST, give_z=give_z, batch_size=batch_size
        )
        ref_latent = model.get_latent_representation(
            adata=backed, indices=ascending, give_z=give_z, batch_size=batch_size
        )
        np.testing.assert_allclose(latent, ref_latent[BACKED_REQUEST], atol=1e-6)

    ref_loc, _ = collect_u_posterior(model, adata=backed, indices=ascending, batch_size=batch_size)
    posterior_loc, _ = collect_u_posterior(model, adata=backed, indices=BACKED_REQUEST, batch_size=batch_size)
    np.testing.assert_allclose(posterior_loc.numpy(), ref_loc.numpy()[BACKED_REQUEST], atol=1e-6)


@pytest.mark.parametrize("batch_size", [4, 256])
def test_backed_counterfactual_outputs_match_in_memory(tmp_path, batch_size):
    """Backed requests follow the request order, and a repeated cell counts per request."""
    from tests.test_hdprovi_v2 import _make_v2_model

    model, adata = _make_v2_model()
    adata.obs["group"] = np.where(np.arange(adata.n_obs) % 2 == 0, "even", "odd")
    adata.write_h5ad(tmp_path / "a.h5ad")
    backed = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    model._validate_anndata(backed)

    rep = model.get_local_sample_representation(backed, indices=BACKED_REQUEST, batch_size=batch_size)
    ref_rep = model.get_local_sample_representation(adata, indices=BACKED_REQUEST, batch_size=batch_size)
    assert list(rep.cell_name.values) == list(adata.obs_names[BACKED_REQUEST])
    np.testing.assert_allclose(rep.values, ref_rep.values, atol=1e-6)

    dist = model.get_local_sample_distances(
        backed, indices=BACKED_REQUEST, batch_size=batch_size, cell_type_key="group"
    )
    ref_dist = model.get_local_sample_distances(
        adata, indices=BACKED_REQUEST, batch_size=batch_size, cell_type_key="group"
    )
    assert list(dist.cell_name.values) == list(adata.obs_names[BACKED_REQUEST])
    np.testing.assert_allclose(dist["cell"].values, ref_dist["cell"].values, atol=1e-6)
    np.testing.assert_allclose(
        dist["group_distances"].sel(group=["even", "odd"]).values,
        ref_dist["group_distances"].sel(group=["even", "odd"]).values,
        atol=1e-6,
    )

    corr = model.get_feature_correlation_matrix(backed, indices=BACKED_REQUEST, n_draws=2, batch_size=batch_size)
    assert np.isfinite(corr.to_numpy()).sum() > 0


# Protein axis order on transfer ------------------------------------------------


def _numpy_protein_model():
    """A model whose protein matrix is numpy, with names in adata.uns."""
    import scvi

    adata = scvi.data.synthetic_iid(n_proteins=4)
    adata.obsm["protein_expression"] = np.asarray(adata.obsm["protein_expression"])
    adata.uns["prot_names"] = ["CD3", "CD4", "CD8", "CD19"]
    adata.obs["sample"] = [f"s{i % 3}" for i in range(adata.n_obs)]
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein_expression",
        protein_names_uns_key="prot_names",
        sample_key="sample",
        batch_key="batch",
    )
    return HDProVI(adata, sample_key="sample", n_latent=3, n_latent_u=2), adata


def test_reordered_protein_names_are_rejected_on_transfer():
    model, adata = _numpy_protein_model()
    other = adata.copy()
    other.obsm["protein_expression"] = adata.obsm["protein_expression"][:, ::-1].copy()
    other.uns["prot_names"] = ["CD19", "CD8", "CD4", "CD3"]
    with pytest.raises(ValueError, match="registered protein"):
        model._validate_anndata(other)


def test_same_protein_order_is_accepted_on_transfer():
    model, adata = _numpy_protein_model()
    model._validate_anndata(adata.copy())


def test_reordered_protein_names_are_rejected_on_load(tmp_path):
    model, adata = _numpy_protein_model()
    model.is_trained_ = True
    model.save(tmp_path / "model", overwrite=True)
    other = adata.copy()
    other.obsm["protein_expression"] = adata.obsm["protein_expression"][:, ::-1].copy()
    other.uns["prot_names"] = ["CD19", "CD8", "CD4", "CD3"]
    with pytest.raises(ValueError, match="registered protein"):
        HDProVI.load(tmp_path / "model", adata=other)
    HDProVI.load(tmp_path / "model", adata=adata.copy())


# Inherited TOTALVI methods ----------------------------------------------------


@pytest.mark.parametrize("transform_batch", [["batch_0", "batch_1"], ["batch_0", "batch_1", "batch_0"]])
def test_normalized_expression_library_size_scales_once(transform_batch):
    """Scale rows sum to 1, so a batch mean scaled by L sums to L per cell."""
    from tests.test_hdprovi_v2 import _make_v2_model

    model, _ = _make_v2_model()
    torch.manual_seed(0)
    unit, _ = model.get_normalized_expression(transform_batch=transform_batch, library_size=1, return_numpy=True)
    torch.manual_seed(0)
    scaled, _ = model.get_normalized_expression(transform_batch=transform_batch, library_size=1000.0, return_numpy=True)
    np.testing.assert_allclose(scaled.sum(1), 1000.0, rtol=1e-4)
    np.testing.assert_allclose(scaled, 1000.0 * unit, rtol=1e-4)


def test_feature_correlation_uses_the_supplied_adata():
    """Correlations come from the passed adata, checked against np.corrcoef by hand."""
    from tests.test_hdprovi_v2 import _make_v2_model

    model, adata = _make_v2_model()
    other = adata[:6].copy()
    n_features = model.summary_stats.n_vars + model.summary_stats.n_proteins

    def fake_denoised(adata=None, indices=None, n_samples=1, **kwargs):
        source = model.adata if adata is None else adata
        values = np.random.default_rng(source.n_obs).gamma(2.0, size=(source.n_obs, n_features))
        rows = values if indices is None else values[np.asarray(indices)]
        return rows[:, :, None]

    model._get_denoised_samples = fake_denoised
    got = model.get_feature_correlation_matrix(
        adata=other, indices=np.arange(1, 6), n_draws=1, correlation_type="pearson"
    )
    values = np.random.default_rng(other.n_obs).gamma(2.0, size=(other.n_obs, n_features))
    np.testing.assert_allclose(got.values, np.corrcoef(values[1:6], rowvar=False), atol=1e-12)


# One-cell samples in the outlier pairs ----------------------------------------

_LOG_NORMAL_D0 = -math.log(0.5) - 0.5 * math.log(2 * math.pi)


def _one_cell_sample_data(u, labels):
    obs = pd.DataFrame({"sample": labels}, index=[f"c{i}" for i in range(len(labels))])
    return ad.AnnData(np.zeros((len(labels), 1), dtype=np.float32), obs=obs)


def test_one_cell_sample_has_no_own_support():
    u = np.array([[0.0], [1.0], [2.0], [5.0], [5.5], [7.0]])
    labels = np.array(["A", "B", "B", "C", "C", "C"])
    out = get_outlier_cell_sample_pairs(
        _OutlierStub(u, labels),
        adata=_one_cell_sample_data(u, labels),
        sample_key="sample",
        subsample_size=None,
        quantile_threshold=0.05,
        batch_size=8,
    )
    assert np.isnan(out["log_probs"].sel(sample="A", cell_name="c0"))
    assert not out["is_admissible"].sel(sample="A", cell_name="c0")
    np.testing.assert_allclose(out["log_probs"].sel(sample="A", cell_name="c1"), _LOG_NORMAL_D0 - 2.0, atol=1e-5)
    pool = _LOG_NORMAL_D0 - 2.0 * np.array([1.0, 1.0, 0.25, 0.25, 2.25])
    expected = np.quantile(pool, 0.05)
    got = float(out["log_probs"].sel(sample="A", cell_name="c1") - out["log_ratios"].sel(sample="A", cell_name="c1"))
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_outlier_pairs_need_one_sample_with_two_cells():
    u = np.array([[0.0], [1.0], [2.0]])
    labels = np.array(["A", "B", "C"])
    with pytest.raises(ValueError, match="at least 2 cells"):
        get_outlier_cell_sample_pairs(
            _OutlierStub(u, labels),
            adata=_one_cell_sample_data(u, labels),
            sample_key="sample",
            subsample_size=None,
            batch_size=8,
        )


def test_knn_warns_for_groups_with_expected_count_below_one():
    """k * n_g / N = 10 * 6 / 406 < 1 for the small group, so a warning names it."""
    from hdprovi.model._cohort import differential_abundance
    from tests.test_da_density_estimator import StubModel

    rng = np.random.default_rng(0)
    sizes = {"s0": 200, "s1": 200, "s2": 3, "s3": 3}
    labels = np.concatenate([[name] * n for name, n in sizes.items()])
    u = rng.normal(size=(labels.size, 2))
    obs = pd.DataFrame(
        {"sample": labels, "size": np.where(np.isin(labels, ["s0", "s1"]), "big", "small")},
        index=[f"c{i}" for i in range(labels.size)],
    )
    adata = ad.AnnData(np.zeros((labels.size, 1), dtype=np.float32), obs=obs)
    with pytest.warns(UserWarning, match=r"size=small"):
        differential_abundance(
            StubModel(u, labels),
            adata=adata,
            sample_key="sample",
            sample_cov_keys=["size"],
            density_estimator="knn",
            k=10,
            omit_original_sample=False,
        )


# Seed combiner settings -------------------------------------------------------


def _seed_pair(**attrs):
    import xarray as xr

    base = {"specified_panel": "p0", "group_key": "condition", "contrast": '["A","B"]', "donor_key": "patient", **attrs}
    first = xr.Dataset({"value": (("draw",), [1.0, 3.0])}, attrs=dict(base))
    second = xr.Dataset({"value": (("draw",), [5.0, 7.0])}, attrs={**base, "random_state": 99})
    return first, second


@pytest.mark.parametrize(
    ("key", "changed"),
    [
        ("specified_panel", "p1"),
        ("group_key", "other_condition"),
        ("contrast", '["B","A"]'),
        ("donor_key", "other_patient"),
    ],
)
def test_seed_combiner_rejects_different_settings(key, changed):
    from hdprovi import combine_hdprovi_seed_results

    first, second = _seed_pair()
    result = combine_hdprovi_seed_results({0: first, 1: second})
    assert result.value_between_seed_mean.item() == 4.0
    assert result.value_between_seed_sd.item() == pytest.approx(8**0.5)
    second.attrs[key] = changed
    with pytest.raises(ValueError, match=key):
        combine_hdprovi_seed_results({0: first, 1: second})


def test_seed_combiner_warns_for_results_without_setting_attrs():
    import xarray as xr

    from hdprovi import combine_hdprovi_seed_results

    old = [
        xr.Dataset({"log_ratio": (("draw",), values)}, attrs={"random_state": seed})
        for seed, values in enumerate(([1.0, 3.0], [5.0, 7.0]))
    ]
    with pytest.warns(UserWarning, match="contrast"):
        result = combine_hdprovi_seed_results({0: old[0], 1: old[1]})
    assert result.log_ratio_between_seed_mean.item() == 4.0


def test_backed_boolean_mask_selects_rows(tmp_path):
    from tests.test_hdprovi_v2 import _make_v2_model

    model, adata = _make_v2_model()
    adata.write_h5ad(tmp_path / "a.h5ad")
    backed = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    model._validate_anndata(backed)
    mask = np.zeros(backed.n_obs, dtype=bool)
    mask[[1, 4, 6]] = True
    got = model.get_latent_representation(adata=backed, indices=mask)
    expected = model.get_latent_representation(adata=backed, indices=[1, 4, 6])
    np.testing.assert_allclose(got, expected, atol=1e-6)


def test_seed_combiner_accepts_an_old_and_a_new_result_with_a_warning():
    import xarray as xr

    from hdprovi import combine_hdprovi_seed_results

    old = xr.Dataset({"v": (("draw",), [1.0, 3.0])})
    new = xr.Dataset(
        {"v": (("draw",), [5.0, 7.0])},
        attrs={"group_key": "", "contrast": "[]", "donor_key": "", "specified_library_size": ""},
    )
    with pytest.warns(UserWarning, match="cannot be compared"):
        result = combine_hdprovi_seed_results({0: old, 1: new})
    assert result.v_between_seed_mean.item() == 4.0


def test_continued_training_runs_in_train_mode(tmp_path):
    """The first, a second and a post-load train() all compute the loss in train mode."""
    from tests.test_hdprovi_v2 import _make_adata as _make_v2_adata

    adata = _make_v2_adata(n_samples=3)
    model = HDProVI(adata, sample_key="sample", n_latent=3, n_latent_u=2)

    def modes_during(fit_model):
        seen = []
        original = type(fit_model.module).loss

        def recording_loss(self, *args, **kwargs):
            seen.append(self.training)
            return original(self, *args, **kwargs)

        fit_model.module.loss = recording_loss.__get__(fit_model.module)
        try:
            fit_model.train(max_epochs=1, accelerator="cpu", train_size=1.0, batch_size=8, early_stopping=False)
        finally:
            del fit_model.module.loss
        return set(seen)

    assert True in modes_during(model)
    assert modes_during(model) == {True}
    model.save(tmp_path / "m", overwrite=True)
    assert modes_during(HDProVI.load(tmp_path / "m", adata=adata)) == {True}


def test_normalized_expression_keeps_request_order_on_backed_data(tmp_path):
    from tests.test_hdprovi_v2 import _make_v2_model

    model, adata = _make_v2_model()
    adata.write_h5ad(tmp_path / "a.h5ad")
    backed = ad.read_h5ad(tmp_path / "a.h5ad", backed="r")
    model._validate_anndata(backed)
    request = [7, 2, 5, 0]
    torch.manual_seed(0)
    reference_rna, reference_protein = model.get_normalized_expression(adata=backed, indices=[0, 2, 5, 7], n_samples=1)
    torch.manual_seed(0)
    rna, protein = model.get_normalized_expression(adata=backed, indices=request, n_samples=1)
    assert list(rna.index) == list(backed.obs_names[request])
    np.testing.assert_allclose(protein.values, reference_protein.loc[backed.obs_names[request]].values, rtol=1e-5)


def test_feature_correlation_log_transform_runs():
    from tests.test_hdprovi_v2 import _make_v2_model

    model, adata = _make_v2_model()
    corr = model.get_feature_correlation_matrix(adata=adata, n_draws=2, log_transform=True)
    n_features = model.summary_stats.n_vars + model.summary_stats.n_proteins
    assert corr.shape == (n_features, n_features)


@pytest.mark.parametrize("bad", [True, -1, 2**32, 1.5, "1"])
def test_counterfactual_random_state_must_be_a_32_bit_integer(bad):
    with pytest.raises(ValueError, match="random_state"):
        _validate_random_state(bad)


def test_counterfactual_random_state_accepts_numpy_integers():
    _validate_random_state(np.int64(2**32 - 1))
    _validate_random_state(0)


def test_missing_protein_names_warn_on_transfer():
    model, adata = _numpy_protein_model()
    other = adata.copy()
    del other.uns["prot_names"]
    with pytest.warns(UserWarning, match="protein axis order cannot be checked"):
        model._validate_anndata(other)


def test_local_sample_distances_reject_missing_group_labels():
    model, adata = _numpy_protein_model()
    adata.obs["group"] = pd.Series(["a", None] * (adata.n_obs // 2), index=adata.obs_names)
    model.is_trained_ = True
    with pytest.raises(ValueError, match="missing labels"):
        model.get_local_sample_distances(adata=adata, cell_type_key="group")


def test_seed_combiner_warns_for_entries_nan_in_some_seeds():
    import xarray as xr

    from hdprovi import combine_hdprovi_seed_results

    first = xr.Dataset({"value": (("draw", "cell"), [[1.0, np.nan], [3.0, np.nan]])})
    second = xr.Dataset({"value": (("draw", "cell"), [[5.0, 2.0], [7.0, 4.0]])})
    with pytest.warns(UserWarning, match=r"value \(1\)"):
        result = combine_hdprovi_seed_results({0: first, 1: second})
    np.testing.assert_allclose(result.value_between_seed_mean.values, [4.0, 3.0])


def test_admissibility_rows_align_by_name_not_position():
    import xarray as xr

    model, adata = _numpy_protein_model()
    samples = list(model.sample_order)
    cells = list(adata.obs_names[:2])
    expected = np.array([[True, False, True], [False, True, True]])
    frame = pd.DataFrame(expected, index=cells, columns=samples)
    frame = frame.iloc[::-1, ::-1]
    frame.loc[str(adata.obs_names[5])] = False
    mask = xr.DataArray(
        frame.to_numpy().T,
        dims=("sample", "cell_name"),
        coords={"sample": list(frame.columns), "cell_name": list(frame.index)},
    )
    np.testing.assert_array_equal(model._admissibility_rows(mask, cells), expected)


def test_knn_is_silent_when_every_expected_count_is_above_one():
    """k * n_g / N = 70 * 6 / 406 = 1.03 for the small group: no warning."""
    from hdprovi.model._cohort import differential_abundance
    from tests.test_da_density_estimator import StubModel

    rng = np.random.default_rng(0)
    sizes = {"s0": 200, "s1": 200, "s2": 3, "s3": 3}
    labels = np.concatenate([[name] * n for name, n in sizes.items()])
    obs = pd.DataFrame(
        {"sample": labels, "size": np.where(np.isin(labels, ["s0", "s1"]), "big", "small")},
        index=[f"c{i}" for i in range(labels.size)],
    )
    adata = ad.AnnData(np.zeros((labels.size, 1), dtype=np.float32), obs=obs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        differential_abundance(
            StubModel(rng.normal(size=(labels.size, 2)), labels),
            adata=adata,
            sample_key="sample",
            sample_cov_keys=["size"],
            density_estimator="knn",
            k=70,
            omit_original_sample=False,
        )
    assert not [w for w in caught if "knn group scores" in str(w.message)]
