"""Regression tests for the cohort-statistics fixes of the v2.0.0 reviews (2026-12-15)."""

from __future__ import annotations

import warnings

import mudata
import numpy as np
import pandas as pd
import pytest
import scvi
from anndata import AnnData

import hdprovi.model._cohort as cohort
from hdprovi import HDProVI, check_design
from hdprovi.model._cohort import collect_u_posterior, sample_divergence
from hdprovi.model._cohort_v2 import _gaussian_kl, decompose_sample_divergence, procrustes_mds_stability

from .conftest import _build_multidonor_citeseq


@pytest.fixture(scope="module")
def fitted():
    scvi.settings.seed = 0
    adata = _build_multidonor_citeseq(seed=42)["adata"].copy()
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=6, n_latent_u=4)
    model.train(max_epochs=4, accelerator="cpu", batch_size=64)
    return model, adata


def _obs_table() -> pd.DataFrame:
    rows = [
        {"sample": f"s{i}", "donor": f"d{i}", "cond": "A" if i < 4 else "B", "batch": f"b{i % 2}"}
        for i in range(8)
        for _ in range(3)
    ]
    return pd.DataFrame(rows, index=[f"c{i}" for i in range(24)])


# differential_abundance_test(sample_subset=) ---------------------------------------


def test_da_test_sample_subset_scores_only_the_subset_cells(fitted):
    model, adata = fitted
    subset = ["S_0", "S_1", "S_2", "S_4", "S_5", "S_6"]
    result = model.differential_abundance_test(
        "condition", "cell_type", k=10, min_samples_per_group=3, sample_subset=subset
    )
    in_subset = adata.obs["sample"].isin(subset)
    expected = adata.obs.loc[in_subset, "cell_type"].astype(str).value_counts()
    assert result["n_cells"].to_dict() == expected.to_dict()


# get_sample_embedding(n_bootstrap=) ---------------------------------------------


def test_stability_bootstrap_uses_the_cells_behind_the_divergence(fitted):
    model, adata = fitted
    idx = np.flatnonzero(adata.obs["cell_type"].to_numpy() == "T_cell")
    div = model.get_sample_divergence(adata, indices=idx, density_estimator="knn", k=5)
    via_divergence = model.get_sample_embedding(div, n_bootstrap=3)
    via_kwargs = model.get_sample_embedding(adata=adata, indices=idx, density_estimator="knn", k=5, n_bootstrap=3)
    stab_d = via_divergence.attrs["procrustes_stability"]
    stab_k = via_kwargs.attrs["procrustes_stability"]
    assert stab_d["procrustes_correlation_mean"] == stab_k["procrustes_correlation_mean"]
    np.testing.assert_array_equal(via_divergence["displacement_sd"], via_kwargs["displacement_sd"])


def test_stability_bootstrap_applies_max_cells_per_sample(fitted):
    model, adata = fitted
    div = model.get_sample_divergence(adata, density_estimator="knn", k=5, max_cells_per_sample=30, random_state=3)
    cells = np.asarray(div.attrs["cell_names"])
    assert cells.size == 8 * 30
    emb = model.get_sample_embedding(div, n_bootstrap=3)
    pos = adata.obs_names.get_indexer(cells)
    z = model.get_latent_representation(adata, indices=pos, give_mean=True, give_z=True)
    expected = procrustes_mds_stability(
        z,
        adata.obs["sample"].to_numpy()[pos],
        samples=list(emb.index),
        base_coords=emb[["MDS1", "MDS2"]].to_numpy(),
        n_boot=3,
        density_estimator="knn",
        dist_metric="KL",
        k=5,
        random_state=0,
        n_draws=int(div.attrs["n_draws"]),
        num_components=div.attrs["num_components"],
        gmm_model="full",
    )
    assert emb.attrs["procrustes_stability"]["procrustes_correlation_mean"] == expected["procrustes_correlation_mean"]


def test_stability_bootstrap_refuses_a_divergence_without_its_cells(fitted):
    model, adata = fitted
    div = model.get_sample_divergence(adata, density_estimator="knn", k=5)
    div.attrs.pop("cell_names")
    with pytest.raises(ValueError, match="cell_names"):
        model.get_sample_embedding(div, n_bootstrap=3)


def test_embedding_with_no_usable_sample_raises_a_clear_error(fitted):
    model, adata = fitted
    with pytest.raises(ValueError, match="No sample is left"):
        model.get_sample_embedding(adata=adata, density_estimator="knn", k=5, min_cells=10_000)


# check_design / validate_sample_metadata -----------------------------------------


def test_check_design_ignores_excluded_samples():
    obs = _obs_table()
    obs.loc[obs["sample"] == "s7", "cond"] = np.nan
    obs.loc[obs.index[-1], "batch"] = "b9"  # batch varies within the excluded sample
    kept = [f"s{i}" for i in range(7)]
    result = check_design(obs, sample_key="sample", covariate_keys="cond", batch_key="batch", sample_subset=kept)
    assert result.loc[0, "n_samples"] == 7


def test_check_design_accepts_keys_equal_to_the_sample_key():
    obs = _obs_table()
    by_donor = check_design(obs, sample_key="sample", covariate_keys="cond", donor_key="sample")
    assert by_donor.loc[0, "n_donors"] == 8
    by_lane = check_design(obs, sample_key="sample", covariate_keys="cond", batch_key="sample")
    assert by_lane.loc[0, "n_samples"] == 8


# sample_divergence(dist_metric="JS") --------------------------------------------


def test_negative_knn_js_divergences_are_clipped_with_a_warning(monkeypatch):
    # The plug-in estimator gave -0.38 on a real cohort; fix the value to test the guard.
    monkeypatch.setattr(cohort, "_knn_js", lambda x, y, k: -0.38)
    x = np.random.default_rng(0).normal(size=(60, 3))
    ids = np.repeat(["a", "b", "c"], 20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values, _ = sample_divergence(x, ids, density_estimator="knn", dist_metric="JS", k=5)
    np.testing.assert_array_equal(values, np.zeros((3, 3)))
    assert any("3 sample pairs have a negative Jensen-Shannon" in str(w.message) for w in caught)


# decompose_sample_divergence(ridge=) ----------------------------------------------


def _decompose_inputs():
    rng = np.random.default_rng(1)
    emb = np.vstack([rng.normal(size=(60, 4)) * 0.01 + i * 0.002 for i in range(2)])
    sids = np.repeat(["s0", "s1"], 60)
    cts = np.tile(np.repeat(["T", "B"], 30), 2)
    return emb, sids, cts


def test_decompose_exposes_the_gaussian_ridge():
    emb, sids, cts = _decompose_inputs()
    default = decompose_sample_divergence(emb, sids, cts, method="gaussian")
    explicit = decompose_sample_divergence(emb, sids, cts, method="gaussian", ridge=1e-4)
    wider = decompose_sample_divergence(emb, sids, cts, method="gaussian", ridge=1e-2)
    np.testing.assert_array_equal(default["cell_state"].values, explicit["cell_state"].values)
    assert default.attrs["ridge"] == 1e-4
    assert wider["cell_state"].values[0, 1] < default["cell_state"].values[0, 1]
    with pytest.raises(ValueError, match="ridge"):
        decompose_sample_divergence(emb, sids, cts, method="gaussian", ridge=-1.0)


def test_decompose_method_passes_the_ridge(fitted):
    model, adata = fitted
    dec = model.decompose_sample_divergence("cell_type", adata=adata, method="gaussian", ridge=1e-2)
    assert dec.attrs["ridge"] == 1e-2


def test_gaussian_kl_with_a_singular_covariance_is_nan_not_zero():
    x = np.column_stack([np.arange(10.0), np.zeros(10)])
    y = x + 1.0
    with pytest.warns(UserWarning, match="singular"):
        value = _gaussian_kl(x, y, reg=0.0)
    assert np.isnan(value)


# export_pseudobulk ----------------------------------------------------------------


def test_empty_pseudobulk_group_keeps_the_sample_covariate_columns(fitted):
    model, _ = fitted
    pb = model.export_pseudobulk(cell_type_key="cell_type", min_cells=25)
    for obj in pb.values():
        assert obj.n_obs == 0
        assert {"condition", "batch"} <= set(obj.obs.columns)


def test_pseudobulk_obs_columns_do_not_overwrite_computed_columns(fitted):
    model, adata = fitted
    other = adata.copy()
    other.obs["n_cells"] = 999
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pb = model.export_pseudobulk(other, cell_type_key="cell_type", min_cells=5)
    assert (pb["T_cell"].obs["n_cells"] == 20).all()
    assert any("'n_cells'" in str(w.message) for w in caught)


# update_sample_info, get_aggregated_posterior --------------------------------------


def test_update_sample_info_follows_sample_order_for_a_categorical_column(fitted):
    model, adata = fitted
    other = adata.copy()
    other.obs["sample"] = other.obs["sample"].cat.reorder_categories(other.obs["sample"].cat.categories[::-1])
    info = model.update_sample_info(other)
    assert [str(s) for s in info["sample"]] == [str(s) for s in model.sample_order]


def test_aggregated_posterior_keeps_the_requested_cells(fitted):
    model, adata = fitted
    rows = np.flatnonzero(adata.obs["sample"].to_numpy() == "S_1")[::-1]
    request = np.concatenate([rows, [0]])  # cell 0 belongs to S_0 and is left out
    ap = model.get_aggregated_posterior(sample="S_1", indices=request)
    loc, _ = collect_u_posterior(model, adata=adata, indices=rows)
    np.testing.assert_allclose(ap.component_distribution.base_dist.loc.numpy(), loc.numpy())
    with pytest.raises(IndexError, match="indices"):
        model.get_aggregated_posterior(sample="S_1", indices=[adata.n_obs + 5])


# argument validation ---------------------------------------------------------------


def test_sample_group_test_refuses_divergence_arguments_with_a_divergence(fitted):
    model, adata = fitted
    div = model.get_sample_divergence(adata, density_estimator="knn", k=5)
    with pytest.raises(ValueError, match="n_permutation"):
        model.sample_group_test("condition", divergence=div, n_permutation=5, min_samples_per_group=4)


def test_wrong_length_mask_is_refused(fitted):
    model, adata = fitted
    with pytest.raises(ValueError, match="Boolean indices have length 10"):
        model.get_latent_representation(adata, indices=np.ones(10, dtype=bool))


def test_local_sample_distances_reads_groupby_from_mudata_modalities():
    scvi.settings.seed = 0
    adata = _build_multidonor_citeseq(seed=42)["adata"]
    rna = AnnData(adata.layers["counts"].copy(), obs=adata.obs.copy(), var=adata.var.copy())
    rna.layers["counts"] = rna.X.copy()
    prot_df = adata.obsm["protein"]
    prot = AnnData(prot_df.to_numpy(), obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=prot_df.columns))
    prot.layers["counts"] = prot.X.copy()
    mdata = mudata.MuData({"rna": rna, "prot": prot})
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna"},
    )
    model = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=3)
    model.train(max_epochs=1, accelerator="cpu", batch_size=128)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = model.get_local_sample_distances(mdata, cell_type_key="cell_type", keep_cell=False)
    assert out["cell_type_distances"].shape == (3, 8, 8)
