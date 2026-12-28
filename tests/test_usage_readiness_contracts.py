"""Contract tests for count validation, sample metadata, DA order, and latent API."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest
import scvi
import xarray as xr
from scipy import sparse

from hdprovi import HDProVI
from hdprovi._contracts import (
    validate_count_matrix,
    validate_sample_metadata,
)


def _adata(*, labels: bool = False):
    adata = scvi.data.synthetic_iid()
    adata.obs["sample"] = np.asarray(
        [f"donor_{i % 4}" for i in range(adata.n_obs)],
        dtype=object,
    )
    if labels:
        adata.obs["cell_type"] = np.asarray(
            ["T" if i % 2 else "B" for i in range(adata.n_obs)],
            dtype=object,
        )
    return adata


def _setup(adata, *, labels: bool = False):
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein_expression",
        sample_key="sample",
        batch_key="batch",
        labels_key="cell_type" if labels else None,
    )


@pytest.mark.parametrize("prior", ["standard", "mog"])
def test_supported_u_priors_construct_cleanly(prior):
    adata = _adata()
    _setup(adata)
    model = HDProVI(adata, sample_key="sample", u_prior=prior)
    assert model.module.u_prior_type == prior


@pytest.mark.parametrize("bad_prior", ["vamp", "unknown"])
def test_unsupported_u_prior_raises(bad_prior):
    adata = _adata()
    _setup(adata)
    with pytest.raises(ValueError, match="u_prior"):
        HDProVI(adata, sample_key="sample", u_prior=bad_prior)


@pytest.mark.parametrize(
    ("modality", "storage", "bad_value", "match"),
    [
        ("rna", "dense", np.nan, "non-finite"),
        ("rna", "dense", -1.0, "negative"),
        ("rna", "dense", 0.5, "non-integer-like"),
        ("rna", "sparse", np.inf, "non-finite"),
        ("protein", "dense", np.nan, "non-finite"),
        ("protein", "sparse", -1.0, "negative"),
        ("protein", "dataframe", 0.25, "non-integer-like"),
    ],
)
def test_setup_exhaustively_rejects_hidden_bad_counts_before_mutation(
    modality,
    storage,
    bad_value,
    match,
):
    adata = _adata()
    key = "protein_expression"
    source = np.asarray(
        adata.X if modality == "rna" else adata.obsm[key],
        dtype=np.float64,
    ).copy()
    source[-1, -1] = bad_value
    if storage == "sparse":
        source = sparse.csr_matrix(source)
    elif storage == "dataframe":
        source = pd.DataFrame(
            source,
            index=adata.obs_names,
            columns=[f"protein_{i}" for i in range(source.shape[1])],
        )
    if modality == "rna":
        adata.X = source
    else:
        adata.obsm[key] = source

    assert "_indices" not in adata.obs
    with pytest.raises(ValueError, match=match):
        _setup(adata)
    assert "_indices" not in adata.obs


@pytest.mark.parametrize("modality", ["rna", "protein"])
def test_setup_rejects_complex_count_dtypes_before_mutation(modality):
    adata = _adata()
    key = "protein_expression"
    source = np.asarray(
        adata.X if modality == "rna" else adata.obsm[key],
        dtype=np.complex128,
    ).copy()
    source[-1, -1] = 1.0 + 9.0j
    if modality == "rna":
        adata.X = source
    else:
        adata.obsm[key] = source

    assert "_indices" not in adata.obs
    with pytest.raises(ValueError, match="real-valued raw counts"):
        _setup(adata)
    assert "_indices" not in adata.obs


@pytest.mark.parametrize("modality", ["rna", "protein"])
def test_setup_rejects_object_count_dtypes_before_mutation(modality):
    adata = _adata()
    key = "protein_expression"
    source = np.asarray(
        adata.X if modality == "rna" else adata.obsm[key],
        dtype=object,
    ).copy()
    source[-1, -1] = "not-a-count"
    if modality == "rna":
        adata.X = source
    else:
        adata.obsm[key] = source

    assert "_indices" not in adata.obs
    with pytest.raises(ValueError, match="real numeric dtype"):
        _setup(adata)
    assert "_indices" not in adata.obs


def test_chunked_count_validator_finds_last_value(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "counts.h5"
    with h5py.File(path, "w") as handle:
        dataset = handle.create_dataset("counts", shape=(2050, 3), dtype="f4", chunks=(64, 3))
        dataset[...] = 0.0
        dataset[-1, -1] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            validate_count_matrix(dataset, name="backed RNA", chunk_size=128)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        ("missing_column", KeyError),
        ("null_sample", ValueError),
        ("null_covariate", ValueError),
        ("conflicting_covariate", ValueError),
        ("conflicting_donor", ValueError),
        ("unknown_subset", ValueError),
        ("duplicate_subset", ValueError),
        ("empty_subset", ValueError),
    ],
)
def test_sample_metadata_contract_refuses_ambiguous_inputs(mutation, error):
    obs = pd.DataFrame(
        {
            "sample": ["s0", "s0", "s1", "s1"],
            "condition": ["a", "a", "b", "b"],
            "donor": ["d0", "d0", "d1", "d1"],
        }
    )
    subset = ["s0"]
    covariates = ["condition"]
    if mutation == "missing_column":
        covariates = ["missing"]
    elif mutation == "null_sample":
        obs.loc[3, "sample"] = None
    elif mutation == "null_covariate":
        obs.loc[1, "condition"] = None  # in the analysed sample; excluded samples are not checked
    elif mutation == "conflicting_covariate":
        obs.loc[1, "condition"] = "b"
    elif mutation == "conflicting_donor":
        obs.loc[1, "donor"] = "d1"
    elif mutation == "unknown_subset":
        subset = ["missing"]
    elif mutation == "duplicate_subset":
        subset = ["s0", "s0"]
    elif mutation == "empty_subset":
        subset = []

    with pytest.raises(error):
        validate_sample_metadata(
            obs,
            sample_key="sample",
            covariate_keys=covariates,
            donor_key="donor",
            sample_subset=subset,
            authoritative_order=["s0", "s1"],
        )


def test_sample_subset_preserves_declared_order():
    obs = pd.DataFrame(
        {
            "sample": ["s0", "s0", "s1", "s1", "s2", "s2"],
            "condition": ["a", "a", "b", "b", "a", "a"],
            "donor": ["d0", "d0", "d1", "d1", "d2", "d2"],
        }
    )
    selected, info = validate_sample_metadata(
        obs,
        sample_key="sample",
        covariate_keys=["condition"],
        donor_key="donor",
        sample_subset=["s2", "s0"],
        authoritative_order=["s0", "s1", "s2"],
    )
    assert selected == ["s2", "s0"]
    assert info.index.tolist() == ["s2", "s0"]


def test_da_is_descriptive_and_uses_validated_declared_order(monkeypatch):
    adata = _adata()
    adata.obs["condition"] = np.where(
        adata.obs["sample"].isin(["donor_0", "donor_1"]),
        "a",
        "b",
    )
    _setup(adata)
    model = HDProVI(adata, sample_key="sample")
    captured = {}

    def fake_da(*args, **kwargs):
        captured.update(kwargs)
        return xr.Dataset()

    monkeypatch.setattr("hdprovi.model._hdprovi._differential_abundance", fake_da)
    with pytest.warns(UserWarning, match="descriptive, non-inferential"):
        result = model.differential_abundance(
            sample_cov_keys=["condition"],
            sample_subset=["donor_2", "donor_0"],
        )
    assert captured["validated_sample_order"] == ["donor_2", "donor_0"]
    assert result.attrs["interpretation"] == "descriptive_non_inferential"
    assert result.attrs["biological_inference_supported"] is False


def test_latent_return_contract_documents_non_isomorphic_shapes():
    doc = inspect.getdoc(HDProVI.get_latent_representation)
    assert "(n_obs, n_latent)" in doc
    assert "(n_obs, n_latent_u)" in doc
