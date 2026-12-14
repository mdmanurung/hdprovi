"""differential_abundance keeps sample labels when a covariate name clashes with an output dimension."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from hdprovi.model._cohort import differential_abundance
from tests.test_da_density_estimator import StubModel

SAMPLE_ORDER = ["s0", "s1", "s2", "s3"]
APPEARANCE_ORDER = ["s2", "s0", "s3", "s1"]


def _cohort(n_per_sample=20, seed=0):
    """Well separated samples whose first appearance in obs differs from ``sample_order``."""
    rng = np.random.default_rng(seed)
    names = np.repeat(APPEARANCE_ORDER, n_per_sample)
    shift = np.array([SAMPLE_ORDER.index(name) for name in names], dtype=float)
    u = rng.normal(size=(len(names), 2)) + shift[:, None]
    cond = {"s0": "a", "s1": "a", "s2": "b", "s3": "b"}
    obs = pd.DataFrame(
        {"sample": names, "donor": names, "cond": [cond[n] for n in names]},
        index=[f"c{i}" for i in range(len(names))],
    )
    adata = ad.AnnData(np.zeros((len(names), 1), dtype=np.float32), obs=obs)
    model = StubModel(u, names)
    model.sample_order = list(SAMPLE_ORDER)
    return model, adata


@pytest.mark.parametrize("estimator", ["posterior", "knn"])
def test_sample_key_as_covariate_keeps_sample_labels(estimator):
    model, adata = _cohort()
    kwargs = {
        "adata": adata,
        "sample_key": "sample",
        "omit_original_sample": False,
        "density_estimator": estimator,
        "knn_k": 10,
    }
    plain = differential_abundance(model, **kwargs)
    da = differential_abundance(model, sample_cov_keys=["sample"], compute_log_enrichment=True, **kwargs)

    assert da["sample"].values.tolist() == SAMPLE_ORDER
    np.testing.assert_allclose(da["log_probs"].values, plain["log_probs"].values)
    # A group that is one sample scores like that sample, looked up by name.
    for name in SAMPLE_ORDER:
        np.testing.assert_allclose(
            da["sample_log_probs"].sel(sample=name).values, plain["log_probs"].sel(sample=name).values
        )
    assert da["sample_enrichment"].values.tolist() == SAMPLE_ORDER


@pytest.mark.parametrize("name", ["sample", "cell_name"])
def test_covariate_named_like_an_output_dimension_is_refused(name):
    model, adata = _cohort()
    # One value per donor, so the sizes match and xarray would relabel without an error.
    adata.obs["covariate_ids"] = "id_" + adata.obs["donor"]
    adata.obs[name] = adata.obs.pop("covariate_ids")
    with pytest.raises(ValueError, match="output dimension"):
        differential_abundance(model, adata=adata, sample_key="donor", sample_cov_keys=[name])


def test_covariate_named_like_an_enrichment_dimension_is_refused():
    model, adata = _cohort()
    adata.obs["cond_enrichment"] = adata.obs["cond"].map({"a": "low", "b": "high"})
    with pytest.raises(ValueError, match="output dimension"):
        differential_abundance(
            model,
            adata=adata,
            sample_key="donor",
            sample_cov_keys=["cond", "cond_enrichment"],
            compute_log_enrichment=True,
        )
