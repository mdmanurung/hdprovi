"""Core HDProVI v2/v3 helper builders and seed-ensemble aggregation tests."""

from __future__ import annotations

import numpy as np
import pytest
import scvi
import xarray as xr

from hdprovi import HDProVI, combine_hdprovi_seed_results


def _make_adata(n_samples: int = 3):
    adata = scvi.data.synthetic_iid(
        batch_size=4,
        n_genes=5,
        n_proteins=3,
        n_regions=2,
        n_batches=2,
        n_labels=2,
    )
    adata.obs["sample"] = np.asarray([f"sample_{index % n_samples}" for index in range(adata.n_obs)])
    HDProVI.setup_anndata(
        adata,
        protein_expression_obsm_key="protein_expression",
        sample_key="sample",
        batch_key="batch",
    )
    return adata


def _make_v2_model():
    adata = _make_adata(n_samples=3)
    model = HDProVI(
        adata,
        sample_key="sample",
        n_latent=3,
        n_latent_u=2,
    )
    model.is_trained_ = True
    return model, adata


def test_combine_hdprovi_seed_results_rejects_mismatched_estimand_attrs():
    """Seeds with different protein noise models must not share one between-seed SD."""
    first = xr.Dataset(
        {"value": (("draw", "cell_name"), np.ones((2, 2), dtype=np.float32))},
        coords={"draw": [0, 1], "cell_name": ["a", "b"]},
        attrs={
            "schema_version": "test-schema",
            "protein_noise_model": "ambient_isotype",
            "random_state": 1,
        },
    )
    same = first.copy(deep=True)
    same.attrs["random_state"] = 2
    combine_hdprovi_seed_results({0: first, 1: same})

    other = first.copy(deep=True)
    other.attrs["protein_noise_model"] = "totalvi"
    with pytest.raises(ValueError, match="different estimands"):
        combine_hdprovi_seed_results({0: first, 1: other})


def test_combine_hdprovi_seed_results_separates_draw_and_seed_uncertainty():
    """Seed aggregation retains draws and never pools uncertainty sources."""
    first = xr.Dataset(
        {
            "value": (
                ("draw", "cell_name"),
                np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            ),
            "support": ("cell_name", np.asarray([True, False])),
        },
        coords={"draw": [0, 1], "cell_name": ["a", "b"]},
        attrs={"schema_version": "test-schema"},
    )
    second = first.copy(deep=True)
    second["value"] = second["value"] + 4.0

    result = combine_hdprovi_seed_results({11: second, 3: first})
    assert result.training_seed.to_numpy().tolist() == [3, 11]
    assert result["value"].dims == ("training_seed", "draw", "cell_name")
    np.testing.assert_allclose(
        result["value_within_seed_posterior_mean"],
        result["value"].mean("draw"),
    )
    np.testing.assert_allclose(
        result["value_within_seed_posterior_sd"],
        result["value"].std("draw", ddof=1),
    )
    np.testing.assert_allclose(
        result["value_between_seed_mean"],
        result["value_within_seed_posterior_mean"].mean("training_seed"),
    )
    np.testing.assert_allclose(
        result["value_between_seed_sd"],
        result["value_within_seed_posterior_mean"].std(
            "training_seed",
            ddof=1,
        ),
    )
    assert "draw" in result.dims
    assert result.attrs["uncertainty_separation"] == (
        "within-seed posterior draws and between-seed training variation are reported separately and never pooled"
    )

    with pytest.raises(ValueError, match="non-empty"):
        combine_hdprovi_seed_results({})


def test_da_always_warns(monkeypatch):
    """Every descriptive DA call emits a UserWarning."""
    model, _ = _make_v2_model()

    class Sentinel:
        def __init__(self):
            self.attrs = {}

    sentinel = Sentinel()
    monkeypatch.setattr(
        "hdprovi.model._hdprovi._differential_abundance",
        lambda *args, **kwargs: sentinel,
    )
    with pytest.warns(UserWarning, match="descriptive, non-inferential"):
        assert model.differential_abundance(sample_cov_keys=["sample"]) is sentinel
    with pytest.warns(UserWarning, match="descriptive, non-inferential"):
        assert model.differential_abundance() is sentinel


def _draws_dataset(draws, random_state):
    attrs = {"schema_version": "test-schema"}
    if random_state is not None:
        attrs["random_state"] = random_state
    return xr.Dataset(
        {"value": (("draw", "cell_name"), np.asarray(draws, dtype=np.float32).reshape(-1, 1))},
        coords={"draw": [0, 1], "cell_name": ["a"]},
        attrs=attrs,
    )


def test_combine_hdprovi_seed_results_corrected_sd_is_nan_for_a_shared_draw_stream():
    """Seeds drawn with one random_state share draw noise, so the draw correction does not apply."""
    first = _draws_dataset([1.0, 3.0], random_state=7)
    second = _draws_dataset([2.0, 4.0], random_state=7)
    with pytest.warns(UserWarning, match="share one random_state"):
        result = combine_hdprovi_seed_results({0: first, 1: second})
    np.testing.assert_allclose(result["value_between_seed_sd"], 1.0 / np.sqrt(2.0), rtol=1e-6)
    assert np.isnan(result["value_between_seed_sd_draw_corrected"]).all()


def test_combine_hdprovi_seed_results_corrected_sd_is_kept_for_independent_streams():
    first = _draws_dataset([1.0, 3.0], random_state=7)
    second = _draws_dataset([2.0, 4.0], random_state=8)
    result = combine_hdprovi_seed_results({0: first, 1: second})
    np.testing.assert_allclose(result["value_between_seed_sd_draw_corrected"], 0.0, atol=1e-7)
    third = _draws_dataset([10.0, 12.0], random_state=9)
    wide = combine_hdprovi_seed_results({0: first, 1: third})
    np.testing.assert_allclose(wide["value_between_seed_sd_draw_corrected"], np.sqrt(39.5), rtol=1e-6)
