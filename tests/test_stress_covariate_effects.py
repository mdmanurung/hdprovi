"""get_sample_covariate_effects returns NaN for protein effects that a partial panel cannot identify.

Panel of the ``synthetic_mixed_panel_mudata`` fixture: S_0, S_1 measure P_0..P_9;
S_2, S_3 measure P_0..P_5; S_4, S_5 are RNA-only.
"""

from __future__ import annotations

import numpy as np
import pytest

from hdprovi import HDProVI
from tests.test_mudata_and_partial_panels import _estimate_mixed_panel_ambient

FULL_ONLY = [f"P_{i}" for i in range(6, 10)]  # measured by S_0, S_1 only
SHARED = [f"P_{i}" for i in range(6)]  # measured by S_0..S_3


@pytest.fixture
def model_and_mdata(synthetic_mixed_panel_mudata):
    mdata = synthetic_mixed_panel_mudata["mdata"]
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    model = HDProVI(
        mdata,
        sample_key="sample",
        protein_noise_model="ambient_isotype",
        ambient_profile=_estimate_mixed_panel_ambient(synthetic_mixed_panel_mudata),
        isotype_names=synthetic_mixed_panel_mudata["isotype_names"],
        measured_proteins_by_sample=synthetic_mixed_panel_mudata["measured_by_sample"],
        n_latent=6,
        n_latent_u=6,
        n_latent_sample=4,
    )
    model.train(max_epochs=1, accelerator="cpu", batch_size=64)
    return model, mdata


def _effects(model, mdata, levels_by_donor, **kwargs):
    """Covariate effects of ``arm``, given one level per donor S_0..S_5."""
    level = {f"S_{i}": v for i, v in enumerate(levels_by_donor)}
    for obs in (mdata.obs, mdata.mod["rna"].obs):
        obs["arm"] = mdata.mod["rna"].obs["sample"].astype(str).map(level).to_numpy()
    return model.get_sample_covariate_effects(mdata, sample_cov_keys="arm", include_features=True, **kwargs)


# The first level in sorted order is the reference, so the two cases put the unmeasured
# level on the dummy column (all zero) and on the intercept (dummy column all one).
@pytest.mark.parametrize(("full", "partial"), [("full", "partial"), ("z_full", "a_partial")])
def test_level_without_measured_donor_is_nan(model_and_mdata, full, partial):
    model, mdata = model_and_mdata
    levels = [full, full, partial, partial, partial, partial]
    eff = _effects(model, mdata, levels, cell_type_key="cell_type")

    beta = eff["protein_native_log2_beta"]
    assert np.isnan(beta.sel(protein=FULL_ONLY).values).all()
    assert np.isfinite(beta.sel(protein=SHARED).values).all()
    for name in ("rna_log2_beta", "beta", "effect_size"):
        assert np.isfinite(eff[name].values).all()

    imputed = _effects(model, mdata, levels, impute_unmeasured=True)
    assert np.isfinite(imputed["protein_native_log2_beta"].values).all()


def test_only_the_unmeasured_level_of_three_is_nan(model_and_mdata):
    model, mdata = model_and_mdata
    beta = _effects(model, mdata, ["a", "b", "a", "b", "c", "c"])["protein_native_log2_beta"].sel(protein=SHARED)

    assert np.isnan(beta.sel(covariate="arm[c]").values).all()
    assert np.isfinite(beta.sel(covariate="arm[b]").values).all()


def test_unmeasured_reference_level_makes_every_contrast_nan(model_and_mdata):
    model, mdata = model_and_mdata
    beta = _effects(model, mdata, ["b", "c", "b", "c", "a", "a"])["protein_native_log2_beta"]

    assert np.isnan(beta.sel(protein=SHARED).values).all()
