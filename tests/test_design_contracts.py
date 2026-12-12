"""Phase 0 contract tests for v2.0 constants, exceptions, check_design, and synthetic fixtures."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scvi import REGISTRY_KEYS

from hdprovi._constants import (
    CHECKPOINT_VERSION,
    HDPROVI_REGISTRY_KEYS,
    STATE_AMBIENT_RATES_KEY,
    STATE_CHECKPOINT_VERSION_KEY,
    STATE_FEATURE_DIGEST_KEY,
    STATE_ISOTYPE_MASK_KEY,
    STATE_PROTEIN_MASK_KEY,
)
from hdprovi._contracts import check_design
from hdprovi._exceptions import (
    AmbientProfileError,
    CheckpointMigrationError,
    FeatureMismatchError,
    HDProVIError,
    MaskConfigurationError,
)


def test_v2_constants_and_exception_hierarchy():
    assert HDPROVI_REGISTRY_KEYS.X_KEY == REGISTRY_KEYS.X_KEY
    assert HDPROVI_REGISTRY_KEYS.PROTEIN_EXP_KEY == REGISTRY_KEYS.PROTEIN_EXP_KEY
    assert HDPROVI_REGISTRY_KEYS.BATCH_KEY == REGISTRY_KEYS.BATCH_KEY
    assert HDPROVI_REGISTRY_KEYS.SAMPLE_KEY == REGISTRY_KEYS.SAMPLE_KEY == "sample"
    assert HDPROVI_REGISTRY_KEYS.LABELS_KEY == REGISTRY_KEYS.LABELS_KEY
    assert HDPROVI_REGISTRY_KEYS.CAT_COVS_KEY == REGISTRY_KEYS.CAT_COVS_KEY
    assert HDPROVI_REGISTRY_KEYS.CONT_COVS_KEY == REGISTRY_KEYS.CONT_COVS_KEY
    assert HDPROVI_REGISTRY_KEYS.SIZE_FACTOR_KEY == REGISTRY_KEYS.SIZE_FACTOR_KEY
    assert HDPROVI_REGISTRY_KEYS.INDICES_KEY == REGISTRY_KEYS.INDICES_KEY == "ind_x"
    assert HDPROVI_REGISTRY_KEYS.IND_X_KEY == REGISTRY_KEYS.INDICES_KEY == "ind_x"
    assert CHECKPOINT_VERSION == "2.0"
    assert (
        len(
            {
                STATE_AMBIENT_RATES_KEY,
                STATE_PROTEIN_MASK_KEY,
                STATE_ISOTYPE_MASK_KEY,
                STATE_FEATURE_DIGEST_KEY,
                STATE_CHECKPOINT_VERSION_KEY,
            }
        )
        == 5
    )

    for exc_cls in (
        FeatureMismatchError,
        AmbientProfileError,
        MaskConfigurationError,
        CheckpointMigrationError,
    ):
        assert issubclass(exc_cls, HDProVIError)
        assert issubclass(exc_cls, Exception)


def test_check_design_between_within_mixed_and_batch_aliasing(synthetic_paired_longitudinal_obs):
    obs = synthetic_paired_longitudinal_obs
    df = check_design(
        obs,
        sample_key="sample",
        covariate_keys=["arm", "timepoint", "mixed_cov"],
        donor_key="donor",
        batch_key="batch_aliased",
    ).set_index("covariate")

    assert df.loc["arm", "design"] == "between_donor"
    assert df.loc["arm", "n_samples"] == 32
    assert df.loc["arm", "n_donors"] == 16
    assert df.loc["arm", "min_donors_per_level"] == 8
    assert df.loc["arm", "n_permutations"] == math.comb(16, 8)
    assert bool(df.loc["arm", "batch_aliased"]) is False

    assert df.loc["timepoint", "design"] == "within_donor_paired"
    assert df.loc["timepoint", "n_donors"] == 16
    assert df.loc["timepoint", "min_donors_per_level"] == 16
    assert df.loc["timepoint", "n_permutations"] == 2**16
    assert bool(df.loc["timepoint", "batch_aliased"]) is True

    assert df.loc["mixed_cov", "design"] == "mixed"
    assert df.loc["mixed_cov", "n_permutations"] == 0

    balanced = check_design(
        obs,
        sample_key="sample",
        covariate_keys="timepoint",
        donor_key="donor",
        batch_key="batch_balanced",
    )
    assert bool(balanced.loc[0, "batch_aliased"]) is False


def test_check_design_unblocked_and_validation(synthetic_multidonor_citeseq):
    adata = synthetic_multidonor_citeseq["adata"]
    df = check_design(
        adata,
        sample_key="sample",
        covariate_keys="condition",
        batch_key="batch",
    )
    assert df.loc[0, "design"] == "unblocked"
    assert df.loc[0, "n_samples"] == 8
    assert df.loc[0, "n_donors"] == 8
    assert df.loc[0, "n_permutations"] == math.comb(8, 4)
    assert bool(df.loc[0, "batch_aliased"]) is False

    with pytest.raises(ValueError, match="at least one"):
        check_design(adata, sample_key="sample", covariate_keys=[])


def test_synthetic_multidonor_and_mixed_panel_fixtures(
    synthetic_multidonor_citeseq,
    synthetic_mixed_panel_mudata,
):
    adata = synthetic_multidonor_citeseq["adata"]
    lanes = synthetic_multidonor_citeseq["lanes"]
    truth = synthetic_multidonor_citeseq["truth"]

    assert adata.shape == (480, 60)
    assert adata.obsm["protein"].shape == (480, 12)
    assert len(lanes) == 8
    for sid, lane in lanes.items():
        assert lane["raw_X"].shape == (260, 72)
        assert len(lane["cell_barcodes"]) == 60
        assert sid in truth["true_ambient_rates"].index

    # Verify 4x lane-confounded ambient rates on P_2 and P_3 in treated lanes
    ctrl_amb = truth["true_ambient_rates"].loc[["S_0", "S_1", "S_2", "S_3"], ["P_2", "P_3"]].mean().to_numpy()
    trt_amb = truth["true_ambient_rates"].loc[["S_4", "S_5", "S_6", "S_7"], ["P_2", "P_3"]].mean().to_numpy()
    assert np.all(trt_amb > 3.0 * ctrl_amb)

    mdata = synthetic_mixed_panel_mudata["mdata"]
    assert mdata["rna"].shape == (360, 60)
    assert mdata["prot"].shape == (360, 12)
    # Cohort C (S_4, S_5) is RNA-only (all protein counts zero)
    is_c = mdata["prot"].obs["cohort"].astype(str).to_numpy() == "cohort_C"
    assert float(mdata["prot"].X[is_c].sum()) == 0.0
    # Cohort B (S_2, S_3) has zero counts on unmeasured proteins including isotypes
    is_b = mdata["prot"].obs["cohort"].astype(str).to_numpy() == "cohort_B"
    assert float(mdata["prot"].X[is_b, 6:].sum()) == 0.0
