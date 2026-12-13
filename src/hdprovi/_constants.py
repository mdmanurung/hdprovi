"""Registry keys and checkpoint metadata constants for HDProVI v2.0."""

from __future__ import annotations

from typing import Final

from scvi import REGISTRY_KEYS as SCVI_REGISTRY_KEYS


class HDPROVI_REGISTRY_KEYS:
    """Canonical ``AnnDataManager`` registry keys used across HDProVI v2.0."""

    X_KEY: Final[str] = SCVI_REGISTRY_KEYS.X_KEY
    PROTEIN_EXP_KEY: Final[str] = SCVI_REGISTRY_KEYS.PROTEIN_EXP_KEY
    BATCH_KEY: Final[str] = SCVI_REGISTRY_KEYS.BATCH_KEY
    SAMPLE_KEY: Final[str] = SCVI_REGISTRY_KEYS.SAMPLE_KEY
    LABELS_KEY: Final[str] = SCVI_REGISTRY_KEYS.LABELS_KEY
    CAT_COVS_KEY: Final[str] = SCVI_REGISTRY_KEYS.CAT_COVS_KEY
    CONT_COVS_KEY: Final[str] = SCVI_REGISTRY_KEYS.CONT_COVS_KEY
    SIZE_FACTOR_KEY: Final[str] = SCVI_REGISTRY_KEYS.SIZE_FACTOR_KEY
    INDICES_KEY: Final[str] = SCVI_REGISTRY_KEYS.INDICES_KEY
    IND_X_KEY: Final[str] = SCVI_REGISTRY_KEYS.INDICES_KEY


STATE_AMBIENT_RATES_KEY: Final[str] = "hdprovi_sample_ambient_rates"
STATE_PROTEIN_MASK_KEY: Final[str] = "hdprovi_sample_protein_mask"
STATE_ISOTYPE_MASK_KEY: Final[str] = "hdprovi_isotype_mask"
STATE_FEATURE_DIGEST_KEY: Final[str] = "hdprovi_protein_feature_digest"
STATE_CHECKPOINT_VERSION_KEY: Final[str] = "hdprovi_checkpoint_version"
CHECKPOINT_VERSION: Final[str] = "2.0"

__all__ = [
    "CHECKPOINT_VERSION",
    "HDPROVI_REGISTRY_KEYS",
    "STATE_AMBIENT_RATES_KEY",
    "STATE_CHECKPOINT_VERSION_KEY",
    "STATE_FEATURE_DIGEST_KEY",
    "STATE_ISOTYPE_MASK_KEY",
    "STATE_PROTEIN_MASK_KEY",
]
