"""HDProVI — TotalVI with per-donor hierarchical latent space (MrVI-style)."""

from importlib.metadata import PackageNotFoundError, version

from ._autotune import run_autotune
from ._contracts import check_design
from ._ensemble import combine_hdprovi_seed_results, summarize_protein_seed_stability
from ._exceptions import (
    AmbientProfileError,
    CheckpointMigrationError,
    FeatureMismatchError,
    HDProVIError,
    MaskConfigurationError,
)
from .diagnostics import (
    DiagnosticFlag,
    DiagnosticReport,
    DiagnosticThresholds,
    latent_stability,
    run_diagnostics,
)
from .model._hdprovi import HDProVI
from .module._hdprovae import HDProVAE
from .preprocessing import AmbientProfile, LaneAmbientInput, estimate_adt_ambient, estimate_adt_ambient_per_sample

try:
    __version__ = version("hdprovi")
except PackageNotFoundError:  # source checkout without install
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "AmbientProfile",
    "AmbientProfileError",
    "CheckpointMigrationError",
    "DiagnosticFlag",
    "DiagnosticReport",
    "DiagnosticThresholds",
    "FeatureMismatchError",
    "HDProVAE",
    "HDProVI",
    "HDProVIError",
    "LaneAmbientInput",
    "MaskConfigurationError",
    "check_design",
    "combine_hdprovi_seed_results",
    "estimate_adt_ambient",
    "estimate_adt_ambient_per_sample",
    "latent_stability",
    "run_autotune",
    "run_diagnostics",
    "summarize_protein_seed_stability",
]
