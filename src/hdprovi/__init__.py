"""HDProVI — TotalVI with per-donor hierarchical latent space (MrVI-style)."""

from importlib.metadata import PackageNotFoundError, version

from ._autotune import run_autotune
from ._contracts import check_design
from ._ensemble import combine_hdprovi_seed_results, summarize_protein_seed_stability
from ._exceptions import (
    AmbientProfileError,
    FeatureMismatchError,
    HDProVIError,
    MaskConfigurationError,
)
from .diagnostics import (
    DiagnosticFlag,
    DiagnosticReport,
    DiagnosticThresholds,
    audit_sample_effects,
    evaluate_modality_alignment,
    latent_active_units,
    latent_stability,
    plot_decontamination_diff,
    plot_diagnostic_report,
    plot_latent_dimension_stats,
    protein_cell_diff,
    protein_feature_diff,
    run_diagnostics,
)
from .model._cohort_v2 import decompose_sample_divergence, sample_group_test
from .model._drvi_interpretability import consensus_drvi_programs
from .model._hdprovi import HDProVI
from .model._protein_intervals import calibrate_protein_intervals, protein_native_intervals
from .model._whole_transcriptome import WholeTranscriptomeDecoder
from .module._hdprovae import HDProVAE
from .preprocessing import (
    AmbientProfile,
    LaneAmbientInput,
    RnaAmbientProfile,
    compute_lane_rna_profiles,
    compute_scran_size_factors,
    estimate_adt_ambient,
    estimate_adt_ambient_per_sample,
    estimate_rna_ambient,
    estimate_rna_ambient_level,
    estimate_rna_ambient_per_sample,
    normalize_sparse_counts,
)

try:
    __version__ = version("hdprovi")
except PackageNotFoundError:  # source checkout without install
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "AmbientProfile",
    "AmbientProfileError",
    "DiagnosticFlag",
    "DiagnosticReport",
    "DiagnosticThresholds",
    "FeatureMismatchError",
    "HDProVAE",
    "HDProVI",
    "HDProVIError",
    "LaneAmbientInput",
    "MaskConfigurationError",
    "RnaAmbientProfile",
    "WholeTranscriptomeDecoder",
    "audit_sample_effects",
    "calibrate_protein_intervals",
    "check_design",
    "combine_hdprovi_seed_results",
    "compute_lane_rna_profiles",
    "compute_scran_size_factors",
    "consensus_drvi_programs",
    "decompose_sample_divergence",
    "estimate_adt_ambient",
    "estimate_adt_ambient_per_sample",
    "estimate_rna_ambient",
    "estimate_rna_ambient_level",
    "estimate_rna_ambient_per_sample",
    "evaluate_modality_alignment",
    "latent_active_units",
    "latent_stability",
    "normalize_sparse_counts",
    "plot_decontamination_diff",
    "plot_diagnostic_report",
    "plot_latent_dimension_stats",
    "protein_cell_diff",
    "protein_feature_diff",
    "protein_native_intervals",
    "run_autotune",
    "run_diagnostics",
    "sample_group_test",
    "summarize_protein_seed_stability",
]
