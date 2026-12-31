"""Unified executable diagnostics suite for HDProVI v2.0."""

from ._latent import (
    audit_sample_effects,
    check_donor_ppc,
    check_drvi_posterior_collapse,
    check_latent_disentanglement,
    check_seed_stability,
    evaluate_modality_alignment,
    latent_active_units,
    latent_stability,
)
from ._plots import (
    plot_decontamination_diff,
    plot_diagnostic_report,
    plot_latent_dimension_stats,
)
from ._protein import (
    check_ambient_isotype_calibration,
    check_protein_collapse,
    check_rna_protein_concordance,
    protein_cell_diff,
    protein_feature_diff,
    summarize_cell_diff_by_sample,
)
from ._report import (
    DiagnosticFlag,
    DiagnosticReport,
    DiagnosticThresholds,
    run_diagnostics,
)

__all__ = [
    "DiagnosticFlag",
    "DiagnosticReport",
    "DiagnosticThresholds",
    "audit_sample_effects",
    "check_ambient_isotype_calibration",
    "check_donor_ppc",
    "check_drvi_posterior_collapse",
    "check_latent_disentanglement",
    "check_protein_collapse",
    "check_rna_protein_concordance",
    "check_seed_stability",
    "evaluate_modality_alignment",
    "latent_active_units",
    "latent_stability",
    "plot_decontamination_diff",
    "plot_diagnostic_report",
    "plot_latent_dimension_stats",
    "protein_cell_diff",
    "protein_feature_diff",
    "run_diagnostics",
    "summarize_cell_diff_by_sample",
]
