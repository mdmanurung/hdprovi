"""Unified executable diagnostics suite for HDProVI v2.0."""

from ._latent import (
    audit_sample_effects,
    check_donor_ppc,
    check_latent_disentanglement,
    check_seed_stability,
    latent_stability,
)
from ._protein import (
    check_ambient_isotype_calibration,
    check_protein_collapse,
    check_rna_protein_concordance,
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
    "check_latent_disentanglement",
    "check_protein_collapse",
    "check_rna_protein_concordance",
    "check_seed_stability",
    "latent_stability",
    "run_diagnostics",
]
