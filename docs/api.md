# API reference

This page documents all public classes, functions, and exceptions exported by **HDProVI** (check `hdprovi.__version__` for the installed release string).

## Core model & utilities

```{eval-rst}
.. module:: hdprovi
.. currentmodule:: hdprovi

.. autosummary::
    :toctree: generated

    HDProVI
    HDProVAE
    WholeTranscriptomeDecoder
    check_design
    combine_hdprovi_seed_results
    consensus_drvi_programs
    summarize_protein_seed_stability
    protein_native_intervals
    calibrate_protein_intervals
    run_autotune
    sample_group_test
    decompose_sample_divergence
    audit_sample_effects
    latent_stability
    AmbientProfile
    LaneAmbientInput
    RnaAmbientProfile
    compute_lane_rna_profiles
    compute_scran_size_factors
    estimate_adt_ambient
    estimate_adt_ambient_per_sample
    estimate_rna_ambient
    estimate_rna_ambient_level
    estimate_rna_ambient_per_sample
    normalize_sparse_counts
    DiagnosticFlag
    DiagnosticReport
    DiagnosticThresholds
    run_diagnostics
    evaluate_modality_alignment
    latent_active_units
    protein_cell_diff
    protein_feature_diff
    plot_decontamination_diff
    plot_diagnostic_report
    plot_latent_dimension_stats
```

## Preprocessing

{class}`~hdprovi.AmbientProfile`, {class}`~hdprovi.LaneAmbientInput`, and {class}`~hdprovi.RnaAmbientProfile` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.preprocessing
.. currentmodule:: hdprovi.preprocessing

.. autosummary::
    :toctree: generated

    DEFAULT_RNA_BURDEN_QUANTILE
    DEFAULT_RNA_MIN_EMPTY_COUNTS
    DSB_PSEUDOCOUNT
    MIN_CELL_FREE_DROPLETS
    SPARSE_NORMALIZATION_METHODS
    compute_lane_rna_profiles
    compute_scran_size_factors
    estimate_adt_ambient
    estimate_adt_ambient_per_sample
    estimate_rna_ambient
    estimate_rna_ambient_level
    estimate_rna_ambient_per_sample
    feature_digest
    normalize_sparse_counts
```

## Diagnostics

{class}`~hdprovi.DiagnosticFlag`, {class}`~hdprovi.DiagnosticReport`, and {class}`~hdprovi.DiagnosticThresholds` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.diagnostics
.. currentmodule:: hdprovi.diagnostics

.. autosummary::
    :toctree: generated

    run_diagnostics
    check_protein_collapse
    check_ambient_isotype_calibration
    check_rna_protein_concordance
    check_latent_disentanglement
    check_drvi_posterior_collapse
    check_donor_ppc
    check_seed_stability
    evaluate_modality_alignment
    latent_active_units
    latent_stability
    audit_sample_effects
    protein_cell_diff
    protein_feature_diff
    summarize_cell_diff_by_sample
    plot_decontamination_diff
    plot_diagnostic_report
    plot_latent_dimension_stats
```

## Model & cohort helpers

{class}`~hdprovi.HDProVI` and {class}`~hdprovi.WholeTranscriptomeDecoder` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.model
.. currentmodule:: hdprovi.model

.. autosummary::
    :toctree: generated

    audit_sample_effects
    consensus_drvi_programs
    decompose_sample_divergence
    export_pseudobulk
    generate_design_permutations
    procrustes_mds_stability
    sample_group_test
```

## Module helpers

{class}`~hdprovi.HDProVAE` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.module
.. currentmodule:: hdprovi.module

.. autosummary::
    :toctree: generated

    AmbientNuisanceEncoder
    EncoderUZ
    EncoderXU_TotalVI
    SplitAdditiveRNADecoder
```

## Exceptions

```{eval-rst}
.. currentmodule:: hdprovi

.. autosummary::
    :toctree: generated

    HDProVIError
    FeatureMismatchError
    AmbientProfileError
    MaskConfigurationError
```
