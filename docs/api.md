# API

## Core Model & Utilities

```{eval-rst}
.. module:: hdprovi
.. currentmodule:: hdprovi

.. autosummary::
    :toctree: generated

    HDProVI
    HDProVAE
    check_design
    combine_hdprovi_seed_results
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
    compute_lane_rna_profiles
    estimate_adt_ambient
    estimate_adt_ambient_per_sample
    DiagnosticFlag
    DiagnosticReport
    DiagnosticThresholds
    run_diagnostics
    protein_cell_diff
    protein_feature_diff
    plot_decontamination_diff
    plot_diagnostic_report
```

`hdprovi.__version__` holds the installed version string.

## Preprocessing

{class}`~hdprovi.AmbientProfile` and {class}`~hdprovi.LaneAmbientInput` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.preprocessing
.. currentmodule:: hdprovi.preprocessing

.. autosummary::
    :toctree: generated

    DSB_PSEUDOCOUNT
    MIN_CELL_FREE_DROPLETS
    compute_lane_rna_profiles
    estimate_adt_ambient
    estimate_adt_ambient_per_sample
    feature_digest
```

## Diagnostics

{class}`~hdprovi.DiagnosticFlag`, {class}`~hdprovi.DiagnosticReport` and {class}`~hdprovi.DiagnosticThresholds` can also be imported from here.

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
    check_donor_ppc
    check_seed_stability
    latent_stability
    audit_sample_effects
    protein_cell_diff
    protein_feature_diff
    summarize_cell_diff_by_sample
    plot_decontamination_diff
    plot_diagnostic_report
```

## Model & Cohort Helpers

{class}`~hdprovi.HDProVI` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.model
.. currentmodule:: hdprovi.model

.. autosummary::
    :toctree: generated

    audit_sample_effects
    convert_legacy_save
    decompose_sample_divergence
    export_pseudobulk
    generate_design_permutations
    procrustes_mds_stability
    sample_group_test
```

## Module Helpers

{class}`~hdprovi.HDProVAE` can also be imported from here.

```{eval-rst}
.. module:: hdprovi.module
.. currentmodule:: hdprovi.module

.. autosummary::
    :toctree: generated

    AmbientNuisanceEncoder
    EncoderUZ
    EncoderXU_TotalVI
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
    CheckpointMigrationError
```
