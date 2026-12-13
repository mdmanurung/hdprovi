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
    run_autotune
    sample_group_test
    decompose_sample_divergence
    audit_sample_effects
    latent_stability
```

## Preprocessing

```{eval-rst}
.. module:: hdprovi.preprocessing
.. currentmodule:: hdprovi.preprocessing

.. autosummary::
    :toctree: generated

    AmbientProfile
    LaneAmbientInput
    estimate_adt_ambient
    estimate_adt_ambient_per_sample
    feature_digest
```

## Diagnostics

```{eval-rst}
.. module:: hdprovi.diagnostics
.. currentmodule:: hdprovi.diagnostics

.. autosummary::
    :toctree: generated

    DiagnosticFlag
    DiagnosticReport
    DiagnosticThresholds
    run_diagnostics
    check_protein_collapse
    check_ambient_isotype_calibration
    check_rna_protein_concordance
    check_latent_disentanglement
    check_donor_ppc
    check_seed_stability
    protein_cell_diff
    protein_feature_diff
    summarize_cell_diff_by_sample
    plot_decontamination_diff
    plot_diagnostic_report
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
