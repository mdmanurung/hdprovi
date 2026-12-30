# Tutorials & guides

Check [Scope and limits](scope.md) first. Start with the [Quickstart](quickstart.md) for a first fit, then follow the task-oriented guides below. All multi-donor figures and results come from the public **Mulè et al. (2022) / Kotliarov et al. (2020) human PBMC CITE-seq cohort** (53,974 PBMCs, 20 healthy donors plus an unstained control, 87 surface proteins including 4 isotype controls).

| Guide | What it covers |
| --- | --- |
| [PBMC cohort showcase](guides/pbmc_showcase.md) | End-to-end denoising on real human PBMCs: ambient profiling, `ambient_isotype` fit, `get_protein_noise_decomposition()`, Bayes gating, `run_diagnostics()`, and pre/post decontamination diffs. |
| [RNA denoising & batch correction](guides/rna_and_batch_correction.md) | Whole-transcriptome ambient RNA estimation, post-fit sparse `WholeTranscriptomeDecoder`, sparsity-preserving `get_batch_corrected_counts()`, and `get_rna_dispersion_diagnostics()`. |
| [Reading the outputs](guides/outputs.md) | Which output to use, its scale, and what to do when a diagnostic fails. |
| [Cohort statistics & DE](guides/cohort_and_de.md) | `check_design()`, donor-aware `differential_abundance_test()`, sample-cloud MDS + PERMANOVA + `audit_sample_effects()`, donor-bootstrapped `differential_expression()`, `export_pseudobulk()`, and two-seed stability. |
| [MuData, partial panels & query mapping](guides/mudata_and_query.md) | Per-lane `estimate_adt_ambient_per_sample()`, native `MuData`, partial antibody panels & RNA-only donors (`measured_proteins_by_sample`), surgical query mapping (`ArchesMixin`), OOD diagnostics, and checkpoint save/load. |
| [Hyperparameter tuning](guides/autotune.md) | `run_autotune()` with Ray Tune for `AnnData` and `MuData`. |
| [How the ambient-isotype model works](ambient_isotype.md) | Generative model equations, plate diagram, encoders, and methodological limits. |

Runnable scripts live in `docs/examples/first_fit.py` (10x 5k PBMC) and `docs/examples/v2_multidonor_workflow.py` (full multi-donor workflow).
