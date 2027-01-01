# Tutorials & guides

Task-oriented walkthroughs for **HDProVI**. Check [Scope and limits](scope.md) for modeling assumptions and run the [Quickstart](quickstart.md) before applying HDProVI to a new study.

## Core denoising & representation workflows

| Guide | What you will learn |
| --- | --- |
| [PBMC cohort walkthrough](guides/pbmc_showcase.md) | Fit `ambient_isotype` on a multi-donor PBMC cohort, compare raw and `native_posterior` markers on UMAP, apply compound gating, run `run_diagnostics()`, and inspect pre- versus post-decontamination changes. |
| [RNA denoising & batch correction](guides/rna_and_batch_correction.md) | Estimate whole-transcriptome ambient RNA, train a post-fit sparse `WholeTranscriptomeDecoder`, compute sparsity-preserving batch-corrected counts, and audit gene-level RNA dispersion. |
| [Reading the outputs](guides/outputs.md) | Choose the right method for each downstream task, verify output units and shapes, and resolve diagnostic flags or runtime warnings. |

## Cohort inference, multimodal integration & tuning

| Guide | What you will learn |
| --- | --- |
| [Cohort statistics & DE](guides/cohort_and_de.md) | Audit study design with `check_design()`, run donor-aware differential abundance, perform sample-cloud MDS/PERMANOVA and null-floor checks, export `PyDESeq2`/`edgeR`-ready pseudobulk tables, run exploratory counterfactual DE, and measure multi-seed stability. |
| [Interpretable gene programs (DRVI)](guides/drvi_programs.md) | Opt in to `decoder_mode="drvi"`, inspect split effects and posterior collapse, discover reproducible multi-seed gene programs with `consensus_drvi_programs()`, and interpret batch and sample-dominance diagnostics. |
| [MuData, partial panels & query mapping](guides/mudata_and_query.md) | Build per-lane ambient profiles, work natively with `MuData` (`LIANA+` and `scirpy` interoperability), handle partial antibody panels and RNA-only donors, map query donors with `ArchesMixin` and OOD tiers, and save or load models via checkpoints or `scvi.hub`. |
| [Hyperparameter tuning](guides/autotune.md) | Run collapse-monitored Ray Tune sweeps with `run_autotune()` on `AnnData` and `MuData` inputs. |

## Method reference & runnable scripts

- [How the ambient-isotype model works](ambient_isotype.md) — model overview, plate diagram, `native_posterior` outputs, and calibrated native-count intervals.
- Runnable scripts: `docs/examples/first_fit.py` (10x 5k PBMCs) and `docs/examples/v2_multidonor_workflow.py` (synthetic multi-donor workflow).
