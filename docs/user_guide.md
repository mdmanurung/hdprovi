# Tutorials & guides

Welcome to the **HDProVI** tutorials and user guides. Before applying HDProVI to a new study, we recommend reviewing [Scope and limits](scope.md) to verify assumptions and tested data regimes, then running the [Quickstart](quickstart.md) on a single-sample dataset.

All multi-donor walkthroughs and figures below are built on the public **Mulè et al. (2022) / Kotliarov et al. (2020) human PBMC CITE-seq cohort** {cite:p}`Mule_2022` (53,974 PBMCs across 20 healthy donors plus an unstained control, 87 surface proteins including 4 isotype controls).

## Core denoising & representation workflows

Start here to fit HDProVI on a multi-donor cohort, inspect denoised RNA and protein counts, and interpret model diagnostics.

| Guide | What you will learn |
| --- | --- |
| [PBMC cohort showcase](guides/pbmc_showcase.md) | Fit `ambient_isotype` on 53,974 PBMCs, compare raw vs. `native_posterior` markers on UMAP, avoid false marker coexpression (`CD4+CD8+`), run `run_diagnostics()`, and inspect pre/post decontamination diffs. |
| [RNA denoising & batch correction](guides/rna_and_batch_correction.md) | Estimate whole-transcriptome ambient RNA, train a post-fit sparse `WholeTranscriptomeDecoder`, compute sparsity-preserving batch-corrected counts, and audit gene-level RNA dispersion. |
| [Reading the outputs](guides/outputs.md) | Choose the right method for each downstream task, check output units and shapes, and resolve diagnostic flags or runtime warnings. |

## Cohort inference, multimodal integration & tuning

Use these guides for donor-level hypothesis testing, heterogeneous cohorts, reference-to-query transfer, and hyperparameter sweeps.

| Guide | What you will learn |
| --- | --- |
| [Cohort statistics & DE](guides/cohort_and_de.md) | Audit study design with `check_design()`, run donor-aware differential abundance, sample-cloud MDS/PERMANOVA and null-floor checks, export `PyDESeq2`/`edgeR`-ready pseudobulk tables, run exploratory counterfactual DE, and measure multi-seed stability. |
| [Interpretable gene programs (DRVI)](guides/drvi_programs.md) | Opt in to `decoder_mode="drvi"`, inspect split effects and posterior collapse, discover reproducible multi-seed gene programs with `consensus_drvi_programs()`, interpret batch/sample-dominance diagnostics, and compare against single-seed DRVI and MOFA-FLEX. |
| [MuData, partial panels & query mapping](guides/mudata_and_query.md) | Build per-lane ambient profiles, work natively with `MuData` (including `LIANA+` / `scirpy` interop), handle partial antibody panels and RNA-only donors, map new query donors with `ArchesMixin` + OOD tiers, and save/load via checkpoints or `scvi.hub`. |
| [Hyperparameter tuning](guides/autotune.md) | Run collapse-monitored Ray Tune sweeps with `run_autotune()` on both `AnnData` and `MuData`. |

## Method reference & standalone scripts

- **[How the ambient-isotype model works](ambient_isotype.md):** Generative process, plate diagram, inference encoders, `native_posterior`, and calibrated native-count intervals.
- **Runnable scripts:** `docs/examples/first_fit.py` (10x 5k PBMC) and `docs/examples/v2_multidonor_workflow.py` (synthetic multi-donor workflow).
