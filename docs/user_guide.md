# User guide

Choose the task-focused guide that matches your workflow. Every guide includes runnable code, output figures, and interpretation caveats.

| Guide | What it covers |
| --- | --- |
| [Quickstart](quickstart.md) | 5-minute single-sample fit, choosing a protein noise model (`ambient_isotype`, `ambient`, `totalvi`), and extracting `u`, `z`, and `native` counts. |
| [Multi-donor MuData & ambient profiling](guides/multidonor_mudata.md) | Per-sample and hashed-lane `estimate_adt_ambient_per_sample()`, native `MuData` setup, partial antibody panels, and RNA-only donors (`measured_proteins_by_sample`). |
| [Denoising, gating & diagnostics](guides/denoising_diagnostics.md) | `get_protein_noise_decomposition()`, Bayes positivity & `gate_proteins()`, `run_diagnostics()`, decontamination diffs, and diagnostic figures. |
| [Cohort statistics & sample clouds](guides/cohort_analysis.md) | `check_design()`, donor-aware `differential_abundance_test()`, `attribute_sample_shifts()`, sample MDS embeddings, PERMANOVA/PERMDISP, shift decomposition, and null-floor audits. |
| [Counterfactuals, DE & multi-seed](guides/counterfactual_de.md) | `export_pseudobulk()`, donor-bootstrapped `differential_expression()` (+ `n_permutations`), `get_sample_covariate_effects()`, and multi-seed uncertainty (`combine_hdprovi_seed_results()`). |
| [Query mapping, OOD & checkpoints](guides/query_mapping.md) | Surgical `prepare_query_anndata()` / `prepare_query_mudata()`, `load_query_data()`, `get_query_ood_diagnostics()`, save/load, and `convert_legacy_save()`. |
| [Hyperparameter tuning](guides/autotune.md) | `run_autotune()` with Ray Tune, `MuData`, and ambient profiles. |
| [How the ambient isotype model works](ambient_isotype.md) | Generative equations, plate diagram, encoders, and methodological limits. |

For a single end-to-end runnable script exercising the full v2.0 multi-donor workflow, see `docs/examples/v2_multidonor_workflow.py`.
