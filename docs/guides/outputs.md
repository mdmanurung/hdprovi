# Reading the outputs

Use this reference guide to choose the right HDProVI output for each downstream task, verify its units and array shape, interpret every diagnostic flag, and troubleshoot common runtime warnings.

## Choosing the right output

| Downstream goal | Recommended method / output | Scale |
| --- | --- | --- |
| UMAP, clustering, or reference mapping | {meth}`~hdprovi.HDProVI.get_latent_representation` | Latent `u` |
| Donor-aware cell state | {meth}`~hdprovi.HDProVI.get_latent_representation` (`give_z=True`) | Latent `z` |
| Denoised protein counts for plotting and ranking | {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` (`["native_posterior"]`) | Counts |
| RNA expression with intervals and ambient removal | {meth}`~hdprovi.HDProVI.get_rna_posterior` (`counts_denoised` / `ambient_clean`) | Counts, or per `library_size` |
| Whole-transcriptome (non-HVG) denoised RNA | {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` → `.predict()` | Sparse CSR counts (`outputs="sparse"`, optional `normalization="scran_logcounts" \| "pf_log1p_pf" \| "log1p_cp10k"`); dense via `outputs="all"` |
| Batch-corrected RNA and protein counts (UMAPs, heatmaps) | {meth}`~hdprovi.HDProVI.get_batch_corrected_counts` (`mode="ratio"` default, or `"decoder"`) | Counts (or sparse log-normalized RNA via `normalization=`) |
| Standalone sparsity-preserving RNA normalization | {func}`~hdprovi.compute_scran_size_factors` and {func}`~hdprovi.normalize_sparse_counts` | Unit size factors / `O(nnz)` sparse logcounts |
| Bimodal or bursty RNA heterogeneity QC | {meth}`~hdprovi.HDProVI.get_rna_dispersion_diagnostics` | `theta_cell`, `bimodality_score` |
| Binary positive/negative protein gating | {meth}`~hdprovi.HDProVI.gate_proteins` | Nullable boolean (`True`, `False`, `NA`) |
| Calibrated native-count uncertainty intervals | {func}`~hdprovi.protein_native_intervals` + {func}`~hdprovi.calibrate_protein_intervals` | Counts |
| Donor-aware cell-type differential abundance | {meth}`~hdprovi.HDProVI.differential_abundance_test` (`method="qlf_nb"`, `normalization="tmm"`) | TMM-normalized `log2fc`, QLF `F_stat`, `pvalue`, `padj` |
| Exploratory counterfactual DE screening | {meth}`~hdprovi.HDProVI.differential_expression` (`eb_lfc`, `eb_fdr`, `is_de_eb`, `raw_lfc`) | `log2` fold change / moderated `t` and FDR |
| Opt-in interpretable RNA split programs (`decoder_mode="drvi"`, single seed) | {meth}`~hdprovi.HDProVI.get_latent_dimension_stats`, {meth}`~hdprovi.HDProVI.get_split_effects`, {meth}`~hdprovi.HDProVI.test_split_effects` | Per-split reconstruction effect, OOD/IND gene scores, donor EB-t |
| Reproducible multi-seed DRVI gene programs | {func}`~hdprovi.consensus_drvi_programs` | Positive knockout usage (nats), gene scores, tier, and sample/batch diagnostics |
| Counterfactual prediction for unseen covariates | {meth}`~hdprovi.HDProVI.predict_covariate_counterfactual` | Latent / library-scaled counts / leverage |
| Paired per-cell treatment effects across groups | {meth}`~hdprovi.HDProVI.ot_counterfactual_pairing` | Transport mass / paired `log1p` differences |
| Formal donor-level differential expression | {meth}`~hdprovi.HDProVI.export_pseudobulk` (`as_mudata=True` adds `int64` `protein` modality + `measured_mask`; see [Cohort statistics & DE](cohort_and_de.md)) | Raw integer counts |
| Paired CITE-seq vs. RNA-only latent alignment QC | {func}`~hdprovi.evaluate_modality_alignment` and {func}`~hdprovi.latent_active_units` | FOSCTTM, L2, cosine, effective rank / active units |

## Output scales, units, and shapes

Below, `C` denotes cells, `G` training genes (`G_all` for whole-transcriptome decoding), `P` registered proteins (`P_bio` biological proteins after excluding isotype controls with `drop_isotypes=True`), `S` samples, and `L` latent dimensions.

| Output | Contents | Units | Shape |
| --- | --- | --- | --- |
| `get_latent_representation` | Cell-state `u`, or donor-aware `z` (`give_z=True`) | Latent | `C x L` |
| `get_normalized_expression` (RNA) | Decoded RNA expression | Proportion of total × `library_size` | `C x G` |
| `get_normalized_expression` (protein) | Expected `native` signal under ambient models | Counts | `C x P` |
| `get_rna_posterior` | `mean`, `lower`, `upper`, `log_mean`, `log_sd`, `prior_conflict`; plus `counts_denoised` (`p >= 0.5`), `ambient_clean`, `native_share`, `ambient_burden`, and `ambient_fraction` when `rna_ambient_profile` is set | Counts, or per `library_size` | `C x G` (`C x 1` for burden and fraction) |
| `get_batch_corrected_counts` | Batch-corrected `rna` (`csr_matrix` in `"ratio"` mode with `nnz <= nnz(X)` and optional `normalization="scran_logcounts" \| "pf_log1p_pf" \| "log1p_cp10k"`, or dense DataFrame in `"decoder"` mode) and `protein` counts | Counts (or sparse logcounts for RNA) | `C x G`, `C x P_bio` (`C x P` if `drop_isotypes=False`) |
| `fit_whole_transcriptome_decoder` | Post-fit decoder on frozen `z`; `.predict()` defaults to sparse CSR `counts_denoised`, `ambient_clean`, and optional `bc_ratio` (`O(nnz)` memory, optional `normalization=`), with dense `posterior`, `posterior_total`, `scale`, and `bc_decoder` via `outputs="all"` | Sparse counts / logcounts / scale | `C x G_all` |
| `get_rna_dispersion_diagnostics` | Cell-level `theta_cell`, `overdispersion`, `mean_count`, `shrinkage_weight`, `bimodality_score`, and `high_heterogeneity_flag` | Dispersion / rank | `G x 6` |
| `get_protein_noise_decomposition` | `native`, `native_posterior`, `ambient`, `nonspecific`, and fitted total mean `observed` | Counts | `C x P_bio` each (`C x P` if `drop_isotypes=False`) |
| `get_protein_noise_decomposition` (probabilities) | `foreground_probability` (prior $1 - \pi_{cp}$) and `positive_probability` (count-conditioned Bayes posterior) | Probability | `C x P_bio` (`C x P` if `drop_isotypes=False`) |
| `differential_abundance_test` | Donor-level QLF-NB GLM with pooled TMM (`log2fc`, `F_stat`, `pvalue`, `padj`, `is_complete_separation`; supports `covariates=` and continuous predictors); legacy `method="knn_permutation"` returns kNN enrichment scores | `log2` fold change / `F` and FDR | 1 row per cell type |
| `differential_expression` | `limma::treat` composite-null EB-t (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`; supports `covariates=` and `covariate_key=`), raw pseudobulk diagnostics (`raw_mean_g1/2`, `raw_lfc`, `pct_nonzero_g1/2`, `n_donors_nonzero`), protein filter diagnostics (`mean_fg_prob`, `excluded_low_expression`), legacy donor bootstrap, and optional permutations | `log2` fold change; moderated `t`, p-value, FDR | 1 row per feature |
| `get_latent_dimension_stats` / `get_split_effects` / `test_split_effects` | Per-split reconstruction effect, `donor_var_fraction`, `vanished`, OOD/IND gene program scores, and donor EB-t split tests (`decoder_mode="drvi"`) | Reconstruction effect / log-LFC / moderated `t` | `L` splits (or `G x 2L` scores) |
| `consensus_drvi_programs` | Dictionary of `programs` (`tier`, `n_seeds`, `donor_var_fraction`, `u_r2`, `batch_eta2`, `sample_eta2`, `max_sample_share`, `top_sample`, `n_active_samples`, `library_corr`, `top_genes`, `members`), `usage`, `gene_scores`, `members`, and `summary` | Positive knockout nats / variance shares | `K` programs (`C x K` usage, `G x K` gene scores) |
| `predict_covariate_counterfactual` | `xarray.Dataset` containing `z_cf`, `rna_rate`, `protein_native`, and `protein_foreground_probability`, plus `leverage`, `is_extrapolation`, and `is_unseen_combination` | Latent / library-scaled counts / leverage | `C x profile x ...` (`profile` for leverage and flags) |
| `ot_counterfactual_pairing` | `coupling`, `group1_cells` (with `low_support`), `group2_cells`, `ite_rna`, `ite_protein_native` (`low_support` masked to `NaN`), and `summary` | Transport mass / paired `log1p` differences | Dictionary of arrays and DataFrames |
| `get_sample_divergence` | Pairwise kNN divergence between donor cell distributions | Nats | `S x S` |
| `get_sample_embedding` | Classical MDS embedding of sample divergences (`attrs["variance_share"]`) | Arbitrary axes | 1 row per sample |
| `get_feature_correlation_matrix` | Posterior-sample correlation across genes and proteins | Correlation (`[-1, 1]`) | `(G+P) x (G+P)` |

```{warning}
Keep two edge cases in mind when interpreting outputs:

- **Clonal RNA spikes:** Do not rely on `get_rna_posterior()` alone for transcripts expressed at extreme abundance in a rare clone, such as plasma-cell immunoglobulins, where shrinkage can pull counts sharply downward. Inspect the boolean `prior_conflict` indicator alongside raw counts.
- **Unmeasured proteins and isotypes:** Proteins not measured in a donor are `NaN` unless `impute_unmeasured=True`. Isotype controls carry zero native signal and are omitted when `drop_isotypes=True`.
```

## Evaluating latent utilization and modality alignment

Beyond the built-in checks in {meth}`~hdprovi.HDProVI.run_diagnostics`, two standalone helpers directly assess latent-space utilization and cross-modality query alignment:

- **{func}`~hdprovi.latent_active_units`:** Returns `n_active`, `n_total`, `active_fraction`, `effective_rank` (variance participation ratio), `min_var`, `median_var`, `max_var`, and `dim_variances`.
- **{func}`~hdprovi.evaluate_modality_alignment`:** Returns `l2_mean`, `l2_median`, `cosine_mean`, `foscttm` (lower is better), bidirectional `recall_at_k_a_to_b` and `recall_at_k_b_to_a`, and `modality_mixing` (`1.0` is ideal), plus `knn_acc_a_to_b` and `knn_macro_f1_a_to_b` when `labels` are provided.

```python
from hdprovi import evaluate_modality_alignment, latent_active_units

u_health = latent_active_units(u_cite)
align = evaluate_modality_alignment(u_cite, u_rna_only, labels=cell_types)
```

## Understanding diagnostic flags

{meth}`~hdprovi.HDProVI.run_diagnostics` summarizes fit health as a two-tier status in `report.model_status`. Isolated `PROTEIN_SWITCHED_OFF` markers keep `report.model_status == "WARN"`, listing affected markers in `report.flagged_proteins` and healthy markers in `report.passing_proteins`. By contrast, global, numerical, latent, isotype, or ambient-alignment failures escalate `report.model_status` to `"FAIL"`, as does collapse affecting `>= 25%` (`model_collapse_fail_fraction`) of measured proteins.

| Flag | Meaning | Recommended action |
| --- | --- | --- |
| `NUMERICAL_NONFINITE` | `NaN` or `Inf` appeared in decomposition outputs on measured cells (`FAIL`) | Inspect input counts for extreme or corrupt entries and refit with a fresh seed |
| `NO_MEASURED_PROTEINS` | Dataset has no measured biological proteins for protein-collapse checks (`WARN`) | Expected on RNA-only subsets; otherwise verify `measured_proteins_by_sample` |
| `PROTEIN_SWITCHED_OFF` | Almost no counts were attributed to native signal | Plot raw counts; if a known positive population exists, do not use denoised values for this protein |
| `PROTEIN_LOW_SIGNAL` | Low overall native signal, or a rare positive subpopulation | Verify that gated positive cells match the expected cell type |
| `ISOTYPE_LEAKAGE` | An isotype control received native signal | Verify that `isotype_names` matches panel feature names exactly |
| `ISOTYPE_CALIBRATION_DRIFT` | Fitted isotype expectation deviates substantially from observed isotype counts | Compare observed and fitted isotype counts, confirm `isotype_names`, and inspect nuisance calibration |
| `AMBIENT_DOMINANCE` | Most of a protein's counts were assigned to ambient background | Compare against empty-droplet counts for that antibody |
| `AMBIENT_CALIBRATION_DRIFT` | Fitted total mean (`observed`) drifts from raw cell mean (`\|log2(mean_obs / mean_raw)\| > 1.5`) | Inspect observed vs. fitted means and verify per-lane ambient profiles |
| `AMBIENT_COLLAPSE` | Median ambient protein fraction collapsed (`< 0.05` `WARN`, `< 0.01` `FAIL`) | Check empty-droplet profile quality and ambient burden anchoring |
| `AMBIENT_PROFILE_MISALIGNED` | Near-zero or negative Spearman correlation (`< 0.10`) between the ambient profile and mean cell counts, or `< 0.20` paired with `median_ambient_fraction < 0.05` | Check antibody ordering in `ambient_profile` and empty-droplet filtering |
| `AMBIENT_PROFILE_WEAK_ALIGNMENT` | Weak Spearman correlation (`< 0.20`) between the ambient profile and mean cell counts | Inspect empty-droplet quality and verify protein ordering |
| `MARKER_CONCORDANCE_DROP` | Denoised protein agrees less with its paired gene than raw counts do | Inspect that marker pair visually before trusting denoised values |
| `RESIDUAL_COLLAPSE` | Donor residual `eps` carries almost no signal (`z ≈ z_base(u)`) | Do not interpret donor-level comparisons from this fit |
| `BIOLOGICAL_LATENT_COLLAPSE` | Shared biological base `z_base(u)` collapsed (`z_base_var < 1e-6` or residual share `> 0.999`, `FAIL`) | Check training convergence, KL warm-up, and sample/batch metadata before trusting `u` |
| `DONOR_LEAKAGE_IN_U` | Donor identity remains strongly predictable from `u` | Check whether clusters reflect single donors rather than shared cell states |
| `LOW_SAMPLE_MIXING_IN_U` | Low kNN sample entropy in `u` (`knn_sample_entropy_u < 0.25`, `WARN`) | Verify that donors share overlapping cell types rather than sample-confounded lineages |
| `DRVI_POSTERIOR_COLLAPSE` | High fraction of vanished splits under `decoder_mode="drvi"` (`> 70%`, `WARN`) | Inspect `get_latent_dimension_stats()` and `plot_latent_dimension_stats()`, or adjust KL warm-up and `n_split` |
| `DRVI_ALL_SPLITS_VANISHED` | Every split collapsed under `decoder_mode="drvi"` (`FAIL`) | Check the KL warm-up schedule, learning rate, or input count scaling before using split scores |
| `DONOR_PPC_LOW_CORRELATION`, `DONOR_PPC_NONSPECIFIC` | Simulated donor averages diverge from observed donor means | Verify sample labels and cell counts per donor |
| `DONOR_PPC_LARGE_RESIDUAL` | Large log-scale donor PPC residual (`>= 2.0` `WARN`, `>= 3.0` `FAIL`) | Inspect per-donor fitted vs. observed means for outlier captures or lane mismatches |
| `DONOR_PPC_NOT_TESTED` | Every stratum had too few cells to evaluate PPC | Lower `DiagnosticThresholds(ppc_min_cells_per_stratum=...)` or use broader cell-type labels |
| `SEED_INSTABILITY`, `SEED_LATENT_INSTABILITY` | Estimates vary substantially across random training seeds | Report only biological findings that hold across seeds |

```{note}
Two diagnostic subtleties are easy to misread:

- **Weakly reversed panels:** Reversing a largely symmetric antibody panel can still produce a small positive Spearman correlation (for example, `0.178` on reversed Mulè PBMCs). `AMBIENT_PROFILE_WEAK_ALIGNMENT` (`WARN`, `< 0.20`) flags this range and escalates to `AMBIENT_PROFILE_MISALIGNED` (`FAIL`) when `median_ambient_fraction < 0.05`. Always inspect `ambient_profile_spearman` and compare the top empty-droplet antibodies against your panel.
- **`report.has_failures` vs. `report.model_status`:** `report.has_failures` becomes `True` for even a single switched-off protein, whereas `report.model_status` stays `"WARN"` unless global checks fail or `>= 25%` of measured proteins collapse.
```

## Common runtime errors and warnings

| Situation | Message raised | How to resolve |
| --- | --- | --- |
| Subsetted `AnnData` still carries unused donor categories | `No ambient profile rows for sample keys ['D_6', 'D_7']` | Call `.cat.remove_unused_categories()` on the sample column |
| Small dataset (`< 5,000` cells) | `The default schedule was tested on data sets above 5000 cells` | Fit multiple seeds and compare results against the longer schedule suggested in the warning |
| Group completely confounded with batch | `PERMANOVA cannot separate group effects from batch effects` | No statistical model can separate fully confounded batch and group effects; do not report the group effect |
| Multiple captures per biological donor | `Pass donor_key='donor' if this column names the donors` | Pass `donor_key` so cohort tests aggregate captures to biological donors |
| All cell-type × donor strata below PPC cutoff | `The donor check tested nothing` | Pass a lower `DiagnosticThresholds(ppc_min_cells_per_stratum=...)` to `run_diagnostics()` or aggregate into broader cell types |

## Next steps

- **[PBMC cohort showcase](pbmc_showcase.md):** See `run_diagnostics()` and `plot_diagnostic_report()` on real human PBMCs.
- **[How the ambient-isotype model works](../ambient_isotype.md):** Read the equations behind `native_posterior`, `positive_probability`, and calibrated intervals.
- **[API reference](../api.md):** Browse complete signatures for every helper listed above.
