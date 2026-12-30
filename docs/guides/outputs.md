# Reading the outputs

This page says which output to use, what scale it is on, and what to do when a diagnostic fails.

## Which output to use

| You want | Use | Scale |
| --- | --- | --- |
| A map or clusters | `get_latent_representation()` | latent `u` |
| Donor-aware cell state | `get_latent_representation(give_z=True)` | latent `z` |
| Denoised protein for plots and ranking | `get_protein_noise_decomposition()["native_posterior"]` | counts |
| RNA expression with error bars (and ambient removal) | `get_rna_posterior()` (`counts_denoised` / `ambient_clean` when `rna_ambient_profile` is set) | counts, or per `library_size` |
| Whole-transcriptome (non-HVG) denoised RNA | `fit_whole_transcriptome_decoder(adata_full).predict(adata_full, ...)` | sparse CSR counts (`outputs="sparse"` default); dense posteriors via `outputs="all"` |
| Batch-corrected RNA and protein counts (for UMAPs, heatmaps, correlation) | `get_batch_corrected_counts(mode="ratio")` (default, sparse CSR RNA) or `mode="decoder"` (dense) | counts |
| Bimodal / bursty RNA gene heterogeneity QC | `get_rna_dispersion_diagnostics()` | `theta_cell`, `bimodality_score` |
| Positive or negative cells | `gate_proteins()` | true, false or missing |
| Uncertainty of native counts | `protein_native_intervals()` on several seeds | counts |
| Exploratory counterfactual DE screening | `differential_expression()` (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`; exploratory only) | log2 fold change / moderated t & FDR |
| Counterfactual predictions for unseen/target covariates | `predict_covariate_counterfactual()` (`z_cf`, `rna_rate`, `protein_native`, `leverage`, `is_extrapolation`, `is_unseen_combination`) | latent / library-scaled counts / leverage |
| Per-cell paired treatment effects across groups | `ot_counterfactual_pairing()` (`coupling`, `ite_rna`, `ite_protein_native`, `group1_cells` [with `low_support` column], `group2_cells`, `summary`) | transport mass / paired `log1p` differences |
| Formal tests between donor groups | `export_pseudobulk()` (raw integer `.X` / `layers["counts"]` + `batch` for RNA, using `layers["rna_ambient_clean"]` for effect sizes / soup diagnostics; `obsm["protein_raw"]` + `batch`/`mean_log_ambient_burden` covariates for formal protein NB tests, `obsm["protein_native"]` for effect sizes) | raw integer counts |

## Scale of each output

`C` is cells, `G` genes, `P` registered proteins (`P_bio` biological proteins excluding isotype controls when `drop_isotypes=True`), `S` samples, `L` latent dimensions.

| Output | What it holds | Units | Shape |
| --- | --- | --- | --- |
| `get_latent_representation` | `u`, or `z` with `give_z=True` | latent | `C x L` |
| `get_normalized_expression`, RNA | decoded expression | share of the total, times `library_size` | `C x G` |
| `get_rna_posterior` | `mean`, `lower`, `upper`, `log_mean`, `log_sd` of each cell's realized Gamma-Poisson rate given its own count, plus boolean `prior_conflict`; when `rna_ambient_profile` is set, also `counts_denoised` (`p >= 0.5` gated), `ambient_clean`, `native_share`, `ambient_burden`, `ambient_fraction` | counts, or per `library_size` | `C x G` (`C x 1` for burden/fraction) |
| `get_batch_corrected_counts` | batch-corrected `rna` (`csr_matrix` by default in `"ratio"` mode with `nnz <= nnz(X)`, or dense DataFrame in `"decoder"` mode) and `protein` counts | counts | `C x G`, `C x P_bio` (`C x P` when `drop_isotypes=False`) |
| `fit_whole_transcriptome_decoder` | post-fit frozen-`z` decoder; `.predict()` defaults to sparse CSR `counts_denoised`, `ambient_clean`, and optional `bc_ratio` (`O(nnz)` memory, `nnz <= nnz(X)`), with dense `posterior`, `posterior_total`, `scale`, `bc_decoder` opt-in via `outputs="all"` | sparse counts / scale | `C x G_all` |
| `get_rna_dispersion_diagnostics` | cell-level `theta_cell`, `overdispersion`, `mean_count`, `shrinkage_weight`, `bimodality_score`, `high_heterogeneity_flag` | dispersion / rank | `G x 6` |
| `get_normalized_expression`, protein | `native` under the ambient models | counts | `C x P` |
| `get_protein_noise_decomposition` | `native`, `native_posterior`, `ambient`, `nonspecific`, and their sum `observed`, a fitted mean | counts | `C x P_bio` each (`C x P` when `drop_isotypes=False`) |
| the same, `foreground_probability` | probability of signal before seeing the count | probability | `C x P_bio` (`C x P` when `drop_isotypes=False`) |
| the same, `positive_probability` | probability of signal given the count | probability | `C x P_bio` (`C x P` when `drop_isotypes=False`) |
| `differential_abundance_test` | mean log enrichment per cell type, with `pvalue` and `padj` | log ratio | one row per cell type |
| `differential_expression` | `limma::treat` composite-null EB-t columns (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`, exploratory screening), legacy donor-bootstrap (`lfc_mean`, `prob_de`, `expected_fdr`, `is_de_fdr`), and optional permutation columns (`permutation_pvalue`, `permutation_fdr`, `is_de_permutation`) | log2 fold change; moderated t, p-value, FDR | one row per feature |
| `predict_covariate_counterfactual` | `xarray.Dataset` with `z_cf`, `rna_rate`, `protein_native`, `protein_foreground_probability`, plus per-profile `leverage`, `is_extrapolation`, and `is_unseen_combination` | latent / library-scaled counts / leverage | `C x profile x ...` (`profile` for leverage/flags) |
| `ot_counterfactual_pairing` | dict with `coupling` transport plan, `group1_cells` (including `low_support` boolean column), `group2_cells`, `ite_rna`, `ite_protein_native` (with `low_support` cells masked to `NaN`), and `summary` | transport mass / paired `log1p` differences | dict of arrays & DataFrames |
| `get_sample_divergence` | distance between two samples' cell clouds | nats | `S x S` |
| `get_sample_embedding` | map of those distances | arbitrary axes | one row per sample |
| `get_feature_correlation_matrix` | correlation of sampled denoised values | none | `(G+P) x (G+P)` |

Do not use `get_rna_posterior()` for a gene that is very high in a few cells only, such as the antibody genes of a plasma cell clone. It can be far too low there; inspect the boolean `prior_conflict` indicator alongside raw counts on known immunoglobulin/TCR genes.

Proteins a donor did not measure are missing (`NaN`), unless you pass `impute_unmeasured=True`. Isotype controls have no native count.

## What a diagnostic flag means

`run_diagnostics()` uses a two-tier status in `report.model_status`: isolated `PROTEIN_SWITCHED_OFF` flags yield `"WARN"` (listing affected features in `report.flagged_proteins` and healthy ones in `report.passing_proteins`), while global/latent/isotype/ambient-alignment failures or collapse affecting `>= 25%` (`model_collapse_fail_fraction`) of measured proteins yield `"FAIL"`.

| Flag | Meaning | What to do |
| --- | --- | --- |
| `PROTEIN_SWITCHED_OFF` | almost no count was called native | Plot raw counts. If a known population is positive, do not use the denoised values of this protein |
| `PROTEIN_LOW_SIGNAL` | little native signal, or a rare positive population | Check that the positive cells are the expected type |
| `ISOTYPE_LEAKAGE` | an isotype control has native signal | Check `isotype_names` |
| `ISOTYPE_CALIBRATION_DRIFT` | fitted isotype background/nonspecific expectation deviates substantially from observed isotype counts | Inspect observed vs. predicted isotype counts, verify `isotype_names`, and check ambient/nuisance calibration before trusting nonspecific subtraction |
| `AMBIENT_DOMINANCE` | most of a protein's counts were called ambient | Compare with its count in empty droplets |
| `AMBIENT_CALIBRATION_DRIFT` | fitted total expected count (`observed`) drifts from the raw cell mean (`\|log2(mean_obs / mean_raw)\| > 1.5`) | Inspect observed vs. fitted protein means and check that each lane has an accurate ambient profile |
| `AMBIENT_COLLAPSE` | median ambient protein fraction collapsed (`< 0.05` `WARN`, `< 0.01` `FAIL`) | Check the ambient burden scale and empty-droplet profile quality |
| `AMBIENT_PROFILE_MISALIGNED` | ambient profile has near-zero/negative Spearman rank correlation (`< 0.10`) with mean cell protein counts, or weak correlation (`< 0.20`) paired with collapsed `median_ambient_fraction < 0.05` | Check that `ambient_profile` protein ordering matches the registered panel and empty droplets are valid |
| `AMBIENT_PROFILE_WEAK_ALIGNMENT` | ambient profile has weak Spearman rank correlation (`< 0.20`) with mean cell protein counts | Inspect empty-droplet quality and verify protein ordering |
| `MARKER_CONCORDANCE_DROP` | a protein agrees less with its gene after denoising | Look at that marker before using it |
| `RESIDUAL_COLLAPSE` | `z` holds almost no donor signal | Do not read donor comparisons from this fit |
| `DONOR_LEAKAGE_IN_U` | the donor can be predicted from `u` | Check that clusters are not single donors |
| `DONOR_PPC_LOW_CORRELATION`, `DONOR_PPC_NONSPECIFIC` | simulated donor averages do not match the data | Check sample labels and cells per donor |
| `DONOR_PPC_NOT_TESTED` | every group had too few cells, so this check tested nothing | Pass `thresholds=DiagnosticThresholds(ppc_min_cells_per_stratum=...)` to `run_diagnostics()` (or lower `min_cells` in `check_donor_ppc()`), or use broader cell types |
| `SEED_INSTABILITY`, `SEED_LATENT_INSTABILITY` | results change with the training seed | Report only what holds across seeds |

## Common failures and what you see

Common runtime errors and warnings when inputs, study designs, or cohort sizes violate model assumptions:

| Problem | What the package says | What to do |
| --- | --- | --- |
| Donors were removed by subsetting | `No ambient profile rows for sample keys ['D_6', 'D_7']` | Call `.cat.remove_unused_categories()` on the sample column |
| Too few cells | `The default schedule was tested on data sets above 5000 cells` | Fit several seeds, and compare with the schedule in the warning |
| The batch equals the group | `PERMANOVA cannot separate group effects from batch effects` | No analysis can fix this design. Do not report the group effect |
| One donor gave several samples | `Pass donor_key='donor' if this column names the donors` | Pass `donor_key` |
| Every group was too small for the donor check | `The donor check tested nothing` | Pass `thresholds=DiagnosticThresholds(ppc_min_cells_per_stratum=...)` to `run_diagnostics()` (or lower `min_cells` in `check_donor_ppc()`), or use broader cell types |

Two failures are easy to misread:

- **Weakly reversed panels can still look near-zero positive.** Reversing a largely symmetric panel can leave Spearman correlation slightly above `0.10` (e.g. `0.178` on reversed Mulè PBMCs); `AMBIENT_PROFILE_WEAK_ALIGNMENT` (`WARN`, `< 0.20`) catches that band, and when paired with collapsed `median_ambient_fraction < 0.05` it escalates to `AMBIENT_PROFILE_MISALIGNED` (`FAIL`). Always inspect `ambient_profile_spearman` and compare top empty-droplet proteins with the panel.
- **Check `report.model_status` and `report.flagged_proteins`.** `report.has_failures` is `True` even for a single switched-off protein, whereas `report.model_status` stays `"WARN"` unless global checks fail or `>= 25%` of measured proteins collapse.
