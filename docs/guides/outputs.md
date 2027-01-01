# Reading the outputs

Look up the recommended HDProVI output for each downstream task, verify units and shapes, interpret diagnostic flags, and resolve common runtime warnings.

## Choosing the right output

| Downstream goal | Recommended method / output | Scale |
| --- | --- | --- |
| UMAP, clustering, mapping / donor-aware state | {meth}`~hdprovi.HDProVI.get_latent_representation` (`give_z=True` for `z`) | Latent `u` / `z` |
| Denoised protein counts | {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` (`["native_posterior"]`) | Counts |
| Binary protein gating / calibrated intervals | {meth}`~hdprovi.HDProVI.gate_proteins`; {func}`~hdprovi.protein_native_intervals` + {func}`~hdprovi.calibrate_protein_intervals` | Nullable bool / counts |
| RNA posterior, ambient removal & dispersion QC | {meth}`~hdprovi.HDProVI.get_rna_posterior` (`counts_denoised` / `ambient_clean`); {meth}`~hdprovi.HDProVI.get_rna_dispersion_diagnostics` | Counts (or per `library_size`) / `theta_cell`, `bimodality_score` |
| Whole-transcriptome (non-HVG) denoised RNA | {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` → `.predict()` | Sparse CSR counts or logcounts (`outputs="all"` for dense) |
| Batch-corrected counts & sparse RNA normalization | {meth}`~hdprovi.HDProVI.get_batch_corrected_counts` (`mode="ratio" \| "decoder"`); {func}`~hdprovi.compute_scran_size_factors` + {func}`~hdprovi.normalize_sparse_counts` | Counts / `O(nnz)` sparse logcounts |
| Donor-aware cell-type differential abundance | {meth}`~hdprovi.HDProVI.differential_abundance_test` (`method="qlf_nb"`, `normalization="tmm"`) | TMM `log2fc`, QLF `F_stat`, `pvalue`, `padj` |
| Exploratory counterfactual DE | {meth}`~hdprovi.HDProVI.differential_expression` (`eb_lfc`, `eb_fdr`, `is_de_eb`, `raw_lfc`) | `log2` FC / moderated `t` and FDR |
| Formal donor-level DE | {meth}`~hdprovi.HDProVI.export_pseudobulk` (`as_mudata=True` adds `int64` `protein` + `measured_mask`) | Raw integer counts |
| Interpretable DRVI RNA gene programs | {func}`~hdprovi.consensus_drvi_programs` (multi-seed); {meth}`~hdprovi.HDProVI.get_latent_dimension_stats` / {meth}`~hdprovi.HDProVI.get_split_effects` / {meth}`~hdprovi.HDProVI.test_split_effects` | Knockout nats, gene scores, donor EB-t |
| Unseen-covariate counterfactuals & OT pairing | {meth}`~hdprovi.HDProVI.predict_covariate_counterfactual`; {meth}`~hdprovi.HDProVI.ot_counterfactual_pairing` | Latent / counts / leverage / paired `log1p` diffs |
| Modality alignment & latent utilization QC | {func}`~hdprovi.evaluate_modality_alignment`; {func}`~hdprovi.latent_active_units` | FOSCTTM, L2, cosine, active units / rank |

## Output scales, units, and shapes

Here `C` is cells, `G` training genes (`G_all` whole-transcriptome), `P` registered proteins (`P_bio` without isotypes when `drop_isotypes=True`), `S` samples, and `L` latent dimensions.

| Output | Contents | Units | Shape |
| --- | --- | --- | --- |
| `get_latent_representation` | Cell-state `u`, or donor-aware `z` (`give_z=True`) | Latent | `C x L` |
| `get_normalized_expression` | Decoded RNA (`proportion × library_size`) or expected native protein | Scale / counts | `C x G` / `C x P` |
| `get_rna_posterior` | `mean`, `lower`, `upper`, `log_mean`, `log_sd`, `prior_conflict`; plus `counts_denoised` (`p >= 0.5`), `ambient_clean`, `native_share`, `ambient_burden`, `ambient_fraction` with `rna_ambient_profile` | Counts, or per `library_size` | `C x G` (`C x 1` for burden/fraction) |
| `get_batch_corrected_counts` | Batch-corrected `rna` (`csr_matrix` in `"ratio"` mode with `nnz <= nnz(X)` and optional `normalization="scran_logcounts" \| "pf_log1p_pf" \| "log1p_cp10k"`, or dense `"decoder"`) and `protein` | Counts / sparse logcounts | `C x G`, `C x P_bio` (`C x P` if `drop_isotypes=False`) |
| `fit_whole_transcriptome_decoder` | Post-fit decoder on frozen `z`; `.predict()` returns sparse CSR `counts_denoised`, `ambient_clean`, `bc_ratio` (`O(nnz)`, optional `normalization=`), or dense `posterior`/`scale`/`bc_decoder` via `outputs="all"` | Sparse counts / logcounts / scale | `C x G_all` |
| `get_rna_dispersion_diagnostics` | `theta_cell`, `overdispersion`, `mean_count`, `shrinkage_weight`, `bimodality_score`, `high_heterogeneity_flag` | Dispersion / rank | `G x 6` |
| `get_protein_noise_decomposition` | `native`, `native_posterior`, `ambient`, `nonspecific`, `observed` (counts); `foreground_probability` ($1 - \pi_{cp}$), `positive_probability` (Bayes posterior) | Counts / probability | `C x P_bio` (`C x P` if `drop_isotypes=False`) |
| `differential_abundance_test` | Donor-level QLF-NB GLM with TMM (`log2fc`, `F_stat`, `pvalue`, `padj`, `is_complete_separation`; supports `covariates=`); legacy `method="knn_permutation"` | `log2` FC / `F` and FDR | 1 row per cell type |
| `differential_expression` | `limma::treat` EB-t (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`), raw pseudobulk stats (`raw_mean_g1/2`, `raw_lfc`, `pct_nonzero_g1/2`, `n_donors_nonzero`), protein filters (`mean_fg_prob`, `excluded_low_expression`), bootstrap/permutations | `log2` FC / moderated `t`, p, FDR | 1 row per feature |
| `get_latent_dimension_stats` / `get_split_effects` / `test_split_effects` | Per-split reconstruction effect, `donor_var_fraction`, `vanished`, OOD/IND gene scores, donor EB-t (`decoder_mode="drvi"`) | Effect / log-LFC / moderated `t` | `L` splits (`G x 2L` scores) |
| `consensus_drvi_programs` | `programs` (`tier`, `n_seeds`, `donor_var_fraction`, `u_r2`, `batch_eta2`, `sample_eta2`, `max_sample_share`, `top_sample`, `n_active_samples`, `library_corr`, `top_genes`, `members`), `usage`, `gene_scores`, `members`, `summary` | Knockout nats / variance shares | `K` programs (`C x K` usage, `G x K` scores) |
| `predict_covariate_counterfactual` | `xarray.Dataset` with `z_cf`, `rna_rate`, `protein_native`, `protein_foreground_probability`, `leverage`, `is_extrapolation`, `is_unseen_combination` | Latent / counts / leverage | `C x profile x ...` |
| `ot_counterfactual_pairing` | `coupling`, `group1_cells` (`low_support`), `group2_cells`, `ite_rna`, `ite_protein_native` (`low_support` masked to `NaN`), `summary` | Transport mass / paired `log1p` diffs | Dict of arrays / DataFrames |
| `get_sample_divergence` / `get_sample_embedding` | Pairwise donor kNN divergence / classical MDS embedding (`attrs["variance_share"]`) | Nats / arbitrary axes | `S x S` / 1 row per sample |
| `get_feature_correlation_matrix` | Posterior-sample correlation across genes and proteins | Correlation (`[-1, 1]`) | `(G+P) x (G+P)` |

```{warning}
- **Clonal RNA spikes:** Do not rely on `get_rna_posterior()` alone for extreme-abundance transcripts in rare clones (e.g., plasma-cell immunoglobulins), where shrinkage pulls counts downward; inspect `prior_conflict` alongside raw counts.
- **Unmeasured proteins and isotypes:** Unmeasured donor–protein pairs are `NaN` unless `impute_unmeasured=True`. Isotype controls carry zero native signal and are excluded when `drop_isotypes=True`.
```

## Latent utilization and modality alignment

- **{func}`~hdprovi.latent_active_units`:** Returns `n_active`, `n_total`, `active_fraction`, `effective_rank`, `min_var`, `median_var`, `max_var`, and `dim_variances`.
- **{func}`~hdprovi.evaluate_modality_alignment`:** Returns `l2_mean`, `l2_median`, `cosine_mean`, `foscttm` (lower is better), `recall_at_k_a_to_b`, `recall_at_k_b_to_a`, `modality_mixing` (`1.0` ideal), plus `knn_acc_a_to_b` and `knn_macro_f1_a_to_b` when `labels` are passed.

```python
from hdprovi import evaluate_modality_alignment, latent_active_units
u_health = latent_active_units(u_cite)
align = evaluate_modality_alignment(u_cite, u_rna_only, labels=cell_types)
```

## Diagnostic flags

{meth}`~hdprovi.HDProVI.run_diagnostics` summarizes fit health in `report.model_status`: isolated `PROTEIN_SWITCHED_OFF` markers keep `"WARN"` (listed in `report.flagged_proteins` vs. `report.passing_proteins`), whereas global, numerical, latent, isotype, or ambient-alignment failures—or collapse in `>= 25%` (`model_collapse_fail_fraction`) of measured proteins—escalate to `"FAIL"`.

| Flag | Meaning | Recommended action |
| --- | --- | --- |
| `NUMERICAL_NONFINITE` | `NaN` or `Inf` in decomposition outputs on measured cells (`FAIL`) | Inspect input counts for corrupt/extreme values and refit |
| `NO_MEASURED_PROTEINS` | No measured biological proteins for collapse checks (`WARN`) | Expected on RNA-only subsets; otherwise verify `measured_proteins_by_sample` |
| `PROTEIN_SWITCHED_OFF`, `PROTEIN_LOW_SIGNAL` | Near-zero native counts, or low/rare positive signal | Plot raw counts; verify gated positive cells or exclude denoised values for that protein |
| `ISOTYPE_LEAKAGE`, `ISOTYPE_CALIBRATION_DRIFT` | Native signal on an isotype, or fitted vs. observed isotype drift | Verify exact `isotype_names` matches and compare observed vs. fitted isotype counts |
| `AMBIENT_DOMINANCE`, `AMBIENT_CALIBRATION_DRIFT` | Counts assigned mostly to ambient, or `\|log2(mean_obs / mean_raw)\| > 1.5` | Compare raw vs. fitted means and verify per-lane empty-droplet profiles |
| `AMBIENT_COLLAPSE` | Median ambient fraction collapsed (`< 0.05` `WARN`, `< 0.01` `FAIL`) | Inspect empty-droplet quality and ambient burden anchoring |
| `AMBIENT_PROFILE_MISALIGNED`, `AMBIENT_PROFILE_WEAK_ALIGNMENT` | Ambient–cell Spearman `< 0.10` or `< 0.20` with `median_ambient_fraction < 0.05` (`FAIL`); `< 0.20` (`WARN`) | Verify antibody ordering in `ambient_profile` and empty-droplet filtering |
| `MARKER_CONCORDANCE_DROP` | Denoised protein agrees less with its paired gene than raw counts | Inspect the marker pair visually before trusting denoised counts |
| `RESIDUAL_COLLAPSE`, `BIOLOGICAL_LATENT_COLLAPSE` | `eps` collapsed (`z ≈ z_base(u)`), or `z_base(u)` collapsed (`z_base_var < 1e-6` or residual share `> 0.999`, `FAIL`) | Do not interpret donor effects (if `eps` collapsed); check convergence, KL warm-up, and metadata |
| `DONOR_LEAKAGE_IN_U`, `LOW_SAMPLE_MIXING_IN_U` | Donor identity predictable from `u`, or `knn_sample_entropy_u < 0.25` (`WARN`) | Check whether clusters reflect single donors or unshared lineages |
| `DRVI_POSTERIOR_COLLAPSE`, `DRVI_ALL_SPLITS_VANISHED` | Vanished splits under `decoder_mode="drvi"` (`> 70%` `WARN`; `100%` `FAIL`) | Inspect `get_latent_dimension_stats()` / `plot_latent_dimension_stats()`; tune KL warm-up, LR, or `n_split` |
| `DONOR_PPC_LOW_CORRELATION`, `DONOR_PPC_NONSPECIFIC`, `DONOR_PPC_LARGE_RESIDUAL` | Simulated donor means diverge from observed, or log residual `>= 2.0` (`WARN`) / `>= 3.0` (`FAIL`) | Check sample labels, donor cell counts, and outlier captures/lanes |
| `DONOR_PPC_NOT_TESTED` | All cell-type × donor strata fell below the PPC minimum cell count | Lower `DiagnosticThresholds(ppc_min_cells_per_stratum=...)` or use broader cell-type labels |
| `SEED_INSTABILITY`, `SEED_LATENT_INSTABILITY` | Estimates vary substantially across random seeds | Report only findings consistent across seeds |

```{note}
- **`AMBIENT_PROFILE_WEAK_ALIGNMENT` vs. `AMBIENT_PROFILE_MISALIGNED`:** Weak positive Spearman correlation (`< 0.20`) raises `AMBIENT_PROFILE_WEAK_ALIGNMENT` (`WARN`) and escalates to `AMBIENT_PROFILE_MISALIGNED` (`FAIL`) when `median_ambient_fraction < 0.05`; always inspect `ambient_profile_spearman` and top empty-droplet antibodies against your panel.
- **`report.has_failures` vs. `report.model_status`:** `report.has_failures` is `True` even for a single switched-off protein, whereas `report.model_status` stays `"WARN"` unless global checks fail or `>= 25%` of measured proteins collapse.
```

## Common runtime errors and warnings

| Situation | Message raised | Resolution |
| --- | --- | --- |
| Subsetted `AnnData` retains unused donor categories | `No ambient profile rows for sample keys ['D_6', 'D_7']` | Call `.cat.remove_unused_categories()` on the sample column |
| Small dataset (`< 5,000` cells) | `The default schedule was tested on data sets above 5000 cells` | Fit multiple seeds and compare against the longer schedule in the warning |
| Group completely confounded with batch | `PERMANOVA cannot separate group effects from batch effects` | Fully confounded batch and group effects cannot be separated; do not report the group effect |
| Multiple captures per biological donor | `Pass donor_key='donor' if this column names the donors` | Pass `donor_key` so cohort tests aggregate captures to biological donors |
| All strata below PPC cutoff | `The donor check tested nothing` | Lower `DiagnosticThresholds(ppc_min_cells_per_stratum=...)` or aggregate cell types |

## Next steps

- **[PBMC cohort walkthrough](pbmc_showcase.md):** Example `run_diagnostics()` and `plot_diagnostic_report()` outputs on human PBMCs.
- **[How the ambient-isotype model works](../ambient_isotype.md):** Model overview, `native_posterior`, `positive_probability`, and calibrated intervals.
- **[API reference](../api.md):** Complete signatures for every helper above.
