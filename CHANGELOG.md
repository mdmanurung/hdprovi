# Changelog

Changes that affect how you use the package.

## [Unreleased]

## 4.2.0 (2027-01-01)

### Breaking

- **Default differential abundance method (`qlf_nb` + `tmm`):** `HDProVI.differential_abundance_test()` now defaults to `method="qlf_nb"` with Robinson–Oshlack pooled TMM effective library sizes (`normalization="tmm"`) and Kish effective degrees of freedom, supporting multi-covariate (`covariates=`) and continuous (`group_key=`) designs while remaining calibrated under 10-fold cell-count imbalance and major-lineage compositional shifts. The previous `method="knn_permutation"` path remains opt-in and emits an imbalance warning above 1.5-fold group cell-count differences.

### Added

- **Opt-in DRVI split-additive RNA decoder & multi-seed consensus gene programs:**
  - Added self-contained `SplitAdditiveRNADecoder` (`decoder_mode="drvi"`) preserving HDProVI's physical `ambient_isotype` protein decoder, `u -> z` donor hierarchy, checkpoint `save()`/`load()`, `ArchesMixin` query surgery, and `WholeTranscriptomeDecoder` parity.
  - Added `consensus_drvi_programs()` for multi-seed de novo gene-program discovery with minimum-energy split off-baselines (`z_off`), count-scale pseudocount knockout damping (`add_to_counts=0.5` at `reference_library_size=1e4`), exact full-dataset two-pass chunked `usage_corr`, `u_r2`, and `library_corr` (eliminating rare-cell subsampling loss), cross-seed data-registry parity checks, post-consensus peer redundancy diagnostics (`max_peer_usage_corr`, `max_peer_gene_corr`), disjoint-seed complete-linkage clustering, and sample-dominance / batch / donor-variance diagnostics.
  - Added single-seed interpretability and collapse tools: `HDProVI.get_latent_dimension_stats()`, `HDProVI.get_split_effects()`, `HDProVI.test_split_effects()`, `check_drvi_posterior_collapse()` (integrated into `run_diagnostics()`), and `plot_latent_dimension_stats()`.
- **Exact zero-preserving sparse RNA normalization:** Added `compute_scran_size_factors()` (pure-Python Lun–Bach–Marioni pooling deconvolution with FFT-accelerated solver) and `normalize_sparse_counts()` (`scran_logcounts`, `pf_log1p_pf`, `log1p_cp10k`), integrated into `get_batch_corrected_counts(mode="ratio", normalization=...)` and `WholeTranscriptomeDecoder.predict(normalization=...)`.
- **Differential expression upgrades:** Added DESeq2 median-of-ratios counterfactual RNA size-factor normalization, general donor OLS + `limma::treat` covariate adjustment (`covariates=`) in `differential_expression()` and `get_sample_covariate_effects()`, group-blind protein low-expression/foreground filtering before Smyth EB variance pooling, raw pseudobulk diagnostic columns (`raw_lfc`, `raw_mean_g1`, `raw_mean_g2`, `pct_nonzero_g1`, `pct_nonzero_g2`, `n_donors_nonzero`), opt-in `pseudocount="auto"`, and opt-in efficiency-harmonized observed-cell `protein_mode="native_posterior"`.
- **scverse interoperability & alignment diagnostics:** Added `scvi.hub` ambient/metadata sidecar mirroring, canonical `MuData` / `LIANA+` / `scirpy` / pseudobulk interoperability, `evaluate_modality_alignment()`, and `latent_active_units()`.

### Changed

- **Documentation restructuring & prose overhaul:** Reorganized user documentation to `scvi-tools` / `scverse` guide cadence (including the new `docs/guides/drvi_programs.md` guide with rare-cell and 6-method workflow guidance), refreshed architecture and ambient-isotype plate SVGs, updated install pins to `@v4.2.0`, and polished prose across all 13 user-facing docs.

### Fixed

- **Bright-expresser posterior tail inversion & core model hardening:** Fixed `HDProVAE._bayes_posterior_positivity()` so high-count positive cells retain high `positive_probability` under `outlier_bg_prob > 0`, fixed `EncoderUZ` gradients, sample ambient prior scaling, CUDA stream safety, early-stopping KL warm-up gating, and `WholeTranscriptomeDecoder` determinism.
- **Composite-null `limma::treat` EB-t DE & counterfactual hardening:** Upgraded `HDProVI.differential_expression()` to exact McCarthy & Smyth (2009) `limma::treat` composite-null testing (`H0: |LFC| <= delta`), intersected `admissibility` support masks across contrasted groups, excluded unstained/RNA-only batches from multi-batch protein averaging (`transform_batch=None`), fixed OT mass scaling and multi-panel DE, and documented counterfactual DE explicitly as exploratory screening (recommending raw pseudobulk count GLMs from `export_pseudobulk()` for formal DE).
- **Sparse `MuData` & ambient RNA preprocessing:** Fixed sparse `MuData` zero-count batch protein indexing, stripped `adt_features` from combined RNA+ADT `LaneAmbientInput` inputs in `estimate_rna_ambient_per_sample()` with `gene_ids` alignment and opt-in `missing_lane_fallback="pooled"`, and hardened scAR initialization and sparse log statistics.
- **Checkpoint persistence, query mapping, diagnostics & statistical hardening:**
  - Persisted `_batch_protein_mask` and `n_obs_per_batch` in `HDProVAE` checkpoints with full legacy compatibility, preserved query ambient/metadata sidecars across `load_query_data()`, and added `ISOTYPE_CALIBRATION_DRIFT` and ASHA warm-up alignment.
  - Fixed paired within-donor `differential_abundance_test()` double-zero artifacts, added Wang et al. (2009) leave-one-out kNN KL bias correction in `decompose_sample_divergence()`, tightened extrapolation support masks in `predict_covariate_counterfactual()` and `ot_counterfactual_pairing()`, fixed `SplitAdditiveRNADecoder` single-batch categorical covariate double-filtering and `split_mask` block-diagonal reshape for `1 < n_split < n_latent`, and preserved exact backed vs. in-memory duplicate-index parity across `_compute_drvi_split_off_baseline()`, `get_latent_dimension_stats()`, and `get_effect_of_splits_within_distribution()`.
  - Restored `torch.distributions.Distribution._validate_args` after failed `train()` calls, supported `scipy.sparse.csr_array` in `estimate_adt_ambient()`, removed hardcoded private cluster paths from tests, fixed `SplitAdditiveRNADecoder` Sphinx autosummary inherited-member filtering, and extended CI `twine check --strict` to verify both wheels and sdists (`dist/*`).

## 4.1.0 (2026-12-29)

### Added

- **Donor-level Empirical-Bayes moderated t-tests & perturbation counterfactuals:**
  - `HDProVI.differential_expression()` adds Smyth (2004) Empirical-Bayes moderated t-test statistics (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`) on donor-level counterfactual log-expression (cutting small-n 4-vs-4 Mulè RNA null FWER from `32%` to `2%` and 10-vs-10 null FWER from `14%` to `2%`, with `0` false calls on a 51-donor `GSE194315` null split while recovering `7/7` gold sex genes in Mulè PBMCs), chunk-vectorized `delta`-consistent donor permutations, `admissibility` cell-support masking, `donor_key` automatic multi-capture collapse (refusing mixed partially-paired designs and warning when multiple samples share a donor), batch-averaged geometric-mean decoding when `transform_batch=None`, and `wt_decoder` whole-transcriptome DE.
  - `HDProVI.predict_covariate_counterfactual()` predicts counterfactual shifts for unseen or target donor covariate profiles via scale-invariant standardized ridge regression (supporting both basal synthesis and observed-donor residual transfer) with automatic Mahalanobis/hat-leverage OOD extrapolation warnings.
  - `HDProVI.ot_counterfactual_pairing()` pairs cells across two donor groups via unbalanced Sinkhorn optimal transport (`reg_m=0.2`, `low_support` NaN masking for unmatched populations) to estimate per-cell individual treatment effects (`ite_rna`, `ite_protein_native`).
- **Whole-transcriptome & ambient RNA pseudobulk export:** `HDProVI.export_pseudobulk()` adds `n_protein_cells` to `pb.obs`, streams `mean_log_rna_ambient_burden`, `rna_ambient_fraction`, `layers["rna_ambient_clean"]`, and `layers["rna_counts_denoised"]` when `rna_ambient=True`, and supports opt-in paired `adata_full` + `wt_decoder` + `wt_layer` whole-transcriptome export.
- **Per-protein conformal interval calibration & `[0, y]` count clamping:** `calibrate_protein_intervals(..., per_protein=True, observed_counts=...)` fits per-protein integer offsets (defaulting `max_offset=None` when `per_protein=True`, bringing 5-seed Mulè blinded unstained coverage from `91.5%` with `6/84` uncalibrated proteins to `100.0%` with `0/84` uncalibrated) and caps upper bounds at observed counts `y` when `observed_counts` is supplied.

### Fixed

- **Critical default `load_query_data()` Layer-2 weight drop:** Default v4.0 models omitted `qu_kwargs` when equal to `DEFAULT_QU_KWARGS`, causing `load_query_data()` to construct a 1-layer `EncoderXU_TotalVI` and silently drop Layer-2 `qu.output_nn.resnet_blocks` weights. `load_query_data()` now infers `qu_n_layers` directly from reference weights, enforces a strict zero-dropped-key guard (`load_state_dict(..., strict=True)`), preserves `rna_ambient_profile.json` sidecars across pooled/batch/sample-indexed references, and forwards integer GPU `device` indices cleanly (restoring held-out Mulè default query macro-F1 from `0.17` to `0.777` and severe OOD from `99.4%` to `0.36%`).
- **Protein background getter & efficiency centering:** `get_protein_background_mean()` and `_get_denoised_samples()` now multiply `per_batch_efficiency` into `ambient` / `native_mean` and respect `sample_protein_mask` (`impute_unmeasured=False`), eliminating ambient scale bias (`3.75 -> 9.5e-7`) and unmeasured leakage (`0% -> 100%` NaN). Hierarchical per-batch efficiency centering in `HDProVAE` now centers strictly over batches that measure each protein (`sum_Mp == 0.0`, bit-identical on full-panel models).
- **Batch-corrected counts & normalized expression:** `get_batch_corrected_counts()` now simplex-renormalizes the multi-batch geometric-mean RNA reference (eliminating AM–GM library-size shrinkage `8.5% -> 2.4e-7`), computes protein `mode="ratio"` from conditional foreground native intensity (excluding background mixing `fg` and clamps), and restricts `ref_batches` per protein to measuring batches so RNA-only batches cannot shift stained batches. `get_normalized_expression(library_size="latent")` now returns native RNA rate when `rna_ambient=True`.
- **Whole-transcriptome query prediction & ambient validation:** `WholeTranscriptomeDecoder.predict()` now subsets `adata_full` onto registered HVGs (matching `gene_ids` when available), validates manual `z` with `batch_codes`, maps unseen query samples to a mean-reference ambient fallback, uses the exact LogNormal posterior mean for `rho_full`, and wraps backed AnnData loaders in `_loader_order`. `estimate_rna_ambient()` row-filters zero droplets before float64 conversion with chunked count validation, and `estimate_rna_ambient_level()` warns when `0` lineage-marker genes qualify.
- **Cohort divergence, null-floor audit & seed combiner:** `decompose_sample_divergence()` now size-matches cell counts per cell type (`random_state=0`) and sums directed KL terms before final non-negative clamping (removing small-sample composition bias `0.279 -> 0.010`), `audit_sample_effects()` skips samples with `< 2*(k+1)` cells instead of shrinking global `k_eff`, `sample_group_test()` uses unconditional `Wd_star` whenever group sizes are unbalanced (eliminating Zimmerman pre-test null inflation while preserving exact `F` on balanced groups), `check_ambient_isotype_calibration()` excludes known unstained cells from ambient-vs-observed alignment, `plot_decontamination_diff(..., max_labels=...)` caps label clutter, and `combine_hdprovi_seed_results()` tracks `whole_transcriptome` estimand consistency and recomputes pooled `support_fraction`.

### Changed

- **Performance & scalability across inference, WT decoding, pseudobulk, diagnostics, and cohort stats:**
  - `WholeTranscriptomeDecoder` training uses an exact zero-skip Negative Binomial NLL (`lgamma` only on `x > 0`), shuffled contiguous CSR blocks, and 10% validation early stopping (patience 8), giving `1.9–4.5×` faster whole-transcriptome fits and higher non-HVG thinning Spearman (`+0.046` to `+0.059`) with 100% v4.0 checkpoint compatibility.
  - Eval-mode inference skips dead encoder branches (`1.5–1.7×` faster `get_latent_representation`) and unused RNA decoding inside protein readouts (`10.9×` faster background getter; `gate_proteins` `1.77s` on `122k × 239` `GSE194315`).
  - `export_pseudobulk()` replaces nested CSR scans with single `O(nnz)` indicator SpMM (`5.4×` faster; `3.03s` across 30 cell types on `122k` cells).
  - `run_diagnostics()` vectorizes `gate_proteins`, `cKDTree(workers=-1)` label entropy, `check_donor_ppc`, and silhouette checks (`19.5×` faster; `11.96s` on `122k × 239`).
  - `differential_abundance_test()` chunk-vectorizes donor-label permutations (`16.4×` faster, `0.0` exact p-value diff; `14.88s` for 999 permutations on `122k` cells), and `decompose_sample_divergence()` caches within-sample kNN distances (`21×` faster; `11.0s` on `122k` cells).

## 4.0.0 (2026-12-29)

### Added

- Whole-transcriptome ambient RNA estimation and opt-in RT-coupled RNA denoising: `RnaAmbientProfile`, `estimate_rna_ambient()`, `estimate_rna_ambient_level()`, and `estimate_rna_ambient_per_sample()` estimate soup composition and `q15` burden across all ~30k+ genes (row-filtering zero barcodes before column indexing and supporting Ensembl `gene_ids` alignment across lanes) and project seamlessly onto any target gene subset; `HDProVI(..., rna_ambient_profile=..., rna_ambient_prior_sd=0.5)` wires the opt-in RT-efficiency-coupled ambient RNA mixture and `O(1)`-in-`G` burden network into `HDProVAE` with JSON sidecar serialization (`rna_ambient_profile.json`) and extends `HDProVI.get_rna_posterior()` with `counts_denoised` (`p >= 0.5` gated), `ambient_clean`, `native_share`, `ambient_burden`, and `ambient_fraction`.
- Post-fit whole-transcriptome RNA denoising via `WholeTranscriptomeDecoder` and `HDProVI.fit_whole_transcriptome_decoder(adata_full, ...)`: trains a lightweight 2-layer NB (+ optional ambient) decoder on frozen `(z, batch)` over all expressed genes in sparse minibatches without degrading HVG-4k `u` mixing, purity, ADT quality, or VRAM; `.predict()` defaults to `outputs="sparse", return_sparse=True` computing `counts_denoised`, `ambient_clean`, and optional `bc_ratio` directly on CSR nonzero coordinates (`O(nnz)` memory, `scipy.sparse.csr_matrix` with `nnz <= nnz(X)`), with dense dropout-imputing readouts (`posterior`, `posterior_total`, `scale`, `bc_decoder`) opt-in via `outputs="all"`, plus `.save()`/`.load()` support.
- Dual batch-corrected RNA and protein count readouts via `HDProVI.get_batch_corrected_counts(mode="ratio" | "decoder", ref_batch=None)`: variance- and sparsity-preserving multiplicative ratio (`"ratio"`, default, returning RNA as a `scipy.sparse.csr_matrix` with exact zero preservation `nnz <= nnz(X)` and `gate_ambient=True`) and smooth dense counterfactual decoder (`"decoder"`) modes against the geometric-mean batch reference (or a named `ref_batch`), paired with explicit DE guidance (use raw + batch or ambient-clean RNA + batch for frequentist pseudobulk DE rather than batch-corrected or plug-in denoised ADT counts).
- Learned RNA NB dispersion heterogeneity/bimodality diagnostic via `HDProVI.get_rna_dispersion_diagnostics()` reporting `theta_cell`, `overdispersion`, `mean_count`, `shrinkage_weight`, `bimodality_score`, and `high_heterogeneity_flag` with an explicit warning never to plug cell-level `theta_cell` into donor-level pseudobulk DE.

### Changed

- Simplified public API signatures across `HDProVI`, `WholeTranscriptomeDecoder`, ambient preprocessing, and cohort/counterfactual methods to expose only dataset-specific and user-tuned arguments while locking empirically settled internal constants (`HDProVI.__init__` `29 -> 12` explicit args + `**model_kwargs`, `train` `20 -> 11` + `**kwargs`, `load_query_data` `11 -> 7`; locked `native_posterior_mode="gamma_poisson"`, `outlier_bg_prob=0.01`, `prior_conflict_alpha=1e-4`, `clip_ratio=(0.1, 10.0)`, `gate_ambient=True`, `density_estimator="knn"`, `decompose_sample_divergence` `method="knn"`, `statistic="auto"`, `max_exact=10000`, scAR/EB/RNA-ambient internal constants). Every dataset/panel/depth/cohort parameter (`rna_dispersion_floor`, `min_group_mean`, `switched_off_proteins`, `n_permutations`, `discordance_lfc_threshold`, `umi_bounds`, `max_adt_umi`, `min_empty_counts`/`max_empty_counts`, `min_cells`, `k`, `min_samples_per_group`, `threshold`, `min_native_counts`, `min_fold_over_background`, etc.) remains exposed, and `HDProVI.load()` remains 100% compatible with saved `v2.x` and `v3.0` checkpoints.
- `sample_divergence(..., density_estimator="knn")` now precomputes within-sample k-th distances once per sample (`O(S)`) and shares a single memory-bounded exact Euclidean `cdist` + `np.partition` pass per sample pair under `_single_blas_thread()`, giving a ~`15.7×` wall-clock speedup on 30-sample cohorts (`3.5×` vs. single-threaded `sklearn.NearestNeighbors`) while preserving `1.58e-15` exact numerical parity with R GloScope.

### Fixed

- `WholeTranscriptomeDecoder.predict()` now passes subset cell indices and deterministic `qc_rna.loc` when estimating per-cell RNA ambient burden, fixing subset/save-load drift (`273.16 -> 2.44e-4` UMI) on real 10x datasets.
- Actionable multiplexed-pool guidance: batch-indexed `AmbientProfile` errors when biological donors span multiple batches now instruct registering per-capture `sample_key` + `donor_key`, and `_resolve_sample_protein_mask()` emits a `UserWarning` when tiny (`< 20`-cell) captures are auto-inferred as partial-panel samples (`NaN` in `native_posterior`) so users can pass `override_missing_proteins=True` or filter demultiplexing spillover captures.

## 3.0.0 (2026-12-28)

### Added

- `sample_group_test(..., statistic="auto" | "F" | "Wd_star")` adds the Hamidi et al. (2019) / Alekseyenko (2014) heteroscedastic Welch-style distance statistic `Wd_star` (for both omnibus and pairwise contrasts, automatically chosen when PERMDISP `p < 0.05` and group sizes are unequal) to control unbalanced heteroscedastic null inflation.
- `HDProVI.get_rna_posterior()` now computes `prior_conflict` using the exact Monte Carlo mixture NB tail probability across posterior draws (accumulated per draw with zero-count short-circuiting) instead of plug-in `(mean, theta)` averages; `HDProVI(..., rna_dispersion_floor=...)` adds an opt-in smooth lower offset (`floor + exp(px_r)`) on RNA NB dispersion `theta` across training and inference to resist clonal-spike variance collapse.
- `check_ambient_isotype_calibration()` escalates weak rank alignment (`ambient_profile_spearman < 0.20`) to `FAIL` (`AMBIENT_PROFILE_MISALIGNED`) when `median_ambient_fraction < DiagnosticThresholds.ambient_collapse_min_fraction` (`0.05`).
- `HDProVI(..., efficiency_prior_mode="hierarchical", scale_global_priors_by_n_obs=True, fore_scale_min_margin=0.3)` adds a zero-sum cross-batch centered hierarchical Gaussian partial-pooling prior on per-batch `log_per_batch_efficiency` (enforcing `prod_b e_{bp} = 1` and `e_{0p} = 1` on single-batch cohorts so global per-protein drift cannot distort empty-droplet ratios `a_p / a_iso`) and a lower margin on `fore_scale` (and minimum foreground separation in `ambient_isotype`), and promotes all three to the default v3.0.0 protein-noise configuration (loaded `v2.x` checkpoints that omitted these arguments automatically retain their original `v2.x` values `("independent", False, 0.0)`).
- Semi-supervised unstained control anchoring via `HDProVI.setup_anndata(..., unstained_key=...)` and `HDProVI.setup_mudata(..., unstained_key=...)` (scverse-native `AnnDataManager` field that never mutates the caller's `obs` column, fills zeros gracefully on `transfer_fields()` / `load()` without `unstained_key`, clamps `native = 0` and zeroes `foreground_probability`/`positive_probability` on known unstained controls, and forwards through `load_query_data()`).
- `HDProVI(..., n_nuisance=..., nuisance_ortho_reg=...)` defaults to orthogonality regularization (`1e-2` with symmetry-breaking initialization) for new models with `n_nuisance > 1` while preserving `0.0` on legacy checkpoints, and warns if fewer than 4 isotype controls are supplied.
- `compute_lane_rna_profiles()` (scverse-native for `AnnData` and `MuData`, CP10K + `log1p`) and `estimate_adt_ambient_per_sample(..., missing_lane_fallback="rna_weighted", lane_rna_profiles=..., rna_weight_temperature=0.01)` interpolate missing capture lanes' empty-droplet soup profiles by softmax cosine RNA similarity blended `0.9 * weighted + 0.1 * pooled` while preserving per-droplet UMI scale.

### Fixed

- `HDProVI.populate_adata(..., copy=True)` now copies `adata` before `_validate_anndata()` so the caller's object is never mutated in-place.
- `HDProVI.export_pseudobulk(..., as_mudata=True)` now populates top-level `mdata.obs` with pseudobulk covariates and avoids duplicating `sample_key` as both `obs.index.name` and column.
- `HDProVI.decompose_sample_divergence()` and `HDProVI.audit_sample_effects()` now accept boolean `pd.Series` masks in `indices`, `HDProVAE.generative()` applies `@auto_move_data`, and `setup_anndata()`/`setup_mudata()` reject views and `scipy.sparse` sparse arrays (`csr_array`) with clear errors.

### Changed

- Promoted empirically optimal defaults across all 6 benchmark cohorts (Suites A–E): `HDProVI` now defaults to `efficiency_prior_mode="hierarchical"`, `scale_global_priors_by_n_obs=True`, and `fore_scale_min_margin=0.3`; protein readout methods (`get_protein_noise_decomposition`, `populate_adata`, `gate_proteins`, `protein_native_intervals`, `HDProVAE.protein_components`) now default to `native_posterior_mode="gamma_poisson"` and `outlier_bg_prob=0.01`; and `estimate_adt_ambient_per_sample()` now defaults to `eb_prior_strength=50.0` and `rna_weight_temperature=0.01`. Loaded `v2.x` checkpoints automatically preserve their saved `v2.x` model defaults (`"independent"`, `False`, `0.0`).
- Partial-panel samples with targets and 0 measured isotypes now inherit the batch baseline `softplus(nuisance_eta)` (`h = 0`) instead of hard-zeroing `nonspecific = 0` (completely RNA-only samples stay at `0`).
- Simplified `HDProVI.__init__` (`50 -> 26` parameters) and `HDProVAE.__init__` (`36 -> 14` parameters) by removing unused or superseded research toggles while preserving seamless loading of standard `v2.x` checkpoints (`CHECKPOINT_VERSION = "3.0"`).

### Removed

- Removed legacy `v1.0` / pre-rename migration shims (`HDProVI.convert_legacy_save()`, `CheckpointMigrationError`), deprecated `AmbientProfile.aligned()` alias (use `align_to_features()`), dead `lamindb` datamodule (`_datamodule.py`), dead `zarr` counterfactual writer, legacy private Wald DE helpers (`_legacy_differential_expression_for_reproducibility`, `use_vmap`), and the superseded v1 counterfactual API (`get_counterfactual_latent`, `get_counterfactual_expression`, `local_sample_enrichment`; use `sample_counterfactual_expression`, `attribute_sample_shifts`, `differential_abundance_test`, and `differential_expression`).
- Removed superseded `HDProVI.__init__` / `HDProVAE.__init__` experimental arguments (`hierarchy_mode`, `u_encoder_mode`, `residual_prior_mode`, `spec_defaults`, `u_prior="vamp"`, `u_prior_mixture`, `u_prior_scale`, `u_prior_supervision`, `u_prior_label_weight`, `u_prior_init_seed`, `init_prior_from_data`, `freeze_prior_after_init`, `z_u_prior`, `z_u_prior_scale`, `learn_z_u_prior_scale`, `use_map`, `scale_observations`, `kl_u_weight`, `kl_z_weight`, `anneal_protein_likelihood`, `protein_likelihood_weight`, `protein_background_source`, `ambient_efficiency`, `u_invariance_weight`, `u_invariance_mode`) and `HDProVI.load()` semantic-override arguments. Standard `v2.x` checkpoints using the old defaults load directly; checkpoints relying on removed non-default modes raise a clear `ValueError`, and new calls passing removed kwargs raise `TypeError`.

## 2.1.0 (2026-12-28)

### Added

- `HDProVI.get_rna_posterior()` returns RNA expression with error bars: the mean, a credible interval for each cell's realized Gamma-Poisson rate, the log-scale SD of that rate, and `prior_conflict` (a boolean indicator from a two-sided Negative Binomial prior-predictive tail check at `prior_conflict_alpha=1e-4` flagging extreme outliers such as plasma-cell antibody clones), given the cell's own count. On three data sets the 90% interval held 89-90% of counts the model had not seen, for genes with an expected count of 2 or more. It can be far too low for genes that are very high in a few cells, such as the antibody genes of a plasma cell clone.
- `HDProVI.populate_adata()` populates an `AnnData` or `MuData` in-place (unless `copy=True`) with `X_hdprovi_u`, `X_hdprovi_z`, `native_posterior`, `positive_probability`, and an optional QC summary in `uns[qc_key]`. When `impute_unmeasured=True`, unmeasured protein entries are filled from their latent-conditioned prior predictions (`native` and `foreground_probability`).
- Opt-in count-conditioned and aggregate-robust protein posterior in `HDProVI.get_protein_noise_decomposition()` (and `HDProVAE.protein_components()`), propagated into `HDProVI.gate_proteins()` and `protein_native_intervals()`: `native_posterior_mode="gamma_poisson"` (default `"prior_mean"`) computes `native_posterior` from the conjugate Gamma-Poisson foreground posterior conditioned on the observed protein count, and `outlier_bg_prob` in `[0, 0.5)` (default `0.0`) mixes a heavy-tailed aggregate-contaminant component into the background likelihood of `positive_probability` to suppress off-target antibody aggregate spikes while preserving on-target calls. `protein_native_intervals()` adds `estimand="count" | "rate"` (default `"count"`): under `"gamma_poisson"`, `"count"` draws from the exact shared-dispersion `BetaBinomial(y, theta * share, theta * (1 - share))` count split compatible with `calibrate_protein_intervals()`, while `"rate"` draws from the full Gamma-Beta rate posterior `p * Gamma(theta + y, theta / mu_fg + 1)` and is rejected by integer-offset `calibrate_protein_intervals()`.
- Opt-in dataset-size scaling for global protein priors: `HDProVI(..., scale_global_priors_by_n_obs=True)` (default `False`) scales batch-indexed protein efficiency priors and per-batch nonspecific intercepts by each cell's batch cell count `N_{b(c)}` (and shared nonspecific loadings by total cell count) so global prior weight does not grow linearly with dataset or batch size.
- `HDProVI.export_pseudobulk()` now defaults to `protein_key="native_posterior"` (with `protein_key="native"` available to recover the prior foreground expectation), adds `obsm["protein_background"]` (and MuData layer `"background"`), records `protein_key` in `uns`, and warns to run formal frequentist protein count-GLM tests on `obsm["protein_raw"]` with `batch` and `mean_log_ambient_burden` covariates.
- `HDProVI.train(..., device_cache=True)` adds an explicit opt-out (`device_cache=False`) for the CUDA device-cached training dataloader.
- Two-tier `DiagnosticReport` status (`model_status`, `flagged_proteins`, `passing_proteins`) separating global model health from per-protein flags, plus `AMBIENT_PROFILE_MISALIGNED` (`FAIL`, Spearman `< 0.10`) and `AMBIENT_PROFILE_WEAK_ALIGNMENT` (`WARN`, Spearman `< 0.20`) in `check_ambient_isotype_calibration()` when the empty-droplet ambient profile has negative or weak rank correlation with mean observed cell protein counts.
- `estimate_adt_ambient_per_sample(..., missing_lane_fallback="error" | "pooled")` allows explicit pooled empty-droplet fallback (with warning) for lanes missing raw droplet inputs while keeping `"error"` as the strict default.

### Fixed

- `HDProVI.load_query_data()` now expands the persistent `n_obs_per_sample` buffer across reference and new query donors instead of raising `FeatureMismatchError` when the reference model was trained with `scale_observations=True` or `scale_global_priors_by_n_obs=True`.
- Batch-indexed global protein priors under `scale_global_priors_by_n_obs=True` now divide by each cell's batch cell count `N_{b(c)}` rather than total dataset `N`, matching the batch-indexed parameter multiplicity.
- RNA-only donors in batch-indexed ambient mode now fall back to `ambient_burden_prior_loc + batch_ambient_log_scale` instead of `ambient_burden_prior_loc` alone, anchoring their imputed ambient burden to the empty-droplet total count rather than `exp(0)`.
- Unmeasured proteins (including all proteins for RNA-only donors) are now masked out of the protein efficiency prior (`lkl_back_pro`), so unmeasured features contribute zero efficiency-prior loss and gradient.

### Changed

- Centralized private `scvi-tools` imports in `hdprovi._scvi_compat` and decomposed `HDProVI` internally into cohesive mixins (`_io_mixin`, `_cohort_mixin`, `_counterfactual_mixin`, `_diagnostics_mixin`) with no public API change.

### Removed

- Removed the unused `lamin` optional dependency extra (`pip install hdprovi[lamin]`) and unused `dask` and `zarr` core dependencies from `pyproject.toml`; the datamodule refuses the `lamindb` backend unconditionally.

## 2.0.0 (2026-12-24)

Major multi-donor, multi-modal, and diagnostic upgrade built on the harmonized `hdprovi.{preprocessing,module,model,diagnostics}` architecture while preserving `v1.0` architecture defaults (`n_latent=30`, `n_latent_u=10`, `u_prior="mog"`) and making `protein_noise_model="ambient_isotype"` the explicit default.

### Breaking

- `protein_noise_model` defaults to `"ambient_isotype"`, and `"auto"` is removed. The model needs `ambient_profile` and `isotype_names` and raises `ValueError` / `AmbientProfileError` without them. Pass `protein_noise_model="totalvi"` if you have neither. Saved models load as they were saved.
- Internal private modules moved into `hdprovi.preprocessing`, `hdprovi.module`, `hdprovi.model`, and `hdprovi.diagnostics`. Legacy `v1.0` and pre-rename checkpoints continue to load via `HDProVI.load()` and can be migrated explicitly to `v2.0` sidecars via `HDProVI.convert_legacy_save()`.
- `mudata>=0.3` is now a core dependency (`requires-python >= 3.12`).
- One name per concept across the public API. There are no deprecation aliases; rename these in your calls and in any code that reads the results:

  | Old | New | Where |
  | --- | --- | --- |
  | `n_samples`, `n_mc_samples`, `r` (Monte Carlo draws) | `n_draws` | `get_protein_noise_decomposition`, `gate_proteins`, `run_diagnostics`, `add_decontamination_diff`, `get_decontamination_diff`, `export_pseudobulk`, `sample_counterfactual_expression`, `get_protein_background_mean`, `get_feature_correlation_matrix`, `differential_abundance`, `get_sample_divergence` and `sample_divergence`, and the `check_*`, `protein_cell_diff` and `protein_feature_diff` diagnostics (`get_normalized_expression` keeps scvi's `n_samples`) |
  | `sample_cov_key`, `groupby` | `group_key`, `cell_type_key` | `differential_abundance_test` |
  | `cell_subset_key`, `cell_subset` | `cell_type_key`, `cell_type` | `differential_expression` |
  | `groupby` (cell groups) | `cell_type_key` | `export_pseudobulk`, `get_local_sample_distances`, `get_sample_covariate_effects` |
  | `groupby` (any obs column) | `group_key` | `get_decontamination_diff`, `protein_feature_diff` |
  | `batch_idx` | `transform_batch` (int code or category name) | `sample_counterfactual_expression`, `attribute_sample_shifts`, `get_sample_covariate_effects`, `differential_expression`, `get_local_sample_distances` |
  | `rna_size_factor` | `library_size` | `get_feature_correlation_matrix` |
  | `mask_unmeasured=True` | `impute_unmeasured=False` (inverted) | `get_protein_noise_decomposition`, `get_normalized_expression` |
  | `use_mean` | `give_mean` (the alias is removed from `get_latent_representation`) | `get_latent_representation`, `get_local_sample_representation`, `get_local_sample_distances` |
  | `allow_untrained_samples=True` argument | `model.allow_untrained_samples = True` attribute | counterfactual and local-sample methods |
  | result key `"prot"` | `"protein"` | MuData of `export_pseudobulk` |
  | result keys `"rna_lfc"`, `"protein_lfc"` | `"rna"`, `"protein"` | `attribute_sample_shifts` |
  | result columns `level_a`, `level_b` | `group_a`, `group_b` | `differential_abundance_test` |
  | `DataArray` without `groupby` | `Dataset` with variable `"cell"` | `get_local_sample_distances` |
  | `dens="GMM"`, `random_state=None` defaults | `dens="KNN"`, `random_state=0` | `get_sample_divergence`, `sample_divergence`, `differential_abundance_test`, `get_outlier_cell_sample_pairs` |
  | result attr `batch_idx` | `transform_batch` | counterfactual result datasets |
  | `dens="KNN"` / `"GMM"` | `density_estimator="knn"` / `"gmm"` (lower case, as in `differential_abundance_test`); divergence attr `"dens"` is now `"density_estimator"` | `get_sample_divergence`, `sample_divergence`, `audit_sample_effects`, `get_sample_embedding` |
  | `knn_k` | `k` (as in `get_sample_divergence`) | `differential_abundance`, `differential_abundance_test` |
  | `stability_n_boot` | `n_bootstrap` (as in `differential_expression`) | `get_sample_embedding` |
  | `zarr_path`, `zarr_chunks` (always raised) | removed | `get_counterfactual_latent`, `get_counterfactual_expression` |
  | `hdprovi.module.build_u_prior`, `init_u_prior`, `kl_u`, `RESIDUAL_ACTIVE_THRESHOLD`, `residual_collapse_metrics` | no longer exported; the module methods of the same names stay | `hdprovi.module` |

  Default training schedule: `train()` now runs 150 epochs with a KL warm-up of 100 epochs, the schedule the benchmarks used. With another `max_epochs`, warm-up takes two thirds of it, at most 100 epochs. Before, the epochs came from the number of cells and warm-up took `0.75 * n_obs` steps, so by calculation the KL weight ended near 0.69 for 54,000 cells and 0.38 for 100,000. Fits with default arguments give new numbers. Query models keep the old schedule.

  Added: `drop_isotypes` on `get_protein_noise_decomposition`, and `donor_key` on `setup_anndata` and `setup_mudata`, which `differential_abundance_test` and `sample_group_test` use when you pass none.

### Added

- **Dual lane/sample-indexed `AmbientProfile` & aggregate QC:** `estimate_adt_ambient_per_sample()` and `LaneAmbientInput` support per-sample and hashed multi-donor lane estimation (`scAR` multinomial default, optional `umi_window`, `max_adt_umi` aggregate filtering with upper-tail QC warnings, shape validation, and `empirical_bayes` shrinkage) with strict no-silent-broadcast enforcement and empirical empty-droplet total-count burden anchoring across pooled, per-batch, and per-sample/lane profiles (`batch_ambient_log_scale` / `sample_ambient_log_scale`).
- **Native `MuData` & partial-panel / RNA-only masking:** `HDProVI.setup_mudata()`, sample-level protein mask $M \in \{0,1\}^{S \times P}$ (`measured_proteins_by_sample` or auto-inference), NaN-safe masked protein likelihood, masked encoder/nuisance branches, and automatic per-sample `ambient_isotype` → `ambient` → `rna_only` noise-mode fallback (`sample_noise_modes_`).
- **Exact Bayes posterior protein positivity, `native_posterior`, & effect-size gating:** `get_protein_noise_decomposition()` returns `positive_probability` ($P(\text{fg} \mid y, z, c, h)$ in log-space) and `native_posterior` ($P(\text{fg} \mid y, z, c, h) \cdot e_{bp} S_{cp}$, within-lineage rank agreement `0.84` on Mulè PBMCs) alongside `mask_unmeasured=True|False`, plus `gate_proteins()` and decontamination diffs with optional `min_native_counts` / `min_fold_over_background` compound gating.
- **Opt-in isotype-anchored nonspecific regularization:** `HDProVI(..., nonspecific_nonnegative=True, nonspecific_isotype_reg=0.05..0.2)` constrains nonspecific loadings $\Lambda_p \ge 0$ via softplus and applies a one-sided upper-bound shrinkage of target proteins' nonspecific intercepts and loadings toward the isotype controls.
- **Modality-dropout training (`protein_dropout_rate=0.15` default) & KL-gated scheduling:** Randomly masks protein inputs to `qu` during training (cutting the CITE-seq vs. RNA-only `u` gap by `35-49%` across two query refits, one reference seed), gates `early_stopping` (`early_stopping_after_kl_warmup=True`) and `reduce_lr_on_plateau` behind KL warm-up completion, and eliminates CUDA-graph `AccumulateGrad` stream-mismatch references on replay.
- **Rare-population-aware collapse guard, `native_posterior` stability, & DE pseudocount:** `DiagnosticThresholds.rare_marker_fg_p995=0.50` protects rare-population markers (e.g. pDC `CD303_PROT`); `check_donor_ppc(group_key=...)` skips small strata (`ppc_min_cells_per_stratum=5`); `summarize_protein_seed_stability()` and `check_seed_stability()` default to `native_posterior`; `differential_expression()` scales default RNA `pseudocount` to `0.5 * (library_size / 1e4)` and adds `min_group_mean`; `get_outlier_cell_sample_pairs()` supports `threshold_mode="per_sample"` and `require_matched_modality=True`.
- **Cell-keyed Philox counterfactual draws & OOD support tiers:** `sample_counterfactual_expression()` uses cell-ID-keyed Philox draws invariant to `batch_size`/order and records `attrs["random_state"]`; `get_query_ood_diagnostics()` adds `distance_ratio` and `support_tier` (`"in_support"`, `"moderate_shift"`, `"severe_ood"`), while `prepare_query_anndata()` / `prepare_query_mudata()` validate raw counts and query surgery locks frozen BatchNorm layers in `eval()` mode.
- **Executable diagnostics suite (`hdprovi.diagnostics`):** `model.run_diagnostics()` returns a `DiagnosticReport` (`flags`, `tables`, `metrics`, `to_dict()`, `to_markdown()`, lazy `plot()` / `plot_decontamination()`) covering protein collapse, ambient/isotype calibration, RNA-protein marker concordance, latent disentanglement, donor posterior predictive checks, and cross-seed stability (`latent_stability`, `summarize_protein_seed_stability`).
- **scCustomize-style pre/post decontamination diagnostics:** `protein_cell_diff()` / `model.add_decontamination_diff()`, `protein_feature_diff()` / `model.get_decontamination_diff()`, `summarize_cell_diff_by_sample()`, and lazy `plot_decontamination_diff()` comparing raw vs. denoised native ADT counts and splitting removed signal into ambient vs. nonspecific shares.
- **Ambient-clean counterfactual decoding, donor-bootstrapped DE, and pseudobulk export:** Unblocked `sample_counterfactual_expression()`, space-aware `get_local_sample_distances(space="latent"|"rna"|"protein_native")`, `attribute_sample_shifts()`, `get_sample_covariate_effects()`, donor-bootstrapped `differential_expression(group1=..., group2=...)` with optional donor-label permutation calibration (`n_permutations`, retaining fail-closed guard on ungrouped calls), and `export_pseudobulk()` (`dict[str, AnnData]` or `as_mudata=True`) for PyDESeq2 / edgeR / dreamlet.
- **Design-aware cohort statistics:** `check_design()`, donor-blocked/paired/stratified `differential_abundance_test()`, `sample_group_test()` (PERMANOVA, PERMDISP, pairwise BH, donor/batch-aware permutations), `get_sample_divergence(latent="z"|"u", min_cells=..., max_cells_per_sample=...)`, `get_sample_embedding(stability_n_boot=...)` with `variance_share` and Procrustes stability, `decompose_sample_divergence(ridge=...)` (composition vs. state shift), and `audit_sample_effects()` (half-sample null floor).
- **Surgical query-to-reference mapping (`ArchesMixin`) & migration:** `prepare_query_anndata()`, `prepare_query_mudata()`, `load_query_data()` (preserving reference weights and `[:S_ref]` rows of both `qu` and `qz` sample tables bit-identically across CITE-seq, partial-panel, and RNA-only queries), `get_query_ood_diagnostics()`, `v2.0` sidecar checkpoints (`hdprovi_meta.json`, `ambient_profile.json`, `sample_protein_mask.npz`), and `convert_legacy_save()`.
- **Per-cell native-count intervals:** `protein_native_intervals()` pools count draws across training seeds (default 100 draws per seed) and reports quantiles, the mean and the between-seed share; `calibrate_protein_intervals()` fits a count offset on control cells with native = 0 and labels each protein `calibrated` or `uncalibrated`; `get_protein_noise_decomposition(quantiles=...)` adds one-fit `native_count_q<level>`. On Mulè unstained cells kept out of training, 6 of 84 proteins (CD18, HLA-ABC, CD5, ...) stay uncalibrated under a single global offset.
- **Warnings where a result is weak:** `differential_expression()` warns below 8 donors per group. With `n_permutations`, it says how many features must share the smallest p-value before one can be called. `sample_group_test()` warns when cells per sample differ more than 1.5-fold between groups. Group tests warn when a donor-like column shows repeated donors and no `donor_key` is given.
- **A donor check that tested nothing says so:** `check_donor_ppc()` returned `PASS` when every group had too few cells. It now adds the flag `DONOR_PPC_NOT_TESTED`.
- **Memory check:** `get_feature_correlation_matrix(max_gb=4.0)` raises before it allocates more than that.
- **Docs:** pages on scope and limits, on reading the outputs (with common failures) and on the defaults. Every named parameter of a public function is described, and a test keeps it so.
- **`run_autotune()` for `MuData` & ambient profiles:** Forwards `protein_noise_model`, `ambient_profile`, `isotype_names`, and `measured_proteins_by_sample` to Ray workers.

### Fixed

- Counterfactual `u` encoding (`get_counterfactual_latent`, `get_counterfactual_expression`, `local_sample_enrichment`) now applies the protein mask used in training, so partial-panel and RNA-only donors get their trained `u` (before: gaps of 0.1-1.0 on a mixed-panel fixture; full-panel donors were not affected).
- `differential_expression(n_permutations=...)` counts a donor split and its mirror image once when groups are equal in size. The smallest p-value it reports is now the attainable one.
- `check_protein_collapse`: the rare-population exemption (`rare_marker_fg_p995`) now covers the native-fraction rule too. A rare marker with a low native share is `WARN` (`PROTEIN_LOW_SIGNAL`), not `PROTEIN_SWITCHED_OFF`, so `differential_expression` no longer drops it.
- `sample_group_test` raises a `UserWarning` when PERMDISP finds unequal group spread (p < 0.05); PERMANOVA p-values can then be too small (28% rejection under a null with 8 vs 24 donors and 2x spread).
- `get_query_ood_diagnostics()` compared query cells with themselves after mapping from a saved folder or reloading a query model. `train()` now keeps the reference cells' `u`, `save()` stores it (`ref_u_posterior.npy`, one row per cell), and the call raises when it is unknown. `load()` computes a missing one only when the data are the training cells, matched by their names.
- `save()` no longer runs the model, so it works after the training data changed in place and leaves the random state alone. Genes renamed in place are accepted. If genes were removed or reordered in place, it raises before writing anything.
- A `train()` call that raises keeps the reference `u` and the VampPrior training split. A query model keeps its reference `u` after `train()` unless the `u` encoder changed.
- A CITE-seq query on a reference with a pooled or per-batch ambient profile got a per-sample ambient scale that the reference never used, which inflated query ambient counts many-fold.
- A reference loaded on a subset of its cells gave a lane-indexed profile an ambient scale of 0 for absent samples. Query mapping raises when a sample's batch or scale is unknown.
- A `MuData` model could not be loaded after it had been loaded and saved once. `convert_legacy_save()` repairs such a folder. It also wrote modality names as gene names for `MuData` folders, left out their saved data and failed on an in-place conversion with saved data.
- A `MuData` whose protein modality had another row order than the RNA modality was read by position at inference. It now raises.
- `convert_legacy_save()` turned a query-model folder into a reference-model folder.
- Query mapping gives the same query model from a loaded reference and from its folder, for the same seed. It no longer runs the reference on its cells, so numbers differ from early 2.0.0 builds.
- `convert_legacy_save()` broke 1.0.0 models fitted with one ambient profile per batch: they failed to load or gave donors another batch's profile.
- `differential_abundance()` keeps `coords['sample']` in `sample_order` when `sample_key` is also in `sample_cov_keys`, so `log_probs` columns are no longer mislabelled. Covariate keys named like an output dimension (`cell_name`, `sample`, `<key>_enrichment`) now raise `ValueError`.
- `get_sample_covariate_effects(include_features=True)` returned a number, such as 0.0, in `protein_native_log2_beta` for a covariate level that no donor measuring the protein has. It now returns NaN for every term those donors cannot identify, matching `attribute_sample_shifts` and `differential_expression`.
- After a folder without a record of its training cells was loaded with other data and saved again, a later `load()` took those cells for the reference. The saved model now stays unverified until `train()`.
- `load_query_data()` raises for an untrained reference instead of mapping onto its initial weights.
- A query model lost the adversarial batch classifier of its reference, so `train()` ran without it.
- `convert_legacy_save()` marked every protein of a partial panel as measured. It now keeps the mask of the source folder.
- An `AmbientProfile` with numpy scalars or arrays in `settings` failed in `save()`, and therefore in query mapping from a loaded model.
- `train()` warns, and keeps no reference `u`, when a fit ends with non-finite weights.
- Mapping queries from a saved folder gave every sample of a one-profile-per-batch reference the average ambient profile. It now uses each sample's own batch, which `save()` records. For a folder saved before this, load it with its training data and pass the loaded model.
- Compute MDS axis shares from `variance_share` over all positive eigenvalues rather than only kept axes.
- Subsample large samples (`max_components_per_sample=2000`) in `differential_abundance()` to prevent quadratic kernel memory blowups.
- Anchor per-sample ambient burden to empirical empty-droplet total counts so high-ambient lanes do not leak soup into native protein DE or pseudobulk estimates.
- `get_sample_embedding(divergence=..., n_bootstrap=...)` now resamples the exact cells recorded in `divergence.attrs["cell_indices"]` and raises when no sample survives filtering.
- `differential_abundance_test(sample_subset=...)` now restricts cell-level scoring and `n_cells` to the selected samples; `check_design(sample_subset=...)` scopes metadata validation to the selected samples and accepts `batch_key == sample_key` / `donor_key == sample_key`.
- `load_query_data()` now codes query covariates, labels, batches, and panels with reference categories (preserving replaced values in `obs[col + "_query"]`), validates gene/protein overlap and raw counts, keeps frozen BatchNorm statistics during query training, and supports partial-panel query ambient profiles without hand padding; `prepare_query_mudata(rna_mod=..., prot_mod=...)` normalizes modality names to the reference's.
- Backed `AnnData` queries with unsorted or repeated `indices` now preserve request order across counterfactual and expression getters; `sample_counterfactual_expression()` masks sample-unmeasured proteins and isotypes consistently, and `combine_hdprovi_seed_results()` verifies v2 counterfactual estimand settings across seeds.
- `check_protein_collapse()` and concordance flags now report the exact rule and threshold that fired, and `differential_expression()` warns with the names of any proteins excluded by `exclude_switched_off=True`.

### Known limits

- **Ambient can drift into native protein.** In `ambient_isotype` and `ambient` fits the learned protein efficiency and the per-cell burden both set the ambient level, and the empty-droplet anchor fixes neither. More optimiser steps make it worse. On an 8-donor test cohort of 480 cells, an ambient-only protein with true native count 1.2 got 7.0-7.4 after 400 epochs at batch size 64, and it was already called differential after 100. With the default model and schedule it got 1.1-1.8 (3 seeds), but then only 1 of 3 fits found the real donor effects; 400 epochs with the earlier warm-up found them in 3 of 3 and gave 2.9-3.4. Opt-in mitigation: `ambient_efficiency="observed", ambient_burden_prior=(0.0, 0.25)` [note: `ambient_efficiency` was removed in 3.0.0 and `ambient_burden_prior` was locked internally in 4.0.0]. On real data it removed no background on MALT tumour cells and weakened the Mulè RPS4Y1/XIST sex effect, so the defaults stay `"scaled"` and `(0.0, 2.0)`. Checkpoints saved without the option load as `"scaled"`. Tests: `tests/test_ambient_burden_drift.py` (the default case is a strict xfail).
- **Default training is benchmarked from 5,527 to 122,192 cells.** Below 5,000 cells `train()` warns: in simulations it missed real donor effects in 3 of 24 fits, against 0 of 24 with 400 epochs and the earlier warm-up, which left more background.
- **A kind of cell left out of training keeps its background.** Under v2.0 prior-mean readouts, the model removed 75.6% of the counts of Mulè unstained cells it had trained on, but 5.6% when they were kept out (5 seeds each; improved in v3.0/v4.1 via `gamma_poisson` `native_posterior` and hierarchical efficiency priors). Earlier 2.0.0 drafts gave the first number as held out; that was wrong.
- **Abundant proteins can get native counts in unstained cells.** On Mulè, 6 of 84 proteins did, led by CD18 and HLA-ABC. Check them with unstained cells kept out of training (`calibrate_protein_intervals()`).
- **`sample_group_test()` depends on cells per sample.** With no real difference, it rejected 55-58% of nulls at 100 against 1,000 cells per sample. Use `max_cells_per_sample`.
- `u` depends on the sample by default, so it can carry donor information.
- Posterior widths of `u` and `z` were too narrow in simulation in 1.0.0 and were not checked again. Do not compare sample distances between cell types.

- Donor-bootstrapped `differential_expression()` `expected_fdr` is heuristic rather than formal frequentist error control: raising the default RNA `pseudocount` to `0.5 * (library_size / 1e4)` reduces shuffled 10-vs-10 null splits with at least one call on Mulè PBMCs from `69` to `17` of `100` (`0.32` genes per split; `9` of `100` sex-balanced splits; protein calls in `1-2%` of splits), and with 4 donors per group the simulated false discovery proportion stays `44-52%`. Use `export_pseudobulk()` with PyDESeq2, edgeR or dreamlet for formal hypothesis testing.
- `get_query_ood_diagnostics()` can still flag slightly more cells in RNA-only queries than CITE-seq queries (even with default `protein_dropout_rate=0.15` bringing held-out Mulè CITE-seq vs. RNA-only `is_ood` to `7.2%` vs. `9.7%`, with `1.0%` vs. `1.4%` `severe_ood` in the PBMC showcase refit). Read `is_ood`, `distance_ratio`, and `support_tier` against the query's modality.
- `z` separates donors more strongly than totalVI even under a null donor effect; use `u` for cell maps and pair `get_sample_divergence()` with `audit_sample_effects()` before interpreting sample separation.
- Under `ambient_isotype`, proteins with very low counts or colinear nonspecific binding can still be left flat; always inspect `model.run_diagnostics()` and `model.get_decontamination_diff()`.

## 1.0.0 (2026-12-09)

First stable release.

### Breaking

- `get_latent_representation()` returns `u` by default. Pass `give_z=True` for `z`.
- `protein_noise_model` defaults to `"auto"`: `"ambient_isotype"` when you pass `ambient_profile` and `isotype_names`, otherwise `"totalvi"` with a warning.
- New model defaults: `n_latent=30`, `n_latent_u=10`, a two-layer `u` encoder, and `train()` with `lr=2e-3` and no learning-rate schedule. Old checkpoints load with their saved settings.
- Under the ambient protein models, `get_normalized_expression` returns native (denoised) protein counts. Pass `include_protein_background=True` for native, ambient and nonspecific together.
- Unmeasured proteins are `NaN` in protein outputs.
- scvi-tools is pinned to `>=1.5.2,<1.6`.
- `load_query_data`, `minify_adata` and `setup_mudata` raise `NotImplementedError`.
- Removed experimental options: protein residual latent, protein-only latent, learned ambient profile and related arguments, batch embedding, sample-embedding shrinkage, `gmm_model="vve"`, `readout="posterior"` and the `"scale_floor"` density estimator. Checkpoints that stored them no longer load.

### Added

- Ambient protein models (experimental): `protein_noise_model="ambient"` and `"ambient_isotype"`, `preprocessing.estimate_adt_ambient` and `get_protein_noise_decomposition`.
- `differential_abundance_test`: a permutation test over donors for each cell group, with at least 8 samples per level by default.
- `density_estimator="knn"` for `differential_abundance`.
- `get_sample_divergence` and `get_sample_embedding`: compare whole samples, after GloScope.
- `run_autotune` for hyperparameter search (`pip install "hdprovi[autotune]"`).
- `protein_likelihood_weight` (experimental, default 1.0).

### Fixed

These fixes change results:

- A second `train()` call, or `train()` after `load`, now runs in training mode.
- `differential_abundance(omit_original_sample=False)` no longer lets a cell count itself.
- Backed AnnData returns rows in the order you request.
- `HDProVI.load` and queries raise when gene or protein names or their order differ from training.
- `combine_hdprovi_seed_results` raises or warns when seeds were run with different settings.
- `get_protein_foreground_probability(protein_list=...)`, `get_latent_library_size`, `get_normalized_expression(library_size=None)` and posterior predictive protein samples return correct values.

### Known limits

- `z` separates donors far more than totalVI does, also where there is no donor effect. Use `u` for cell maps.
- Do not compare sample distances between cell types.
- Posterior widths of `u` and `z` are too narrow in simulation.
- The differential abundance test was checked in one null setting only (type-I error 0.034 at a nominal 0.05, 8 against 8 donors).
- The ambient protein models are not shown to beat dsb. `"totalvi"` and the ambient models can set some proteins to zero or leave them flat, so check proteins with low counts.
