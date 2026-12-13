# Changelog

Changes that affect how you use the package.

## 2.0.0 (Unreleased)

Major multi-donor, multi-modal, and diagnostic upgrade built on the harmonized `hdprovi.{preprocessing,module,model,diagnostics}` architecture while preserving `v1.0` benchmarked defaults (`n_latent=30`, `n_latent_u=10`, `u_prior="mog"`, `protein_noise_model="ambient_isotype"`).

### Breaking

- `protein_noise_model` defaults to `"ambient_isotype"`, and `"auto"` is removed. The model needs `ambient_profile` and `isotype_names` and raises `ValueError` / `AmbientProfileError` without them. Pass `protein_noise_model="totalvi"` if you have neither. Saved models load as they were saved.
- Internal private modules moved into `hdprovi.preprocessing`, `hdprovi.module`, `hdprovi.model`, and `hdprovi.diagnostics`. Legacy `v1.0` and pre-rename checkpoints continue to load via `HDProVI.load()` and can be migrated explicitly to `v2.0` sidecars via `HDProVI.convert_legacy_save()`.
- `mudata>=0.3` is now a core dependency (`requires-python >= 3.12`).

### Added

- **Dual lane/sample-indexed `AmbientProfile`:** `estimate_adt_ambient_per_sample()` and `LaneAmbientInput` support per-sample and hashed multi-donor lane estimation (`scAR` multinomial default, optional `umi_window`, and `empirical_bayes` shrinkage) with strict no-silent-broadcast enforcement and empirical empty-droplet total-count burden anchoring.
- **Native `MuData` & partial-panel / RNA-only masking:** `HDProVI.setup_mudata()`, sample-level protein mask $M \in \{0,1\}^{S \times P}$ (`measured_proteins_by_sample` or auto-inference), NaN-safe masked protein likelihood, masked encoder/nuisance branches, and automatic per-sample `ambient_isotype` → `ambient` → `rna_only` noise-mode fallback (`sample_noise_modes_`).
- **Exact Bayes posterior protein positivity & gating:** `get_protein_noise_decomposition()` returns `positive_probability` ($P(\text{fg} \mid y, z, c, h)$ in log-space) alongside `mask_unmeasured=True|False`, plus `gate_proteins()`.
- **Executable diagnostics suite (`hdprovi.diagnostics`):** `model.run_diagnostics()` returns a `DiagnosticReport` (`flags`, `tables`, `metrics`, `to_dict()`, `to_markdown()`, lazy `plot()` / `plot_decontamination()`) covering protein collapse, ambient/isotype calibration, RNA-protein marker concordance, latent disentanglement, donor posterior predictive checks, and cross-seed stability (`latent_stability`, `summarize_protein_seed_stability`).
- **scCustomize-style pre/post decontamination diagnostics:** `protein_cell_diff()` / `model.add_decontamination_diff()`, `protein_feature_diff()` / `model.get_decontamination_diff()`, `summarize_cell_diff_by_sample()`, and lazy `plot_decontamination_diff()` comparing raw vs. denoised native ADT counts and splitting removed signal into ambient vs. nonspecific shares.
- **Ambient-clean counterfactual decoding, donor-bootstrapped DE, and pseudobulk export:** Unblocked `sample_counterfactual_expression()`, space-aware `get_local_sample_distances(space="latent"|"rna"|"protein_native")`, `attribute_sample_shifts()`, `get_sample_covariate_effects()`, donor-bootstrapped `differential_expression(group1=..., group2=...)` (retaining fail-closed guard on ungrouped calls), and `export_pseudobulk()` (`dict[str, AnnData]` or `as_mudata=True`) for PyDESeq2 / edgeR / dreamlet.
- **Design-aware cohort statistics:** `check_design()`, donor-blocked/paired/stratified `differential_abundance_test()`, `sample_group_test()` (PERMANOVA, PERMDISP, pairwise BH, covariate adjustment), `get_sample_divergence(latent="z"|"u", min_cells=..., max_cells_per_sample=...)`, `get_sample_embedding(stability_n_boot=...)` with `variance_share` and Procrustes stability, `decompose_sample_divergence()` (composition vs. state shift), and `audit_sample_effects()` (half-sample null floor).
- **Surgical query-to-reference mapping (`ArchesMixin`) & migration:** `prepare_query_anndata()`, `prepare_query_mudata()`, `load_query_data()` (preserving reference weights and `[:S_ref]` rows of both `qu` and `qz` sample tables bit-identically across CITE-seq, partial-panel, and RNA-only queries), `get_query_ood_diagnostics()`, `v2.0` sidecar checkpoints (`hdprovi_meta.json`, `ambient_profile.json`, `sample_protein_mask.npz`), and `convert_legacy_save()`.
- **`run_autotune()` for `MuData` & ambient profiles:** Forwards `protein_noise_model`, `ambient_profile`, `isotype_names`, and `measured_proteins_by_sample` to Ray workers.

### Fixed

- Compute MDS axis shares from `variance_share` over all positive eigenvalues rather than only kept axes.
- Subsample large samples (`max_components_per_sample=2000`) in `differential_abundance()` to prevent quadratic kernel memory blowups.
- Anchor per-sample ambient burden to empirical empty-droplet total counts so high-ambient lanes do not leak soup into native protein DE or pseudobulk estimates.

### Known limits

- Donor-bootstrapped `differential_expression()` controls pseudoreplication on synthetic multi-donor null permutations, while real-cohort shuffled-donor calibration remains ongoing; pair it with `export_pseudobulk()` + PyDESeq2/edgeR/dreamlet for formal hypothesis testing.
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
