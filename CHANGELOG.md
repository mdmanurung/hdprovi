# Changelog

Changes that affect how you use the package.

## Unreleased

### Breaking

- `protein_noise_model` defaults to `"ambient_isotype"`, and `"auto"` is removed. The model needs `ambient_profile` and `isotype_names` and raises `ValueError` without them. Pass `protein_noise_model="totalvi"` if you have neither. Saved models load as they were saved.

### Added

- `get_sample_divergence` takes `min_cells`, which leaves out small samples, and `max_cells_per_sample`, which caps large ones.
- `get_sample_embedding` reports the share of variance on each axis in `.attrs["variance_share"]`. It now drops samples with a NaN divergence, with a warning, where it used to raise.

### Fixed

- Compute axis shares from `variance_share`. Dividing the kept eigenvalues by their own sum overstates them (23% and 16% became 60% and 40% on one data set).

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

Several fixes change results compared with pre-release versions:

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

## 0.1.0.dev0 (2026-11-17)

The model became a standalone package built on scvi-tools 1.5.2.

The [full development log](https://github.com/mdmanurung/hdprovi/blob/v1.0.0/CHANGELOG.md) up to 1.0.0 is on GitHub.
