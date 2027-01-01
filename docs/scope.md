# Scope and limits

Use this page to check what HDProVI estimates, its assumptions, its validated operating range, and when another tool is a better fit.

## What HDProVI estimates

1. **Cell-state latent space (`u`):** Representation with reduced donor variation for UMAP, clustering, and reference mapping.
2. **Donor-aware latent space (`z = z_base(u) + eps(u, sample)`):** Adds sample-specific residuals for donor comparisons and counterfactual decoding.
3. **Protein noise decomposition & RNA utilities:** Separates protein counts into `native` / `native_posterior`, `ambient`, and `nonspecific` components; optionally adds whole-transcriptome ambient RNA removal, sparse post-fit non-HVG decoding, and sparsity-preserving batch correction.

## Modeling assumptions

- **Matched raw counts:** RNA and protein inputs are raw, non-negative, integer-like counts from the same called cells.
- **Experimental controls:** Default `"ambient_isotype"` requires both an empty-droplet `ambient_profile` and panel `isotype_names`; otherwise use `"ambient"` or `"totalvi"` (see [Quickstart](quickstart.md)).
- **Shared per-lane ambient composition:** Empty droplets and cell droplets within a lane share the same relative ambient antibody composition.
- **Low-rank nonspecific binding:** One per-cell nuisance factor (`n_nuisance=1`) captures nonspecific binding; strong lineage-specific Fc-receptor binding (for example, on monocytes) can violate this.
- **Pre-filtered QC artifacts:** Doublets, dead cells, and hashtag oligos (HTOs) are removed before fitting.

## Validated operating range

HDProVI has been tested primarily on PBMC and dissociated-tumor CITE-seq cohorts spanning ~5,000 to >120,000 cells, 1–51 donors, 17–277 proteins, and 1–13 capture lanes under default settings (4,000 HVGs, 150 epochs, 100-epoch KL warm-up). Larger cohorts are supported, but on solid tissues with heavy debris or small datasets (`< 5,000` cells), audit every fit with {meth}`~hdprovi.HDProVI.run_diagnostics`.

## When to choose another tool

- **Formal frequentist donor DE (`edgeR` QL, `PyDESeq2`, `dreamlet`):** Export raw integer RNA counts (`.X` / `layers["counts"]`) and raw protein counts (`obsm["protein_raw"]`, `batch`, `obs["mean_log_ambient_burden"]`) via {meth}`~hdprovi.HDProVI.export_pseudobulk`. Never run count-based NB DE on denoised or batch-corrected outputs.
- **RNA-only droplet cleanup or cell calling (`CellBender`, `SoupX`, `decontX`):** Prefer these when you have no ADT modality, no donor hierarchy, or need cell calling.
- **Quick single-lane exploration or neighborhood DA (`Seurat WNN`, `scanpy`, `Milo`, `crumblr`):** Lighter alternatives when generative protein decontamination, donor counterfactuals, or partial-panel integration are not needed.
- **Datasets without empty droplets or isotypes (`totalVI`, `dsb`):** Without controls, HDProVI falls back to `protein_noise_model="totalvi"` without empty-droplet or isotype noise decomposition.
- **Prior-guided or spatially/temporally smooth linear factors (`MOFA-FLEX` {cite:p}`Qoku_2025`):** Prefer `MOFA-FLEX` for curated pathway priors or spatiotemporal smoothers; use HDProVI (`decoder_mode="drvi"`, {func}`~hdprovi.consensus_drvi_programs`) for de novo nonlinear multimodal programs paired with protein denoising.

## Where not to rely on HDProVI

- **Single fits on small datasets (`< 5,000` cells):** Fit multiple seeds and compare against the longer schedule printed in the small-dataset warning.
- **Single-seed DRVI programs:** Aggregate 3–5 seeds with {func}`~hdprovi.consensus_drvi_programs` and inspect `max_sample_share` and `batch_eta2` before interpreting any program as cohort-wide biology (see [Interpretable gene programs (DRVI)](guides/drvi_programs.md)).
- **Counterfactual DE as formal hypothesis testing:** {meth}`~hdprovi.HDProVI.differential_expression` (`is_de_eb` and legacy `is_de_fdr`) is an **exploratory** screening tool; decoding donor shifts through a shared latent space can spill onto correlated null genes, especially with `< 6` donors per group. Confirm formal hits on raw pseudobulk counts from {meth}`~hdprovi.HDProVI.export_pseudobulk`, and never pass denoised or batch-corrected counts into NB GLMs.
- **Unseen cell populations & ubiquitous markers:** Background removal and global interval calibration are weaker on cell types absent from training (especially ubiquitous markers such as CD18, HLA-ABC, CD5). Register unstained controls (`unstained_key`) or hold them out and pass `per_protein=True` with `observed_counts` to {func}`~hdprovi.calibrate_protein_intervals`.
- **Ambient-confounded groups:** Ambient shifts between groups can leak into native counts; inspect raw empty-droplet profiles across groups first.
- **Uncalibrated sample distances or raw posterior widths:** Pair {meth}`~hdprovi.HDProVI.get_sample_divergence` with {meth}`~hdprovi.HDProVI.audit_sample_effects` (donors can separate in `z` under a null), do not compare divergence magnitudes across cell types, and do not treat raw `u` posterior widths as count sampling uncertainty (`z` is deterministic given `(u, sample)` by default).

```{note}
**Sample-confounded designs (such as FACS-sorted populations):** Because the `u` encoder receives the sample label, `u` reduces donor differences rather than guaranteeing donor invariance (check donor predictability in {meth}`~hdprovi.HDProVI.run_diagnostics`). When each `sample_key` level is a distinct sorted lineage rather than a biological replicate, `u` removes lineage variance—use `z` (`get_latent_representation(give_z=True)`) for clustering, or reserve `sample_key` for biological donors.
```

## Study design requirements

- **Equalize cells per sample for distance tests:** Imbalanced cell counts inflate false positives in {meth}`~hdprovi.HDProVI.sample_group_test` (warns above 1.5-fold imbalance); pass `max_cells_per_sample` to {meth}`~hdprovi.HDProVI.get_sample_divergence`.
- **Differential abundance:** Default {meth}`~hdprovi.HDProVI.differential_abundance_test` (`method="qlf_nb"`, `normalization="tmm"`) handles uneven cell counts, compositional shifts, `covariates=`, and continuous `group_key`. Legacy `method="knn_permutation"` can inflate false positives under uneven cell counts (warns above 1.5-fold imbalance).
- **Multi-capture donors (`donor_key`):** When one biological donor spans multiple captures or lanes, register per-capture IDs (`donor + "__" + batch`) as `sample_key` and pass `donor_key` so cohort tests collapse captures to biological donors.
- **Tiny spillover captures (`< 20` cells):** Zero counts for rare antibodies in spillover captures trigger a warning and `NaN` masking unless you filter them beforehand or pass `override_missing_proteins=True`.

## Next steps

- [Quickstart](quickstart.md) — fit a single-sample CITE-seq dataset.
- [PBMC cohort walkthrough](guides/pbmc_showcase.md) — multi-donor denoising and diagnostics.
- [How the ambient-isotype model works](ambient_isotype.md) — model overview, outputs, and interval calibration.
