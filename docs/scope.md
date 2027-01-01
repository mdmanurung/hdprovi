# Scope and limits

Before fitting HDProVI to a new study, use this page to check what questions the model answers, what assumptions it makes, which data regimes have been empirically tested, and when another method is a better fit.

## What HDProVI estimates

Given CITE-seq cells profiled across one or more donors, HDProVI jointly estimates three quantities:

1. **Cell-state latent space (`u`):** A representation with reduced donor variation for UMAP visualization, clustering, and reference-to-query mapping.
2. **Donor-aware latent space (`z = z_base(u) + eps(u, sample)`):** Captures sample-specific variation within each cell state for donor-level comparisons and counterfactual decoding.
3. **Physical protein noise decomposition:** Separates each measured protein count into `native` / `native_posterior`, `ambient` (empty-droplet ambient background), and `nonspecific` (isotype-anchored binding) components. On the RNA side, HDProVI also supports optional ambient RNA removal anchored to the whole transcriptome, post-fit sparse whole-transcriptome decoding, and sparsity-preserving batch correction.

## Modeling assumptions

HDProVI relies on five practical assumptions:

- **Matched raw counts:** RNA and protein inputs are raw, non-negative, integer-like counts from the same called cells.
- **Control availability:** The default `"ambient_isotype"` model requires both an empty-droplet `ambient_profile` and panel `isotype_names`. Without them, fall back to `"ambient"` or `"totalvi"` (see [Quickstart](quickstart.md)).
- **Shared ambient composition within each lane:** Ambient antibodies have the same relative composition in empty droplets and in cell-containing droplets from the same capture lane or batch.
- **Low-rank nonspecific binding:** A single per-cell nuisance factor (`n_nuisance=1`) captures nonspecific binding; strongly cell-type-specific Fc-receptor binding (for example, on monocytes) can violate this assumption.
- **Pre-filtered QC artifacts:** Doublets, dead cells, and hashtag oligos (HTOs) are removed before model fitting; HDProVI does not explicitly model them.

## Validated operating range

HDProVI has been tested primarily on PBMC and dissociated-tumor CITE-seq cohorts spanning ~5,000 to >120,000 cells, 1–51 donors, 17–277 surface proteins, and 1–13 capture lanes under default training settings (4,000 highly variable genes, 150 epochs, and 100-epoch KL warm-up). Larger cohorts and panels are supported, but on solid tissues with heavy ambient debris or small datasets (`< 5,000` cells), always audit each fit with {meth}`~hdprovi.HDProVI.run_diagnostics`.

## When to choose another tool

- **Formal donor-level frequentist DE (`edgeR` QL, `PyDESeq2`, `dreamlet`):** Use {meth}`~hdprovi.HDProVI.export_pseudobulk` to export raw integer RNA pseudobulk counts (`.X` / `layers["counts"]`) alongside `batch`, and raw protein counts (`obsm["protein_raw"]`) alongside `batch` and `obs["mean_log_ambient_burden"]`. Do not run count-based DE tests on neural-decoder, floating-point ambient-cleaned, or batch-corrected outputs.
- **Standalone RNA-only droplet cleanup or cell calling (`CellBender`, `SoupX`, `decontX`):** Prefer these tools when you have no ADT modality, no donor hierarchy, or need empty-droplet cell calling, as HDProVI expects called cell barcodes as input.
- **Quick single-lane exploration or neighborhood differential abundance (`Seurat WNN`, `scanpy`, `Milo`, `crumblr`):** These tools are lighter alternatives when you do not need generative protein decontamination, donor counterfactuals, or partial-panel integration.
- **Datasets without empty droplets or isotype controls (`totalVI`, `dsb` without controls):** Without these controls, HDProVI falls back to `protein_noise_model="totalvi"` and loses its empty-droplet and isotype noise decomposition.
- **Prior-guided or spatially and temporally smooth linear factor analysis (`MOFA-FLEX` {cite:p}`Qoku_2025`):** Prefer `MOFA-FLEX` when you want to anchor linear factors to curated pathway gene sets or fit Gaussian-process smoothers across spatial or temporal coordinates. Prefer HDProVI (`decoder_mode="drvi"` with {func}`~hdprovi.consensus_drvi_programs`) for de novo, nonlinear discovery of multimodal gene programs in count space, paired with physical `ambient_isotype` protein denoising.

## Where not to rely on HDProVI

```{warning}
Read these empirical failure modes before interpreting donor-level tests, counterfactual DE calls, or denoised counts on unseen cell types.
```

- **Single fits on small datasets (`< 5,000` cells):** Below ~5,000 cells, default 150-epoch training can occasionally miss subtle donor effects. Fit multiple seeds and compare them against the longer schedule printed in the small-dataset warning, while checking for residual ambient absorption in longer runs.
- **Single-seed DRVI splits without consensus:** Under HDProVI's hierarchical mixture-of-Gaussians (`MoG`) prior, individual `decoder_mode="drvi"` seeds can vary in split recall, produce redundant splits, or sit at non-zero inactive offsets in raw `z` coordinates. Aggregate 3–5 seeds with {func}`~hdprovi.consensus_drvi_programs` and inspect `max_sample_share` and `batch_eta2` before interpreting any program as cohort-wide biology (see [Interpretable gene programs (DRVI)](guides/drvi_programs.md)).
- **Counterfactual DE as formal hypothesis testing:** Outputs of {meth}`~hdprovi.HDProVI.differential_expression` (both the composite-null Empirical-Bayes moderated *t*-test, `is_de_eb`, and the legacy donor bootstrap, `is_de_fdr`) are **exploratory counterfactual screening tools**. Although `is_de_eb` supports donor covariates (`covariates=`), continuous predictors (`covariate_key=`), DESeq2 counterfactual RNA size-factor normalization, group-blind protein prior filtering, and opt-in `protein_mode="native_posterior"` or `pseudocount="auto"`, decoding true donor shifts through a shared latent space can still spill onto correlated null genes, especially in small groups (`< 6` donors per group). Confirm formal DE hits on raw pseudobulk counts exported via {meth}`~hdprovi.HDProVI.export_pseudobulk`: use raw integer `.X` / `layers["counts"]` for RNA, and `obsm["protein_raw"]` with `batch` and `obs["mean_log_ambient_burden"]` for proteins. Never pass rounded denoised protein sums into negative binomial count GLMs.
- **Abundant, ubiquitous proteins on unseen cell types:** On unstained cells held out from training, a single global calibration offset can under-cover ubiquitous markers such as CD18, HLA-ABC, and CD5. Hold unstained controls out of training and pass `per_protein=True` together with `observed_counts` to {func}`~hdprovi.calibrate_protein_intervals`.
- **Denoising cell populations absent from training:** Background removal is stronger on cell populations represented during training than on completely unseen populations. Include representative cell types in training or register known unstained controls via `unstained_key`.
- **Group protein differences confounded by ambient shifts:** Ambient differences between groups can leak into native counts; inspect raw empty-droplet profiles for both groups first.
- **Sample distances in `z` without a null-floor audit:** `z` can separate donors even under a complete null; always pair {meth}`~hdprovi.HDProVI.get_sample_divergence` with {meth}`~hdprovi.HDProVI.audit_sample_effects`.
- **Comparing sample distances across cell types:** Sample divergence magnitudes are not on a shared scale across cell types.
- **Raw posterior widths of `u` and `z`:** By default, `z` is deterministic given `(u, sample)`, and the posterior width of `u` does not directly measure count sampling uncertainty.

## Interpreting `u` and sample-confounded designs

Because the encoder for `u` also receives the sample label, `u` reduces donor differences rather than guaranteeing complete donor invariance. {meth}`~hdprovi.HDProVI.run_diagnostics` reports how accurately donor identity can be predicted from `u`.

```{note}
**Sample-confounded designs (such as FACS-sorted populations):** If each `sample_key` level corresponds to a distinct sorted lineage rather than a biological replicate, `u` intentionally removes sample-aligned lineage variance. In such designs, use `z` (`get_latent_representation(give_z=True)`) for clustering and annotation, or reserve `sample_key` for biological donors.
```

## Study design requirements for group tests

- **Equalize cells per sample before distance tests:** Sample divergence varies strongly with cell count and can inflate false positives in {meth}`~hdprovi.HDProVI.sample_group_test` when groups have imbalanced cell numbers. HDProVI warns above a 1.5-fold imbalance; pass `max_cells_per_sample` to {meth}`~hdprovi.HDProVI.get_sample_divergence` to equalize cell counts per sample.
- **Differential abundance under uneven cell counts and compositional shifts:** By default (`method="qlf_nb"`, `normalization="tmm"`), {meth}`~hdprovi.HDProVI.differential_abundance_test` fits a donor-by-cell-type quasi-likelihood negative binomial GLM using Robinson–Oshlack pooled TMM effective library sizes and Kish effective degrees of freedom. This model remains calibrated under 10-fold group-correlated cell-count imbalance and major-lineage compositional expansion, and supports multi-covariate (`covariates=`) and continuous (`group_key="age"`) designs. By contrast, the legacy `method="knn_permutation"` option can inflate false positives under uneven group cell counts and emits a warning above a 1.5-fold imbalance.
- **Repeated captures per donor (`donor_key`):** Whenever one biological donor spans multiple captures or lanes, register per-capture IDs (`donor + "__" + batch`) as `sample_key` so each capture maps 1-to-1 to its batch-indexed `AmbientProfile`, and pass `donor_key` so cohort tests collapse captures to biological donors.
- **Tiny demultiplexing spillover captures:** On full-panel cohorts containing tiny spillover captures (`< 20` cells) with zero counts for rare antibodies, HDProVI emits a warning and masks those zero entries as `NaN` unless you filter out spillover captures beforehand or pass `override_missing_proteins=True`.

## Next steps

- **[Quickstart](quickstart.md):** Fit your first single-sample CITE-seq dataset.
- **[PBMC cohort showcase](guides/pbmc_showcase.md):** Walk through multi-donor denoising and diagnostics on 53,974 human PBMCs.
- **[How the ambient-isotype model works](ambient_isotype.md):** Read the equations, plate diagram, and interval calibration rules.
