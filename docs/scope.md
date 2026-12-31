# Scope and limits

Before fitting HDProVI to a new study, use this page to check what questions the model answers, what assumptions it makes, what regimes were empirically tested, and where another method is a better fit.

## What HDProVI estimates

Given CITE-seq cells profiled across one or more donors, HDProVI jointly estimates three quantities:

1. **Cell-state latent space (`u`):** A donor-reduced representation for UMAP visualization, clustering, and reference-to-query mapping.
2. **Donor-aware latent space (`z = z_base(u) + eps(u, sample)`):** Captures sample-specific variation within a cell state for donor-level comparisons and counterfactual decoding.
3. **Physical protein noise decomposition:** Splits every measured protein count into `native` / `native_posterior`, `ambient` (empty-droplet soup), and `nonspecific` (isotype-anchored binding) components—with optional whole-transcriptome-anchored ambient RNA removal, post-fit sparse whole-transcriptome decoding, and sparsity-preserving batch correction.

## Modeling assumptions

HDProVI relies on five practical assumptions:

- **Matched raw counts:** RNA and protein inputs are raw, non-negative, integer-like counts from the same called cells.
- **Control availability:** The default `"ambient_isotype"` model requires both an empty-droplet `ambient_profile` and panel `isotype_names`. Without them, fall back to `"ambient"` or `"totalvi"` (see [Quickstart](quickstart.md)).
- **Shared lane soup composition:** Ambient antibodies have the same relative composition in empty droplets and in cell-containing droplets from the same capture lane or batch.
- **Low-rank nonspecific binding:** A single per-cell nuisance factor (`n_nuisance=1`) captures nonspecific binding; strongly cell-type-specific Fc-receptor binding (for example on monocytes) can violate this assumption.
- **Pre-filtered QC artifacts:** Doublets, dead cells, and hashtag oligos (HTOs) were removed before model fitting; HDProVI does not explicitly model them.

## Tested data regimes

The ranges below summarize the ten benchmark datasets used to validate HDProVI. They indicate where empirical evidence exists rather than hard software limits.

| Quantity | Tested range | Notes & caveats |
| --- | --- | --- |
| Cells | 5,527 to 122,192 | Below ~5,000 cells, default 150-epoch training can miss donor effects; fit multiple seeds |
| Donors | 1 to 51 | Larger donor cohorts work natively; set `batch_size` and `max_cells_per_sample` thoughtfully |
| Proteins | 17 to 277 | Larger panels remain supported; check `run_diagnostics()` for low-count antibodies |
| Batches or captures | 1 to 13 | Use per-lane `estimate_adt_ambient_per_sample()` when soup varies across captures |
| Genes | 2,000–22,000 on real data (200 in simulations) | Train HDProVI on 4,000 HVGs + post-fit `WholeTranscriptomeDecoder` for non-HVG genes |
| Donors per group in tests | 4 to 20 | Balanced designs (`N >= 6` / group) recommended; `Wd_star` protects unbalanced PERMANOVA |
| Tissue | Peripheral blood (PBMC) and one dissociated tumour (`MALT`) | Solid tissues with high ambient debris should always be checked with `run_diagnostics()` |
| Training schedule | 150 epochs, 100-epoch KL warm-up (default) | Long fits without monitoring can let native counts absorb residual ambient signal |

## Comparison with existing packages

| Capability | **HDProVI** | **totalVI** | **MrVI** | **dsb** (R) | **scAR** | **CellBender / SoupX / decontX** | **Seurat WNN / Harmony** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Modalities** | RNA + ADT (`AnnData` / `MuData`) | RNA + ADT | RNA only | ADT only | RNA or ADT | RNA (CellBender: +ADT) | RNA + ADT |
| **Hierarchical donor space (`u → z`)** | Yes + counterfactuals | Flat `z` | Yes (RNA only) | No | No | No | No |
| **ADT ambient + isotype model** | Empty + isotypes + unstained | 2-comp NB (unanchored) | No | Empty + isotypes (z-score) | Ambient only | Ambient only | No |
| **Ambient RNA denoising** | Opt-in RT-coupled (`p >= 0.5`) | No | No | No | Yes | Yes (+ cell calling) | No |
| **Non-HVG RNA denoising** | Post-fit sparse CSR (`O(nnz)`) | Retrain all genes | No | N/A | All genes | All genes | No |
| **Batch-corrected counts** | Sparse `"ratio"` + `"decoder"` | Dense decoder | Dense decoder | Per-batch only | No | No | Dense / PCs |
| **Partial-panel & RNA-only queries** | Modality dropout + OOD tiers | Partial (no OOD) | RNA only | No | No | No | TransferAnchors |
| **Cohort tests (`Wd*`, shift decomp.)** | Built-in | No | Distances / DA | No | No | No | External (`Milo`) |
| **Diagnostics & interval calibration** | Two-tier `WARN`/`FAIL`, PPC | No | No | No | No | Basic QC | No |

### When to choose another tool

- **Formal donor-level frequentist DE (`edgeR` QL, `PyDESeq2`, `dreamlet`):** Export raw integer RNA pseudobulk counts (`.X` / `layers["counts"]`) with `batch` and raw protein counts (`obsm["protein_raw"]`) with `batch` and `obs["mean_log_ambient_burden"]` via {meth}`~hdprovi.HDProVI.export_pseudobulk` rather than testing neural decoder, float ambient-clean, or batch-corrected counts.
- **Standalone RNA-only raw droplet cleanup or cell calling (`CellBender`, `SoupX`, `decontX`):** Prefer these when you have no ADT modality, no donor hierarchy, or need empty-droplet cell calling (HDProVI expects called cell barcodes as input).
- **Quick single-lane exploration or neighborhood DA (`Seurat WNN`, `scanpy`, `Milo`, `crumblr`):** Lighter when you do not need generative protein decontamination, donor counterfactuals, or partial-panel integration.
- **Datasets without empty droplets or isotype controls (`totalVI`, `dsb` without controls):** HDProVI falls back to `protein_noise_model="totalvi"`, losing its empty-droplet and isotype noise decomposition.

## Where not to rely on HDProVI

```{warning}
Read these empirical failure modes before interpreting donor-level tests, counterfactual DE calls, or denoised counts on unseen cell types.
```

- **Single fits on small datasets (`< 5,000` cells):** In simulations of 480 to 4,000 cells across 16 donors, default training missed true donor effects in 3 of 24 fits (all at 2,000 cells or fewer). Training for 400 epochs with a shorter warm-up recovered 24 of 24, at the cost of higher residual background on absent proteins (`0.99` vs. `0.71` counts). On small datasets, fit several seeds and compare with the alternative schedule printed in the warning.
- **Counterfactual DE as formal hypothesis testing:** Both the composite-null Empirical-Bayes moderated t-test (`is_de_eb`) and legacy donor-bootstrap (`is_de_fdr`) outputs of {meth}`~hdprovi.HDProVI.differential_expression` are **exploratory counterfactual screening tools**:
  - *Global null:* `is_de_eb` controls FWER tightly (`0%` RNA and `0–1%` protein across 100 Mulè 10-vs-10 null splits; `experiments/figures/output/tables/fig4_de_null_100.tsv`).
  - *Partial-null pleiotropy:* Decoding true donor shifts through a shared latent space can spill onto correlated null genes (`0.50` FDP for EB-t and `0.44` for donor bootstrap at `N=4` donors/group in `experiments/figures/output/tables/ed5_de_power_fdr.tsv`, dropping to `0.00` for EB-t at `N >= 6`).
  - *Formal confirmation:* Export via {meth}`~hdprovi.HDProVI.export_pseudobulk` and test RNA on raw integer `.X` / `layers["counts"]` and proteins on `obsm["protein_raw"]` with `batch` + `obs["mean_log_ambient_burden"]` covariates (treating denoised sums as raw NB counts inflated Mulè CD4 T-cell null `edgeR` QL hits from `4%` to `28%`).
- **Abundant, ubiquitous proteins on unseen cell types:** On Mulè unstained cells kept out of training (84 proteins: 83 biological antibodies plus 1 held-out undeclared isotype), a single global calibration offset left `6/84` proteins uncalibrated, led by CD18, HLA-ABC, and CD5 (5 seeds). Keep unstained control cells out of training and pass `per_protein=True` with `observed_counts` to {func}`~hdprovi.calibrate_protein_intervals` (`0/84` uncalibrated).
- **Denoising cell populations absent from training:** Under v4.1 count-conditioned `gamma_poisson` `native_posterior` and hierarchical efficiency priors, background removal on Mulè unstained cells kept out of training reaches `74.0%` across 5 seeds (`experiments/figures/output/tables/fig2_summary.tsv`; `72.6%` in the 3-seed sweep in [Why each default](defaults.md)), versus `81.7%` when unstained cells are included in training (`experiments/figures/output/tables/ed_fig8_metrics.tsv`). Include representative populations during training or register known unstained controls via `unstained_key`.
- **Group protein differences confounded by ambient shifts:** Ambient differences between groups can leak into native counts; inspect raw empty-droplet profiles for both groups first.
- **Sample distances in `z` without a null-floor audit:** `z` separates donors even under a complete null—in null simulations, donor identity was predictable from `z` in 73–99% of cells (vs. 6% chance; 3 seeds). Always pair {meth}`~hdprovi.HDProVI.get_sample_divergence` with {meth}`~hdprovi.HDProVI.audit_sample_effects`.
- **Cross-cell-type sample distance comparisons:** Divergence magnitudes are not on a shared scale across different cell types.
- **Raw posterior widths of `u` and `z`:** By default `z` is deterministic given `(u, sample)`, and the posterior width of `u` is much wider than sampling noise (two count draws from identical simulated cells differed by 0.10–0.15 of the `u` width, where 1.0 would match; 3 seeds).

## Interpreting `u` and sample-confounded designs

Because the encoder for `u` also receives the sample label, `u` reduces donor differences rather than guaranteeing complete donor invariance. {meth}`~hdprovi.HDProVI.run_diagnostics` explicitly reports how accurately donor identity can be predicted from `u`. In 16-donor null simulations, donor prediction accuracy from `u` was 6.1–8.6% (chance 6.25%; 3 seeds).

```{note}
**Sample-confounded designs (such as FACS-sorted populations):** If each `sample_key` level corresponds to a distinct sorted lineage rather than a biological replicate (as in the 8-sample `PDC101` 277-plex FACS benchmark), `u` intentionally removes sample-aligned lineage variance (`u` lineage purity `0.714` vs. `z` `0.989`). In such designs, use `z` (`get_latent_representation(give_z=True)`) for clustering and annotation, or reserve `sample_key` for biological donors.
```

## Study design requirements for group tests

- **Equalize cells per sample before distance tests:** Sample divergence varies with cell count. With 8 samples per group under a null, {meth}`~hdprovi.HDProVI.sample_group_test` rejected 4 of 100 nulls at 300 vs. 450 cells/sample, but 55–58% at 100 vs. 1,000 cells/sample. It warns above a 1.5-fold imbalance; pass `max_cells_per_sample` to {meth}`~hdprovi.HDProVI.get_sample_divergence` to equalize sizes.
- **Differential abundance is cell-count balanced:** Under the same 100 vs. 1,000 cells/sample null simulation, {meth}`~hdprovi.HDProVI.differential_abundance_test` stayed calibrated (3–7% rejections per cell type across 200 simulations).
- **Repeated captures per donor (`donor_key`):** Whenever one biological donor spans multiple captures or lanes (for example, 20 of 51 donors in `GSE194315`), register per-capture IDs (`donor + "__" + batch`) as `sample_key` so batch-indexed `AmbientProfile` maps 1-to-1, and pass `donor_key` so cohort tests collapse captures to biological donors.
- **Tiny demultiplexing spillover captures:** On known full-panel cohorts containing tiny (`< 20`-cell) spillover captures with zero counts on rare antibodies, HDProVI warns and masks those zero entries as `NaN` unless you filter spillover captures beforehand or pass `override_missing_proteins=True`.

## Next steps

- **[Quickstart](quickstart.md):** Fit your first single-sample CITE-seq dataset.
- **[PBMC cohort showcase](guides/pbmc_showcase.md):** Walk through multi-donor denoising and diagnostics on 53,974 human PBMCs.
- **[Why each default](defaults.md):** Review the empirical evidence behind each default hyperparameter.
