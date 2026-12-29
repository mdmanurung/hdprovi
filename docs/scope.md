# Scope and limits

Read this page before you fit your own data. It says what the package answers, what it was tested on, and when to use something else.

## The question it answers

Given CITE-seq cells from several donors, HDProVI estimates:

1. a cell state `u` for maps, clustering, and reference mapping;
2. a donor-aware state `z = z_base(u) + eps(u, sample)` for comparing donors within a cell state and counterfactual decoding;
3. how much of each protein count is native signal, ambient antibody, or nonspecific binding (plus optional whole-transcriptome-anchored ambient RNA denoising, post-fit sparse whole-transcriptome decoding, and sparsity-preserving batch-corrected counts).

## What it assumes

- RNA and protein inputs are raw counts from the same cells.
- The default model has an ambient profile from empty droplets, and isotype controls in the panel. Without them, use `"ambient"` or `"totalvi"` ([quickstart](quickstart.md)).
- Ambient antibody has the same composition in the empty droplets and in the cells of one lane or batch.
- One nonspecific factor per cell is enough. Binding that differs by cell type, such as Fc-receptor binding on monocytes, does not fit this assumption well.
- Doublets, dead cells and hashtag antibodies were removed first. The model has no term for them.

## What it was tested on

These are the ranges of the ten benchmark data sets. They show where evidence exists, and are not hard limits.

| Quantity | Tested | Not tested |
| --- | --- | --- |
| Cells | 5,527 to 122,192 | fewer or more cells |
| Donors | 1 to 51 | more donors |
| Proteins | 17 to 277 | larger panels |
| Batches or captures | 1 to 13 | more batches |
| Genes | 2,000–22,000 on real data (4,000 HVG training + post-fit `WholeTranscriptomeDecoder` recommended), 200 in simulations | unexpressed genes filtered by `min_cells` |
| Donors per group in tests | 4 to 20 | very unequal groups |
| Tissue | blood, and one dissociated tumour | other tissues |
| Training | 150 epochs, 100-epoch KL warm-up (now the default) | other schedules |

## Comparison with existing packages

| Capability | **HDProVI** | **totalVI** (`scvi-tools`) | **MrVI** (`scvi-tools`) | **dsb** (R) | **scAR** | **CellBender / SoupX / decontX** | **Seurat WNN / Harmony** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Modalities** | RNA + ADT (`AnnData` / `MuData`) | RNA + ADT | RNA only | ADT only | RNA or ADT | RNA (CellBender also ADT) | RNA + ADT (graph / PCs) |
| **Hierarchical donor space (`u -> z`) & counterfactuals** | Yes | No (flat `z`) | Yes (RNA only) | No | No | No | No |
| **ADT ambient + isotype nonspecific decomposition** | Yes (empty droplets + isotypes + unstained anchor + aggregate-robust Bayes posterior) | No (2-comp NB mixture, no empty/isotype anchor) | No | Yes (empty droplets + isotypes, per-cell z-score) | Ambient only (no isotype Fc factor) | Ambient only (no isotype Fc factor) | No |
| **Whole-transcriptome ambient RNA denoising** | Yes (opt-in RT-coupled + `p >= 0.5`) | No | No | No | Yes | Yes (CellBender also calls cells) | No |
| **Whole-transcriptome non-HVG denoising (sparse CSR)** | Yes (post-fit frozen-`z` `WholeTranscriptomeDecoder`, `O(nnz)` CSR) | No (retrain all genes) | No | N/A | Yes (all genes) | Yes (all genes) | No |
| **Sparsity-preserving batch-corrected counts (RNA + ADT)** | Yes (`mode="ratio"` CSR RNA + ADT; `mode="decoder"` dense) | Dense decoder only | Dense decoder only | No (per-batch only) | No | No | No (dense / PCs) |
| **Partial-panel & RNA-only query mapping + OOD tiers** | Yes (15% modality dropout, `sample_protein_mask`, OOD tiers) | Partial (no RNA-only dropout/OOD) | RNA only | No | No | No | TransferAnchors (no generative protein noise model) |
| **Sample-level cohort tests (`Wd_star` PERMANOVA, composition vs state)** | Yes | No | Partial (distances/DA, no `Wd_star`/multimodal) | No | No | No | External (`Milo` / `crumblr`) |
| **Built-in failure diagnostics & seed-interval calibration** | Yes (two-tier `WARN`/`FAIL`, PPC, clonal `prior_conflict`) | No | No | No | No | Basic QC only | No |

### When to choose another tool

- **Formal donor-level frequentist DE (`edgeR` QL, `PyDESeq2`, `dreamlet`):** Run count-GLM DE on raw integer RNA pseudobulk counts (`.X` / `layers["counts"]`) + `batch`, and raw protein counts (`obsm["protein_raw"]`) + `batch` and `obs["mean_log_ambient_burden"]` via {meth}`~hdprovi.HDProVI.export_pseudobulk` rather than neural decoder, float ambient-clean, or batch-corrected counts.
- **Standalone RNA-only raw droplet cleanup or cell calling (`CellBender`, `SoupX`, `decontX`):** Better fit when you have no ADT modality, no donor hierarchy, or need empty-droplet cell calling (HDProVI takes called cell barcodes as input).
- **Quick single-lane exploration or neighborhood DA (`Seurat WNN`, `scanpy`, `Milo`, `crumblr`):** Lighter when you do not need generative protein decontamination, donor counterfactuals, or partial-panel integration.
- **No empty droplets and no isotype controls (`totalVI`, `dsb` without controls):** HDProVI falls back to `protein_noise_model="totalvi"`, losing its physical empty-droplet and isotype noise decomposition.

## Do not rely on it for

- **One fit of a data set below about 5,000 cells.** In simulations of 480 to 4,000 cells with 16 donors, default training missed the real donor effects in 3 of 24 fits, all at 2,000 cells or fewer. With 400 epochs and a shorter warm-up it missed them in none of 24, but left more background in the native counts (0.99 against 0.71 counts on absent proteins). Fit several seeds, and compare with the schedule that the warning prints.
- **Counterfactual differential expression as formal hypothesis testing.** Both the McCarthy & Smyth (2009) `limma::treat` composite-null Empirical-Bayes moderated t-test columns (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`) and the legacy donor-bootstrap columns (`is_de_fdr`) of {meth}`~hdprovi.HDProVI.differential_expression` are **exploratory counterfactual screening tools**, not replacements for count-GLM inference. While composite-null EB-t controls global-null splits well (`0%` RNA and `0–1%` protein FWER across 100 Mulè 10-vs-10 null splits; `experiments/figures/output/tables/fig4_de_null_100.tsv`), true donor shifts decoded through a shared VAE can spill onto correlated null genes (partial-null shared-decoder pleiotropy: `0.50` empirical FDP for EB-t and `0.44` for donor bootstrap at `N=4` donors/group in the planted-program simulation `experiments/figures/output/tables/ed5_de_power_fdr.tsv`, dropping to `0.00` for EB-t at `N >= 6`). For formal DE claims, export via {meth}`~hdprovi.HDProVI.export_pseudobulk`: test RNA on raw integer counts (`.X` / `layers["counts"]`), and test proteins on `obsm["protein_raw"]` with `batch` and `obs["mean_log_ambient_burden"]` covariates (using `obsm["protein_native"]` / `obsm["protein_background"]` and `layers["rna_ambient_clean"]` for ambient-clean effect sizes rather than count-GLM inputs, since treating denoised sums as raw NB counts inflated real Mulè CD4 T-cell null edgeR QL hits from 4% to 28%).
- **Native counts of abundant, widely expressed proteins.** In unstained cells kept out of training, the model still gave confident native counts to 6 of 84 proteins under a single global offset, led by CD18, HLA-ABC and CD5 (5 seeds). Keep unstained cells out of training and use {func}`~hdprovi.calibrate_protein_intervals` with `per_protein=True` and `observed_counts` to obtain calibrated per-protein intervals (`0/84` uncalibrated).
- **Removing background from a kind of cell the model never saw.** With v4.1 count-conditioned `gamma_poisson` `native_posterior` and hierarchical efficiency priors, background removal on Mulè unstained cells kept out of training reaches `74.0%` across 5 seeds (`experiments/figures/output/tables/fig2_summary.tsv`; `72.6%` in the 3-seed default-selection sweep in [Why each default](defaults.md)), compared with `81.7%` when unstained cells are included in training (`experiments/figures/output/tables/ed_fig8_metrics.tsv`). Unseen cell populations still retain more residual background on abundant ubiquitous markers (such as CD18 and HLA-ABC), so include every kind of cell you want denoised in the training data or register known unstained controls with `unstained_key`.
- **Protein differences where ambient also differs between groups.** Ambient signal can leak into native counts. Check the raw empty droplets of both groups first.
- **Distances between samples as proof of a donor effect.** `z` separates donors even when there is no donor effect: in simulations without one, the donor could be predicted from `z` in 73-99% of cells, against 6% by chance (3 seeds). Compare with {meth}`~hdprovi.HDProVI.audit_sample_effects`.
- **Comparing sample distances between cell types.** They are not on a common scale.
- **Posterior widths of `u` and `z`.** `z` has no width of its own by default. The width of `u` is much larger than the count noise: two sets of counts from the same simulated cells differed by 0.10-0.15 of it, where 1 would match (3 seeds).

## What `u` means

The encoder of `u` also sees which sample a cell comes from. So `u` is a cell state with donor differences reduced, and it can still carry donor information. {meth}`~hdprovi.HDProVI.run_diagnostics` reports how well the donor can be predicted from `u`.

In simulations with 16 donors and no donor effect, the donor was predicted from `u` in 6.1-8.6% of cells (chance is 6.25%; 3 seeds).

- **Sample-confounded designs (e.g. FACS-sorted populations):** If each `sample_key` level corresponds to a distinct sorted lineage rather than a biological replicate (as in the 8-sample `PDC101` 277-plex FACS benchmark), `u` intentionally removes sample-aligned lineage variance (`u` lineage purity `0.714` vs. `z` `0.989`). In sample-confounded designs, use `z` (`get_latent_representation(give_z=True)`) rather than `u` for clustering and annotation, or reserve `sample_key` for biological donors.

## Group tests need comparable samples

- Sample distances change with the number of cells. With 8 samples per group and no real difference, {meth}`~hdprovi.HDProVI.sample_group_test` rejected 4 of 100 nulls at 300 against 450 cells per sample, but 55-58% at 100 against 1,000. It warns above a 1.5-fold difference. Set `max_cells_per_sample` in {meth}`~hdprovi.HDProVI.get_sample_divergence` to even them out.
- {meth}`~hdprovi.HDProVI.differential_abundance_test` did not have this problem in a simulation of the same design. It rejected 3-7% of nulls per cell type at 100 against 1,000 cells (200 simulations).
- If a donor has several samples, pass `donor_key`. Otherwise each sample counts as an independent donor.
- **Multiplexed pools & tiny demultiplexing spillover captures:** When biological donors span multiple batches/lanes (for example, 20 of 51 donors in `GSE194315`), batch-indexed `AmbientProfile` requires each `sample_key` level to belong to one batch. Register per-capture IDs (`donor + "__" + batch`) as `sample_key` and pass `donor_key` to `sample_group_test()` / `differential_abundance_test()`. If demultiplexing leaves tiny spillover captures (`< 20` cells) with zero counts on rare antibodies, `HDProVI` warns and masks those zero entries as `NaN` unless `override_missing_proteins=True` is passed (for known full-panel assays) or spillover captures are filtered beforehand.
