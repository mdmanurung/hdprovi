# Scope and limits

Read this page before you fit your own data. It says what the package answers, what it was tested on, and when to use something else.

## The question it answers

Given CITE-seq cells from several donors, HDProVI estimates three things:

1. a cell state `u` for maps and clustering;
2. a donor-aware state `z` for comparing donors within a cell state;
3. how much of each protein count is native signal, ambient antibody or nonspecific binding.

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
| Genes | 4,000 on real data, 200 in simulations | whole transcriptome |
| Donors per group in tests | 4 to 20 | very unequal groups |
| Tissue | blood, and one dissociated tumour | other tissues |
| Training | 150 epochs, 100-epoch KL warm-up (now the default) | other schedules |

## Do not rely on it for

- **One fit of a data set below about 5,000 cells.** In simulations of 480 to 4,000 cells with 16 donors, default training missed the real donor effects in 3 of 24 fits, all at 2,000 cells or fewer. With 400 epochs and a shorter warm-up it missed them in none of 24, but left more background in the native counts (0.99 against 0.71 counts on absent proteins). Fit several seeds, and compare with the schedule that the warning prints.
- **Differential expression calls.** {meth}`~hdprovi.HDProVI.differential_expression` ranks features and does not control errors. In one simulation with 4 donors per group, 44-52% of its calls were false, against 0% for edgeR and PyDESeq2. For formal claims, export via {meth}`~hdprovi.HDProVI.export_pseudobulk`: test RNA on raw counts (`.X`), and test proteins on `obsm["protein_raw"]` with `batch` and `obs["mean_log_ambient_burden"]` covariates (using `obsm["protein_native"]` / `obsm["protein_background"]` for ambient-clean effect sizes, since treating denoised sums as raw NB counts inflated real Mulè CD4 T-cell null edgeR QL hits from 4% to 28%).
- **Native counts of abundant, widely expressed proteins.** In unstained cells kept out of training, the model still gave confident native counts to 6 of 84 proteins, led by CD18, HLA-ABC and CD5 (5 seeds, `experiments/2026-12-22-release-checks/fig_heldout.png`). If you have unstained cells, keep them out of training and check these proteins with {func}`~hdprovi.calibrate_protein_intervals`.
- **Removing background from a kind of cell the model never saw.** The model removed 75.6% of the counts of unstained cells it had trained on, but 5.6% when they were kept out of training (5 seeds each, `experiments/2026-12-22-release-checks/fig_heldout.png`). Include every kind of cell you want denoised in the training data.
- **Protein differences where ambient also differs between groups.** Ambient signal can leak into native counts. Check the raw empty droplets of both groups first.
- **Distances between samples as proof of a donor effect.** `z` separates donors even when there is no donor effect: in simulations without one, the donor could be predicted from `z` in 73-99% of cells, against 6% by chance (3 seeds, `experiments/2026-12-22-release-checks/fig_latent.png`). Compare with {meth}`~hdprovi.HDProVI.audit_sample_effects`.
- **Comparing sample distances between cell types.** They are not on a common scale.
- **Posterior widths of `u` and `z`.** `z` has no width of its own by default. The width of `u` is much larger than the count noise: two sets of counts from the same simulated cells differed by 0.10-0.15 of it, where 1 would match (3 seeds, `experiments/2026-12-22-release-checks/fig_latent.png`).

## What `u` means

By default the encoder of `u` also sees which sample a cell comes from. So `u` is a cell state with donor differences reduced, and it can still carry donor information. {meth}`~hdprovi.HDProVI.run_diagnostics` reports how well the donor can be predicted from `u`. `HDProVI(..., u_encoder_mode="sample_blind")` hides the sample from the encoder; in 5-seed benchmarks on Mulè PBMCs and `pdc101`, both modes matched closely (`u` cell-type purity within `0.2 pp`, batch entropy within `0.6 pp`).

In simulations with 16 donors and no donor effect, the donor was predicted from `u` in 6.1-8.6% of cells by default and in 5.5-5.7% with `"sample_blind"`. Chance is 6.25% (3 seeds each, `experiments/2026-12-22-release-checks/fig_latent.png`).

## Group tests need comparable samples

- Sample distances change with the number of cells. With 8 samples per group and no real difference, {meth}`~hdprovi.HDProVI.sample_group_test` rejected 4 of 100 nulls at 300 against 450 cells per sample, but 55-58% at 100 against 1,000. It warns above a 1.5-fold difference. Set `max_cells_per_sample` in {meth}`~hdprovi.HDProVI.get_sample_divergence` to even them out.
- {meth}`~hdprovi.HDProVI.differential_abundance_test` did not have this problem in a simulation of the same design. It rejected 3-7% of nulls per cell type at 100 against 1,000 cells (200 simulations).
- If a donor has several samples, pass `donor_key`. Otherwise each sample counts as an independent donor.
