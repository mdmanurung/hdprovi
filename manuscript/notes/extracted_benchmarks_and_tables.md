# Manuscript Material — Extracted Benchmark Tables, Numbers & Critiques

> **Provenance:** Extracted from user-facing Sphinx documentation (`docs/installation.md`, `docs/scope.md`, `docs/ambient_isotype.md`, `docs/quickstart.md`, `docs/guides/pbmc_showcase.md`, `docs/guides/cohort_and_de.md`, `docs/guides/rna_and_batch_correction.md`, `docs/guides/mudata_and_query.md`) so the ReadTheDocs site stays concise and task-focused while preserving every verified benchmark table, citation, and methodological argument for the HDProVI manuscript.

---

## Table 1 — Capability comparison with existing packages

*(Extracted from `docs/scope.md`)*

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

---

## Supplementary Table S1 — Validated benchmark dataset regimes

*(Extracted from `docs/scope.md`; spans ten benchmark datasets)*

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

---

## Figure 2 & Extended Data Figs. 7–8 — Protein denoising, false marker coexpression & interval calibration

### Core Mulè PBMC denoising numbers
*(Extracted from `docs/ambient_isotype.md` and `docs/guides/pbmc_showcase.md`)*

- **Held-out undeclared isotype removal:** `94.5%` of counts removed on a held-out isotype control not declared as an isotype on Mulè PBMCs (5 seeds, `94.1–95.0%`; `experiments/figures/output/tables/fig2_heldout_iso.tsv`).
- **On-target retention:** Positive-lineage retention score (`positive_score`) of `0.902` across 5 benchmark seeds (`experiments/figures/output/tables/number_ledger.md`).
- **Within-lineage dynamic range:** Median positive-lineage Spearman rank agreement `0.993` across 6 benchmark cohorts and `0.997` (`0.997 ± 0.0004`) across 5 Mulè PBMC seeds (`experiments/figures/output/tables/fig2_summary.tsv`), compared with `0.936` for scAR, `0.894` for dsb, and `0.745` for totalVI.
- **In-sample vs. held-out unstained cell removal:**
  - Included in training (in-sample): `81.7%` mean across 5 seeds (`78.1–86.4%`; `experiments/figures/output/tables/ed_fig8_metrics.tsv`; ~`95%` in the single-seed showcase walkthrough).
  - Held out of training (out-of-sample): `74.0%` across 5 seeds (`73.3–74.5%`; `experiments/figures/output/tables/fig2_summary.tsv`; `72.6%` in the 3-seed v4.1 sweep), with residual counts concentrated on abundant ubiquitous markers (`CD18`, `HLA-ABC`).

### Four-mechanism critique of false marker coexpression in unanchored VAEs
*(Extracted from `docs/ambient_isotype.md`)*

Unanchored single-level multimodal VAEs such as `totalVI` can produce synthetic double-positive populations (e.g., `CD4+CD8+` T cells or `CD19+CD14+` streaks) via four compounding mechanisms:

1. **Non-subtracted multiplicative foreground:** `totalVI`'s `get_normalized_expression(..., include_protein_background=False)` returns $(1 - \pi_{cp})\,\beta_{cp}\,\alpha_{cp}$, retaining background $\beta_{cp}$ inside foreground predictions.
2. **Shared-latent smoothing across sparse 3'-mRNA boundaries:** High *CD4* mRNA dropout places CD4 and CD8 T cells in adjacent transcriptional neighborhoods, so decoding smooth prior weights $1 - \pi_{cp}(z_c)$ bridges them into `CD4+CD8+` cells.
3. **Unmodeled per-cell ambient/Fc coupling:** Without empty-droplet or isotype anchoring, correlated technical noise (debris, Fc-sticky monocytes) enters `z` and creates cross-lineage diagonal streaks (`CD19+CD14+`, `CD3+CD14+`).
4. **Prior-only decoding:** Decoding $1 - \pi_{cp}(z_c)$ alone predicts positive signal whenever nearby latent cells express a marker, even when the cell's own $y_{cp}$ sits at background.

HDProVI breaks all four links via additive $A_{cp} + N_{cp}$ subtraction, 15% modality dropout in `qu`, count-conditioned `native_posterior` + robust Bayes positivity, and optional compound gating (`min_native_counts=3.0, min_fold_over_background=2.0`)—reducing Mulè `CD4+CD8+` (`≥ 3` counts) from `68.5%` in `totalVI` (`73.9%` within T cells) to `1.8%` (`2.0%` within T cells; `2.3% ± 0.8%` across 5 held-out seeds) with `native_posterior` and `1.0%` (`1.3%` within T cells) with compound gating, while preserving genuine `CD19+CD20+` B cells (`11.1%` / `11.0%` vs. `11.7%` in `totalVI` and `22.0%` raw).

### Complementary operating-point comparison (5 seeds, stained Mulè PBMCs)
*(Extracted from `docs/guides/pbmc_showcase.md`; provenance: `experiments/figures/output/png/fig2.png`, `experiments/figures/output/png/ed_fig7.png`, `experiments/figures/output/tables/number_ledger.md`)*

A fixed 3-count cutoff favors methods that subtract background. Sensitivity-matched and rank-based metrics across 5 seeds on stained Mulè cells (excluding the 773 unstained cells):

- **Equal sensitivity (95% true-positive recall):** At fixed 95% recall, `totalVI` achieves a lower `CD4+CD8+` false discovery proportion than HDProVI (`0.167` vs. `0.314`).
- **Fc-sticky `CD3+CD14+` pairs (`≥ 3` counts):** Remain elevated across every method—`43.5%` for HDProVI, `45.5%` for scAR, and `77.5%` for totalVI.
- **True T-cell coexpression recall:** At the fixed 3-count threshold, `CD3+CD4+` recall is `0.895` (`totalVI`: `0.986`) and `CD3+CD8+` is `0.838` (`totalVI`: `0.988`).
- **Within-lineage dynamic range (Spearman with raw counts in positive lineages):** `0.997` (`0.997 ± 0.0004`) for HDProVI vs. `0.936` for scAR, `0.894` for dsb, and `0.745` for totalVI.

### Uncertainty interval coverage & negative-control calibration
*(Extracted from `docs/ambient_isotype.md` and `docs/scope.md`)*

- **Multi-seed pooling vs. single fit:** In pilot benchmarks, a single fit covered planted native counts at `83%` for nominal `95%` intervals, rising to `89%` across 5 pooled seeds. Using `n_draws=25` instead of `100` loses 4–9 points of tail coverage.
- **Simulation transfer:** On both simulations, a global offset (`1` and `2` counts) transferred `95%` nominal coverage onto stained signal cells (`0.948` on both, up from `0.89` and `0.84` pre-calibration), though worst-case single proteins stood at `0.90` and `0.68`.
- **Failure of held-out isotypes as calibration controls:** Held-out isotypes achieved full coverage even while abundant biological proteins in the same cells remained under-covered.
- **Per-protein unstained calibration on Mulè PBMCs (84 proteins = 83 biological + 1 held-out undeclared isotype, 5 seeds):** A single global offset left `6/84` proteins uncalibrated, led by `CD18` (`50%`), `HLA-ABC` (`58%`), and `CD5` (`60%`). Passing `per_protein=True` (default `max_offset=None`) and `observed_counts` brought all 84 proteins into calibration (`0/84` uncalibrated, minimum `93.0%`) with zero median width increase on already-calibrated markers and `upper <= y` preserved everywhere.

### Illustrative 10x 5k PBMC run medians
*(Extracted from `docs/quickstart.md`)*

- GPU runs of `docs/examples/first_fit.py`: median `native_posterior` counts **505** for CD3 in T cells (seed range `497–542`) and **404** for CD19 in B cells (seed range `385–519`), dropping to **8** for CD3 and **0** for CD19 in RNA-negative cells.

---

## Figure 3 — Computational scaling (wall time & peak GPU VRAM)

*(Extracted from `docs/installation.md`; provenance: `experiments/figures/output/tables/fig3_scaling.tsv`)*

Single-seed setup and training times alongside peak allocated CUDA VRAM (`torch.cuda.max_memory_allocated()`) on one GPU under default settings (150 epochs, 100-epoch KL warm-up, `batch_size=256`, `protein_noise_model="ambient_isotype"`, `device_cache=True`, benchmarked on subsets of the 53,201 stained Mulè PBMCs with 4,000 genes and 87 proteins; 100,000-cell row resampled with replacement):

| Cells | HDProVI (`ambient_isotype`) time | Peak GPU VRAM | `totalVI` time | `MrVI` time |
| --- | --- | --- | --- | --- |
| 5,000 | 12 s | 191 MiB (0.19 GiB) | 26 s | 24 s |
| 15,000 | 23 s | 404 MiB (0.39 GiB) | 70 s | 68 s |
| 30,000 | 52 s | 696 MiB (0.68 GiB) | 135 s | 136 s |
| 53,201 | 101 s | 1,115 MiB (1.09 GiB) | 239 s | 244 s |
| 100,000 *(resampled)* | 193 s | 1,903 MiB (1.86 GiB) | 441 s | 454 s |

---

## Figure 4 & Extended Data Fig. 5 — Cohort statistics, counterfactual DE & latent null behavior

*(Extracted from `docs/scope.md` and `docs/guides/cohort_and_de.md`)*

- **Small-cohort training sensitivity (`< 5,000` cells):** In simulations of 480 to 4,000 cells across 16 donors, default 150-epoch training missed true donor effects in `3 of 24` fits (all at `<= 2,000` cells). Training for 400 epochs with a shorter warm-up recovered `24 of 24`, at the cost of higher residual background on absent proteins (`0.99` vs. `0.71` counts).
- **Global-null counterfactual DE FWER (`experiments/figures/output/tables/fig4_de_null_100.tsv`):** Across 100 shuffled 10-vs-10 Mulè null splits, composite-null EB-t (`is_de_eb`) controls FWER at `0%` RNA and `0–1%` protein, versus `11–12%` for legacy donor bootstrap (`is_de_fdr`).
- **Partial-null shared-decoder pleiotropy (`experiments/figures/output/tables/ed5_de_power_fdr.tsv`):** Under planted donor programs, decoding through a shared latent space spills onto correlated null genes: `0.50` FDP for EB-t and `0.44` for donor bootstrap (`is_de_fdr`) at `N=4` donors/group, dropping to `0.00` for EB-t at `N >= 6`, whereas pseudobulk `edgeR` and `PyDESeq2` stay at `0.00` across `N=4..8`.
- **Formal count-GLM inflation on denoised protein sums:** Treating rounded `native_posterior` sums as raw NB counts inflated Mulè CD4 T-cell null `edgeR` QL rejections from `4%` to `28%`.
- **Mulè sex DE positive control (`F vs M` in CD4 T cells; `experiments/figures/output/tables/number_ledger.md`):** Dedicated benchmark ledger: `is_de_eb` calls `8` genes (100% sex-linked), whereas legacy `is_de_fdr`, `edgeR`, and `PyDESeq2` each call `10` genes (plotted showcase fit called `9` under legacy `is_de_fdr`).
- **Sample-distance & latent null behavior (3 seeds):**
  - Donor identity in complete-null simulations is predictable from `z` in `73–99%` of cells (vs. `6%` chance), and from `u` in `6.1–8.6%` of cells (vs. `6.25%` chance in 16-donor simulations).
  - Posterior width of `u` is much wider than count sampling noise: two count draws from identical simulated cells differed by `0.10–0.15` of the `u` width (where `1.0` would match).
  - Cell-count imbalance in `sample_group_test` (8 samples/group null): rejected `4 of 100` nulls at 300 vs. 450 cells/sample, rising to `55–58%` at 100 vs. 1,000 cells/sample. Under the same 100 vs. 1,000 cells/sample null, `differential_abundance_test` stayed calibrated (`3–7%` rejections per cell type across 200 simulations).
  - `get_sample_divergence` matches R `GloScope` 1.4.0 and 2.0.1 to `1e-13` (`tests/test_gloscope.py`).
  - `audit_sample_effects` SNR ratio varied strongly as a single point estimate (`12.7` vs. `224.4` across two fits of Mulè PBMCs).
- **Sample-confounded FACS benchmark (`PDC101` 277-plex, 8 sorted populations):** `u` lineage purity `0.714` vs. `z` `0.989`.

---

## Figure 5 & Extended Data — Whole-transcriptome decoding & modality-dropout query alignment

*(Extracted from `docs/guides/rna_and_batch_correction.md` and `docs/guides/mudata_and_query.md`)*

- **4,000 HVGs + frozen-`z` `WholeTranscriptomeDecoder` vs. direct 15k–22k expressed-gene training:** Training `HDProVI` directly on 15,000–22,000 expressed genes degraded multi-batch `u` mixing (`-5.0 pp`), reduced cell-type purity (`-2.3 pp`), and increased GPU VRAM `5.3×`. Post-fit `WholeTranscriptomeDecoder` achieves `~2–4.5×` faster convergence, preserves 100% of HVG-4k quality, and captures `95–97%` of all-gene non-HVG denoising gains.
- **15% modality dropout on held-out Mulè queries (`experiments/figures/output/tables/number_ledger.md`):** Cuts the mean `u` L2 gap between RNA-only and CITE-seq embeddings by `25.0%` (`0.469 → 0.352`; cosine `0.992 → 0.995`).
