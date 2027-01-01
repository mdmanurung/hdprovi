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

---

## DRVI Consensus vs. Single-Seed DRVI vs. MOFA-FLEX Benchmark (Arm 1 & Arm 2)

*(Provenance: `experiments/2026-12-31-drvi-mofaflex-bench/results/{arm1_sim, arm2_sln}/{summary.tsv, per_program.tsv, metrics.json}`; training jobs `26431752` & `26431799`, post-`add_to_counts=0.5` rescore job `26432056`.)*

### Arm 1 setup (`arm1_sim`)

- **Dataset:** `9,600` CITE-seq cells (`16` donors across `2` batches, `2,000` genes + `26` surface proteins incl. `2` isotypes).
- **8 planted programs:** `4` lineage programs (`L1_T`, `L2_B`, `L3_Mono`, `L4_NK`), `1` continuous cross-lineage IFN-like program (`P5_ifn`), `1` donor-condition program (`P6_cond`, true condition-shifted count = `1`), `1` single-donor outlier program (`P7_d1`, active only in donor `d05`), and `1` lane/batch artifact (`A_lane`).
- **Methods compared:**
  - **HDProVI DRVI** (`n_latent=16`, `decoder_mode="drvi"`, `5` seeds, **0 prior gene sets**, count-scale damping `add_to_counts=0.5` at `reference_library_size=1e4`): raw single-seed `z` (`drvi_single_z`), minimum-energy knockout single-seed (`drvi_single_ko`), and 5-seed `consensus_drvi_programs()` filtered to `reproducible` ($\ge 4/5$ seeds), `repro + partial` ($\ge 2/5$), or `all`.
  - **MOFA-FLEX `0.1.2`** (full-batch `batch_size=0`, `3` seeds each): `mofaflex_informed` (non-negative, `lr=0.01`, `init_factors=0`, given `7` prior gene sets = `5` partial true priors + `2` decoys), `mofaflex_uninformed` (non-negative, `lr=0.01`, `init_factors=0`, `0` priors), and `mofaflex_signed` (official `MOFA` preset, `lr=0.05`, `0` priors).

### Arm 1 family-averaged head-to-head comparison (`arm1_sim`, post-`add_to_counts=0.5`)

| Method / Family | Priors | `K` | Redundant | Recall (bio 6) | Recall (all 8) | Precision | Mean bio `r` | Bio gene AUPRC | `P5_ifn` `r` | `P6_cond` `r` (det.) | Cond sig (true=1) | `P7_d1` `r` | `A_lane` `r` | Null FWER | Med. batch $\eta^2$ | Med. ADT coh. | Pair match frac |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`drvi_consensus_repro`** | 0 | **7.0** | **0.0** | **1.000** | 0.875 | **1.000** | **0.921** | **1.000** | **0.919** | **0.936** (`100%`) | **1.0** | **0.827** | 0.030 | 0.020 | 0.003 | **0.737** | — |
| `drvi_consensus_repro_partial` | 0 | 10.0 | **0.0** | **1.000** | **1.000** | 0.800 | **0.921** | **1.000** | **0.919** | **0.936** (`100%`) | **1.0** | **0.827** | **0.914** | 0.040 | 0.002 | 0.540 | — |
| `drvi_consensus_all` | 0 | 27.0 | 2.0 | 1.000 | 1.000 | 0.370 | 0.921 | 1.000 | 0.919 | 0.936 (`100%`) | 3.0 | 0.827 | 0.914 | 0.020 | 0.002 | 0.209 | — |
| `drvi_single_ko` (5-seed mean) | 0 | 11.2 | 1.0 | 0.867 | 0.800 | 0.668 | 0.827 | 0.932 | 0.700 | 0.918 (`100%`) | 1.4 | 0.656 | 0.580 | 0.028 | 0.002 | 0.440 | 0.317 |
| `drvi_single_z` (5-seed mean) | 0 | 19.6 | 3.6 | 0.900 | 0.825 | 0.519 | 0.746 | 0.649 | 0.617 | 0.809 (`100%`) | 8.0 | 0.580 | 0.472 | 0.004 | 0.002 | 0.367 | 0.068 |
| `mofaflex_informed` (3-seed mean) | 5+2 | 15.0 | 2.0 | 0.889 | 0.667 | 0.489 | 0.659 | 0.631 | 0.546 | 0.699 (`100%`) | 5.3 | 0.020 | 0.017 | 0.040 | 0.005 | 0.593 | 0.267 |
| `mofaflex_uninformed` (3-seed mean) | 0 | 16.0 | 1.3 | 0.667 | 0.500 | 0.333 | 0.538 | 0.617 | 0.454 | 0.247 (`0%`) | 4.0 | 0.033 | 0.021 | 0.040 | 0.003 | 0.475 | 0.062 |
| `mofaflex_signed` (3-seed mean) | 0 | 32.0 | 0.3 | 0.500 | 0.375 | 0.104 | 0.494 | 0.949 | 0.450 | 0.482 (`67%`) | 14.3 | 0.045 | 0.029 | 0.020 | 0.000 | 0.398 | 0.000 |

### Arm 2 real mouse SLN111+SLN208 CITE-seq (`arm2_sln`, `30,474 × 4,000` HVGs + `110` ADT, `49` mouse Hallmarks)

| Method / Family | Priors | `K` | Med. CT AUROC | Min. CT AUROC | Cell-type sil. | Max batch $\eta^2$ | Med. ADT coh. | Hallmark frac | `Ifit3` AUROC | Pair usage `r` | Pair gene cos |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`drvi_consensus_repro_partial`** | **0** | 38.0 | **0.979** | **0.849** | **0.094** | **0.001** | 0.500 | **0.658** | **0.960** | — | — |
| **`drvi_consensus_repro`** | **0** | 12.0 | 0.964 | 0.672 | -0.035 | **0.001** | **0.542** | 0.583 | 0.876 | — | — |
| `drvi_single_ko` (5-seed mean) | 0 | 41.6 | 0.975 | 0.842 | 0.056 | 0.003 | 0.481 | 0.545 | 0.918 | 0.607 | 0.254 |
| `drvi_single_z` (5-seed mean) | 0 | 58.6 | 0.954 | 0.817 | 0.066 | **0.001** | **0.660** | 0.271 | 0.887 | **0.698** | 0.020 |
| `mofaflex_informed` (3-seed mean) | 49 | 59.0 | 0.965 | 0.787 | 0.003 | 0.250 | 0.438 | 0.367 | 0.901 | 0.330 | 0.300 |
| `mofaflex_uninformed` (3-seed mean) | 0 | 32.0 | 0.958 | 0.802 | 0.009 | 0.206 | 0.462 | 0.594 | 0.897 | 0.362 | **0.806** |
| `mofaflex_signed` (3-seed mean) | 0 | 64.0 | 0.889 | 0.718 | 0.010 | **0.001** | 0.307 | **0.672** | 0.801 | 0.251 | 0.372 |

### Key mechanistic & per-seed findings (`arm1_sim` & `arm2_sln`)

1. **Exact attribution of `consensus_drvi_programs()` (`arm1_sim` `reproducible` tier = 7/7 biological programs, `0` false positives):** Recovers all 7 biological programs (`L1_T`, `L2_B`, `L3_Mono`, `L4_NK`, `P5_ifn=0.919`, `P6_cond=0.936`, `P7_d1=0.827` automatically flagged `max_sample_share=1.000`, `top_sample=d05`, `n_active_samples=1`) with gene AUPRC = `1.000` and Precision@N = `1.000`; the lane artifact `A_lane` (`r=0.914`) stays in `partial` (`3/5` seeds).
2. **Why `z_off` + positive-only knockout `[ko]_+` + `add_to_counts=0.5` damping were each essential:**
   - Under HDProVI's hierarchical `z = z_base(u) + eps` (`MoG` prior on `u`), inactive splits sit at non-zero offsets; empirical `z_off = argmin logsumexp_g l_k` + `[ko]_+` lifted Arm 1 recovery from `1/8` to `7/7` biological programs.
   - On sparse real 4,000-HVG scRNA-seq (`arm2_sln`, `median_lib = 1,102` UMIs), undamped raw log-rate knockout (`add_to_counts=0`) gave `+9 nat` swings to near-zero ghost genes (`0.4–2.0 CPM`), depressing `reproducible` count (`3`), `hallmark_enriched_frac` (`0.000` repro / `0.156` repro+partial), and `Ifit3` AUROC (`0.479` / `0.892`). Adding count-scale damping (`add_to_counts=0.5` at `reference_library_size=1e4`, i.e., `50 CPM`) jumped `arm2_sln` `reproducible` programs `3 → 12`, Hallmark enrichment `0.000 → 0.583` (`0.658` `repro+partial` vs. MOFA-FLEX informed `0.367`), `Ifit3` AUROC to `0.960` (`repro+partial`; `0.876` strict `repro`), and cell-type silhouette to `0.094` (`repro+partial`, 30× MOFA-FLEX informed `0.003`; strict `repro` `-0.035`), while also improving Arm 1 (`mean_bio_r 0.913 → 0.921`, `P7_d1 0.794 → 0.827`, strict 1-to-1 biological `repro+partial` precision `0.700`, `n_cond_sig 2.0 → 1.0`).
3. **Comparison against MOFA-FLEX:** Without any prior gene sets, `consensus_drvi_programs()` outperforms prior-informed MOFA-FLEX on both Arm 1 (cell `r`, gene AUPRC, strict biological precision, condition specificity, single-donor `P7_d1`, ADT coherence) and Arm 2 (`repro+partial` vs. `mofaflex_informed`: `median_ct_auroc 0.979 vs. 0.965`, `sil_celltype 0.094 vs. 0.003`, `max_batch_eta2 0.001 vs. 0.250`, `hallmark_enriched_frac 0.658 vs. 0.367`, `Ifit3 AUROC 0.960 vs. 0.901`, `median_prot_coherence 0.500 vs. 0.438`; strict `repro` reaches `0.542` coherence with narrower lineage coverage: `median_ct_auroc 0.964`, `sil_celltype -0.035`, `Ifit3 0.876`).

---

## Expanded 6-Dataset × 6-Method Gene-Program Benchmark & Rare-Cell Empirical Ablations

*(Provenance: `experiments/2026-12-31-drvi-mofaflex-bench/results/{cross_dataset_summary.md, cross_dataset_arm1.tsv, cross_dataset_real_means.tsv, cross_dataset_real_per_arm.tsv, rare_ablation_1_2/, rare_ablation_3/}`; SLURM GPU jobs `26432155` [Tasks 1–6], `26432186` [`rare_abl3`], and `26432428` [`gp_backfill`].)*

### Benchmark cohorts (6 datasets, `160,074` total evaluated cells)

1. **`arm1_sim`** (`9,600 × 2,000` RNA + `26` ADT, `16` donors, `2` batches, `8` planted programs: `6` core biological + `1` single-donor outlier `P7_d1` + `1` unmodeled lane artifact `A_lane`).
2. **`arm2_sln`** (`30,474 × 4,000` RNA + `110` ADT, `4` samples, `27` cell types, `49` mouse Hallmarks, `Ifit3` state positive control).
3. **`arm3_mule`** (`30,000` stratified stained human PBMCs × `4,000` RNA + `87` ADT, `20` donors, `18` cell types, `45` human Hallmarks, biological `sex` positive control).
4. **`arm4_spa`** (`30,000` stratified GSE194315 human SpA/Psoriasis PBMCs × `4,000` RNA + `239` ADT, `51` donors, `30` cell types, `45` Hallmarks).
5. **`arm5_bmmc`** (`30,000` stratified NeurIPS 2021 / OpenProblems `OP-CITE` GSE194122 BMMCs × `4,000` RNA + `134` ADT, `12` samples, `4` sites, `45` cell types, `47` Hallmarks — Mowgli's flagship CITE-seq benchmark).
6. **`arm6_longit`** (`30,000` stratified GSE328561 longitudinal human PBMCs × `4,000` RNA + `137` ADT, `13` captures, `7` donors, `25` cell types, `47` Hallmarks; no separate lane/site batch key, so `batch` reflects `donor` identity).

### Six method families compared

- **HDProVI DRVI** (`decoder_mode="drvi"`, `protein_noise_model="totalvi"` across all 6 cohorts because empty-droplet profiles were not uniformly available across external cohorts, `5` seeds, `0` priors, `add_to_counts=0.5`, `n_latent=16` Arm 1 / `32` real arms, `kl_warmup=40`).
- **Vanilla RNA-only DRVI** (`scvi.external.DRVI`, `5` seeds, `0` priors, `DRVITrainingPlan` default `kl_warmup="auto" = max_epochs = 200`, same `z_off` + `add_to_counts=0.5` knockout consensus).
- **TrynkaLab GPU cNMF** (`TrynkaLab/cNMF@main` `cnmf 1.7.1`, `20` GPU coordinate-descent iterations + `5` single replicates, `K=16` Arm 1 / `32` real arms, `60–106s` total per 30k arm).
- **MOFA-FLEX `0.1.2`** (`informed` with all Hallmarks, `uninformed`, and `signed`, `3` seeds each).
- **SPECTRA `0.2.1`** (`informed` global mode seeded with all Hallmarks + `10` de novo factors, `3` seeds, GPU-accelerated exact loss).
- **Mowgli `0.1.0`** (OT-iNMF on paired RNA + shifted-CLR ADT, `3` seeds; audited and run with `optim="adam", lr=0.05, w_regularization=0.001` after verifying default `LBFGS` in `float32` with `w_reg=0.05` collapsed to `W = 1/K` at `N >= 9.6k`).

### Table A — Arm 1 planted truth (`arm1_sim`, all 6 method families; strict 1-to-1 biological precision excluding `A_lane` and redundant copies)

| Family | `K` | Redund. | Recall6 | Bio Prec | Bio `r` | AUPRC | `P5_ifn` | `P6_cond` | Cond sig | `P7_d1` | `A_lane` | Null FWER | Max batch $\eta^2$ | ADT coh. | Pair `r` / `gcos` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`drvi_consensus_repro`** | **7.0** | **0.0** | **1.000** | **1.000** | **0.921** | **1.000** | **0.919** | **0.936** | **1.0** | **0.827** | 0.030 | 0.02 | 0.019 | **0.737** | — |
| `drvi_consensus_repro_partial` | 10.0 | **0.0** | **1.000** | 0.700 | **0.921** | **1.000** | **0.919** | **0.936** | **1.0** | **0.827** | 0.914 | 0.04 | 0.133 | 0.540 | — |
| `vanilla_drvi_consensus_repro` | 9.0 | **0.0** | **1.000** | 0.778 | 0.911 | **1.000** | 0.869 | 0.890 | **1.0** | **0.879** | 0.966 | 0.06 | 0.019 | 0.564 | — |
| `cnmf_consensus` (TrynkaLab GPU) | 16.0 | **0.0** | **1.000** | 0.375 | 0.824 | **1.000** | 0.893 | 0.848 | 3.0 | 0.268 | 0.909 | 0.04 | 0.818 | 0.065 | — |
| `spectra_informed` (3-seed mean) | 16.0 | 4.0 | **1.000** | 0.375 | 0.730 | 0.746 | 0.818 | 0.750 | 4.3 | 0.146 | 0.808 | 0.02 | 0.603 | 0.410 | 0.920 / 0.929 |
| `mofaflex_informed` (3-seed mean) | 15.0 | 2.0 | 0.889 | 0.356 | 0.659 | 0.631 | 0.546 | 0.699 | 5.3 | 0.020 | 0.017 | 0.04 | 0.023 | 0.593 | 0.554 / 0.785 |
| `mofaflex_uninformed` (3-seed mean) | 16.0 | 1.3 | 0.667 | 0.250 | 0.538 | 0.617 | 0.454 | 0.247 | 4.0 | 0.033 | 0.021 | 0.04 | 0.028 | 0.475 | 0.487 / 0.698 |
| `mowgli`* (fixed Adam, 3-seed mean) | 16.0 | 2.7 | 0.722 | 0.271 | 0.494 | 0.070 | 0.087 | 0.428 | 2.3 | 0.034 | 0.079 | 0.06 | 0.006 | 0.374 | 0.494 / 0.165 |

*\*`mowgli` triggers the automated low-loading check on `arm1_sim` (`mean_bio_gene_auprc = 0.070 < 0.15`).*

### Table B — Macro-average across 5 real CITE-seq cohorts (`arm2_sln`, `arm3_mule`, `arm4_spa`, `arm5_bmmc`, `arm6_longit`)

| Family | `K` | Med CT AUROC | Min CT AUROC | CT Spec | Sil CT | KM ARI | KM NMI | Max batch $\eta^2$† | ADT coh. | Hallmark | Null FWER‡ | Pair `r` / `gcos` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`drvi_consensus_repro_partial`** | 41.0 | 0.976 | 0.825 | 0.447 | **0.083** | 0.291 | 0.601 | 0.108 | 0.558 | 0.727 | 0.07 | — |
| **`drvi_consensus_repro`** | 11.2 | 0.923 | 0.616 | 0.493 | -0.018 | 0.269 | 0.553 | 0.071 | **0.584** | 0.711 | 0.04 | — |
| `drvi_single_ko` (5-seed mean) | 42.8 | 0.968 | 0.819 | 0.412 | 0.062 | 0.326 | 0.604 | 0.083 | 0.506 | 0.662 | 0.04 | 0.587 / 0.257 |
| `drvi_single_z` (5-seed mean) | 55.7 | 0.940 | 0.743 | 0.191 | 0.066 | 0.312 | 0.621 | 0.043 | 0.607 | 0.253 | 0.04 | 0.688 / 0.019 |
| `vanilla_drvi_consensus_repro` | 31.4 | 0.978 | 0.806 | **0.590** | 0.080 | 0.340 | 0.616 | 0.070 | 0.327 | 0.753 | 0.05 | — |
| `vanilla_drvi_consensus_repro_partial` | 55.4 | **0.984** | **0.878** | 0.467 | 0.069 | 0.395 | 0.634 | 0.082 | 0.253 | 0.693 | 0.04 | — |
| `cnmf_consensus` (TrynkaLab GPU) | 32.0 | 0.958 | 0.825 | 0.364 | 0.053 | **0.406** | **0.653** | 0.117 | 0.175 | 0.650 | 0.01 | — |
| `cnmf_single` (5-rep mean) | 32.0 | 0.953 | 0.817 | 0.412 | 0.018 | 0.409 | 0.623 | 0.126 | 0.196 | 0.628 | 0.01 | **0.954 / 0.995** |
| `mofaflex_informed` (3-seed mean) | 56.6 | 0.947 | 0.773 | 0.098 | 0.010 | 0.254 | 0.555 | 0.435 | 0.455 | 0.564 | 0.02 | 0.426 / 0.262 |
| `mofaflex_uninformed` (3-seed mean) | 32.0 | 0.945 | 0.775 | 0.110 | 0.022 | 0.240 | 0.567 | 0.398 | 0.479 | 0.744 | 0.02 | 0.470 / 0.733 |
| `mofaflex_signed` (3-seed mean) | 64.0 | 0.898 | 0.739 | 0.084 | 0.021 | 0.253 | 0.565 | **0.015** | 0.305 | 0.774 | 0.09 | 0.311 / 0.432 |
| `spectra_informed` (3-seed mean) | 56.6 | 0.941 | 0.742 | 0.060 | 0.003 | 0.224 | 0.532 | 0.150 | 0.323 | **0.931** | 0.01 | 0.810 / 0.853 |
| `mowgli` (fixed Adam, 3-seed mean) | 32.0 | 0.885 | 0.734 | 0.277 | -0.097 | 0.261 | 0.392 | 0.084 | 0.397 | 0.510 | 0.02 | 0.388 / 0.143 |

*† On `arm6_longit` (7 donors, 13 captures without separate lanes), `batch` equals `donor` (excluding `arm6_longit`, HDProVI DRVI `repro` 4-cohort mean max batch $\eta^2$ is `0.022`). ‡ `Null FWER` is averaged across `n = 4` cohorts (Arms 3–6; `arm2_sln` has 4 samples and no null permutation FWER). Note: on real cohorts, `drvi_consensus_repro` / `repro_partial` still exhibit co-expressed program usage redundancy (`redundancy_frac = 0.402` / `0.318`, now flagged per program via `max_peer_usage_corr`).*

### Key cross-dataset conclusions & honest tradeoffs

1. **Multimodal coherence + cell-type geometry + batch control:** Across all 5 real CITE-seq cohorts, `HDProVI DRVI` achieves the highest surface-protein coherence (max signed Spearman `r`) among consensus and external workflows (`0.584` `repro` / `0.558` `repro+partial`, `1.8–2.2×` Vanilla RNA-only DRVI `0.253–0.327` and `3.2×` cNMF `0.175`; raw single-seed `drvi_single_z` is higher at `0.607` with diffuse loadings and `0.253` Hallmark enrichment) and highest 5-cohort aggregate cell-type silhouette (`+0.083` `repro+partial`, median `+0.094`; strict `repro` alone has `-0.018`), while keeping macro-mean batch leakage `~4–6×` (`3.7–6.2×`) lower than non-negative MOFA-FLEX (`0.071–0.108` vs. `0.398–0.435`).
2. **Cohort-level biological positive controls:** On `arm3_mule` (20 human donors), `HDProVI DRVI (repro)` recovered biological sex cleanly in strict consensus (`n_sex_sig=1`, `q=4.3e-14`), while `vanilla_drvi_consensus_repro_partial` (`n_sex_sig=3`, `q=1.2e-16`) and `spectra_informed` (`n_sex_sig=3`, median `q=8.8e-06`) also recovered sex and `MOFA-FLEX` (`0/3` modes), `cNMF` (`q=0.79`), and `Vanilla DRVI repro` (`q=0.092`) missed it; on `arm2_sln`, `HDProVI DRVI (repro+partial)` achieved #1 `Ifit3` state AUROC (`0.960`); on Mowgli's flagship NeurIPS `OP-CITE` (`arm5_bmmc`, 45 cell types), `HDProVI DRVI (repro+partial)` outperformed Mowgli (`med_ct 0.975 vs. 0.873`, `sil_ct +0.101 vs. -0.108`, `Hallmark 0.783 vs. 0.542`, `ADT coh 0.476 vs. 0.422`) and had `~3×` lower batch leakage than cNMF (`0.113 vs. 0.317`).
3. **Honest tradeoff vs. Vanilla DRVI & TrynkaLab GPU cNMF:** Under the benchmark's tight `n_latent=32, kl_warmup=40` schedule, `Vanilla DRVI` (RNA-only, `kl_warmup=200` via `DRVITrainingPlan` `"auto" = max_epochs`, no hierarchical donor `eps`) recovered more strict `repro` factors (`31.4 vs. 11.2`) and slightly higher RNA-only `med_ct` (`0.978 vs. 0.923` `repro` / `0.976` `repro+partial`), and `TrynkaLab GPU cNMF` led `kmeans_nmi` (`0.653`) and speed (`60–106s`), at the cost of losing surface-protein alignment (`0.175–0.327`), batch robustness (`cNMF` `0.818` Arm 1 / `0.317` BMMC), and hierarchical donor decomposition.

### Rare-cell empirical ablations (Upgrades 1, 2, 3 — evidence-gated adopt/reject)

*(Provenance: `experiments/2026-12-31-drvi-mofaflex-bench/results/{rare_ablation_1_2, rare_ablation_3}/`; SLURM job `26432186`.)*

1. **Upgrade 1 (`usage_corr` subsampling on `0.08%` 25-cell lineages — isolates `usage_corr` subsampling variance):** Uniform `10%` subsampling (mimicking `20k/200k` cells) dropped Neutrophil `3/3`-seed matching to `60%`. Naive unweighted activity-stratified subsampling inflated RMSE `3.6×` (`0.0736` vs. `0.0203`) and added `30.4` FN edges (**rejected**). **Exact two-pass chunked full-data BLAS `usage_corr`** (plus exact chunked `u_r2` and full-dataset `library_corr`) achieved `0.0000` RMSE, `0` FP/FN edges, and `100%` `0.08%` matching in `0.22s` (`30k` cells), `0.39s` (`50k`), `1.40s` (`200k`), and `3.60s` (`500k`) (**adopted in `v4.2.0`**).
2. **Upgrade 2 (rare rescue rules & `similarity_metric`):** A naive rarity rule (`active_fraction < 0.02 & mean_gene_cos >= 0.80`) admitted Arm 1's 24-cell false positive `P10` (`precision 1.000 → 0.875`, **rejected**); `similarity_metric="gene"` degraded Arm 2 `repro` `med_ct` (`0.964 → 0.925`, **rejected**). Quality-gated `partial` filtering (tested rule `2D`: `soft_to_l1_ratio >= 0.25, u_r2 >= 0.50, max_usage >= 20.0`, with `min_max_usage=1.0`) raised Arm 2 `med_ct=0.979, Hallmark=0.677, sil_ct=+0.135`, while admitting only Arm 1's unmodeled lane artifact `P8` (`A_lane`, strict 1-to-1 biological precision `7/8 = 0.875`, `0` spurious non-planted FPs; note `u_r2` is prevalence-bounded for `<1%` states so inspect `donor_var_fraction` alongside it).
3. **Upgrade 3 (headroom/KL warm-up vs. unsupervised PCA+Leiden `WeightedRandomSampler(alpha=0.5)` on `arm2_ultra_rare` 25–30 cell lineages + `arm1_sim` calibration, 3 seeds = `3/3` unanimity for `repro`):**
   - On `arm2_ultra_rare`, pure **`n_latent=48 + n_epochs_kl_warmup=100` (`C1`, uniform, zero sampler distortion)** lifted strict `repro` AUROC for `0.08%` `pDCs` (`0.469 → 0.967`), `0.08%` `Red-pulp macrophages` (`0.576 → 0.950`, `0.998` `repro+partial`), `0.10%` `Neutrophils` (`0.790 → 0.929`, `0.979` `repro+partial`, focal `P6` `951` cells), and `0.27%` `Erythrocytes` (`0.551 → 0.890`, focused `3/3` split `P14` with `486` active cells), while **improving** unweighted held-out RNA/protein recon NLL vs. `C0` (`1158.3/284.2 → 1155.2/283.2`, `-3.1/-1.0`; total `val_elbo` moved `-1480.0 → -1491.9` due to KL across 48 vs. 32 dims) and achieving the best `repro+partial` `Ifit3` (`0.983`), `Hallmark` hits (`13`), and `sil_ct` (`0.110`). Caveats: one-vs-rest AUROC on 25-cell lineages can stay high (`0.95–0.97`) via broader myeloid programs (`C1` `repro` lacked a dedicated RPM program, present in `C1` `repro+partial` `P27`), and on low-rank `arm1_sim` under 3-seed unanimity, excess headroom (`C1`, `n_latent=24`) over-split factors out of strict `repro` (`recall_bio6 0.667 → 0.333`, `repro+partial` `1.000`, `val_recon_rna/prot 2133.5/88.5 → 2134.8/88.7`, `repro+partial` `max_batch_eta2 0.018 → 0.245`).
   - Both persistent (`C2`) and 70%-annealed (`C3`) uncorrected `WeightedRandomSampler` **degraded** unweighted validation recon NLL on `arm2_ultra_rare` (`+4.2–5.7` RNA / `+2.2–2.3` prot **vs. `C1`**, i.e., `+1.1–2.6` RNA **vs. `C0`**; `val_elbo -1498.5/-1496.5`), shifted `arm1_sim` seed-0 normalized expression (`0.072–0.077` log2 MAD vs. `C1`), leaked Erythrocyte markers into `15.6k` cells (`P19`, `51.9%`, `soft_to_l1_ratio=0.036`; `ery_auroc 0.890 → 0.836` in `C3` `repro`, `0.846` in `C2`, `0.872` in `C3` `repro+partial`), lost focal Neutrophil markers in `C3` `repro` (`P5` was a `71.5%` ribosomal/sample artifact, `donor_var_fraction=0.741`), dropped `repro+partial` `Ifit3` (`0.983 → 0.930`; strict `repro` `0.910 → 0.930`), and ticked `arm1_sim` `null_fwer` up (`0.02 → 0.06` in `C3`) (**uncorrected `WeightedRandomSampler` rejected**; document `n_latent=48` [tested; up to `64` on heterogeneous atlases] + default `n_epochs_kl_warmup=100`).
