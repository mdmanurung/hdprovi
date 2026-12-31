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
   - On sparse real 4,000-HVG scRNA-seq (`arm2_sln`, `median_lib = 1,102` UMIs), undamped raw log-rate knockout (`add_to_counts=0`) gave `+9 nat` swings to near-zero ghost genes (`0.4–2.0 CPM`), depressing `reproducible` count (`3`), `hallmark_enriched_frac` (`0.000` repro / `0.156` repro+partial), and `Ifit3` AUROC (`0.479` / `0.892`). Adding count-scale damping (`add_to_counts=0.5` at `reference_library_size=1e4`, i.e., `50 CPM`) jumped `arm2_sln` `reproducible` programs `3 → 12`, Hallmark enrichment `0.000 → 0.583` (`0.658` repro+partial vs. MOFA-FLEX informed `0.367`), `Ifit3` AUROC to `0.960`, and cell-type silhouette to `0.094` (30× MOFA-FLEX informed `0.003`), while also improving Arm 1 (`mean_bio_r 0.913 → 0.921`, `P7_d1 0.794 → 0.827`, `repro_partial precision 0.667 → 0.800`, `n_cond_sig 2.0 → 1.0`).
3. **Comparison against MOFA-FLEX:** Without any prior gene sets, `consensus_drvi_programs()` outperforms prior-informed MOFA-FLEX on both Arm 1 (cell `r`, gene AUPRC, precision, condition specificity, single-donor `P7_d1`, ADT coherence) and Arm 2 (`median_ct_auroc 0.979 vs. 0.965`, `sil_celltype 0.094 vs. 0.003`, `max_batch_eta2 0.001 vs. 0.250`, `hallmark_enriched_frac 0.658 vs. 0.367`, `Ifit3 AUROC 0.960 vs. 0.901`, `median_prot_coherence 0.542 vs. 0.438`).
