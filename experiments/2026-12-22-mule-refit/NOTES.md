# Mulè refit with the unstained cells held out (2026-12-22)

**Purpose.** The stored HDProVI fits on Mulè had trained on the 773 unstained cells, because the benchmark runner relabelled those cells before it built the split (`../2026-12-22-release-checks/NOTES.md`, section 4). The runner is fixed. This run refits the 56 fits behind Fig. 2, Fig. 3 and ED Figs. 1, 2, 3 and 7, and scores them again.

**Run.** `sbatch refit.sbatch` (array of 7, list in `fits.txt`), then `score.sbatch` with `STEP=fig2`, `fig3` and `finish`.

**Check.** All 56 fits have `"holdout_unstained": true` in `fit_info.json`.

## What changed

HDProVI `ambient_isotype` on Mulè, mean of 5 seeds ± SD unless noted. The other methods and data sets did not change.

| Measure | Before | After | Figure |
| --- | --- | --- | --- |
| Unstained counts removed, 86 proteins | 75.6% | 5.5% ± 6.3% | `../figures/output/png/fig2.png`, c |
| Undeclared isotype removed | 94.7% | 95.3% ± 0.8% | `../figures/output/png/fig2.png`, c |
| Removal score, 8 markers | 0.817 | 0.361 ± 0.043 | `../figures/output/png/fig2.png`, a |
| Same, without burden anchoring | 0.754 | -0.009 | `../figures/output/png/ed_fig1.png`, c |
| Rank agreement with raw counts | 0.840 | 0.836 ± 0.002 | table fallback: `fig2_summary.tsv`, not drawn |
| CD4+CD8+ T cells at 3 counts | 2.7% | 2.3% ± 0.4% | `../figures/output/png/fig2.png`, d and e |
| CD4/CD8 false share at 95% sensitivity | 0.291 | 0.299 ± 0.016 (totalVI 0.167) | `../figures/output/png/fig2.png`, d |
| scIB biology / batch | 0.671 / 0.877 | 0.658 / 0.872 (MrVI 0.652 / 0.882) | table fallback: `fig3_latent_metrics.tsv`, not drawn for Mulè |
| Agreement of `u` distances across seeds | 0.933 | 0.913 ± 0.026 (totalVI 0.920) | `../figures/output/png/fig3.png`, c |

- **Protein dropout** (3 seeds, `../figures/output/png/ed_fig3.png`, a). Before, 0, 0.15 and 0.25 gave similar removal scores. Held out, 0 gives 0.46-0.51, 0.15 (default) 0.33-0.42 and 0.25 0.27-0.38. The default is unchanged: it was chosen to bring RNA-only and CITE-seq cells together in `u`, which this run does not test.
- **scAR is not comparable on unstained removal.** Its 0.590 comes from fits on all cells of each batch, unstained cells included.
- **Not refitted:** six exploratory fits (`hdprovi_ambient_isotype_obs_p025` and `_obs_p2`) still trained on unstained cells. No figure uses them.

## Two faults found on the way

- **Fig. 3 scoring stopped with `Cannot allocate memory`** (job 26376070, 6.6 of 96 GB used). Each scib-metrics call left about 1,200 memory maps of compiled JAX code; the limit is 65,530 per process (`02_check_jax_maps.py`). `jax.clear_caches()` after each scoring call fixed it.
- **Table S5 changed without new input.** Rows tied on `prob_de` at the top-250 cut-off came out in a different order. The sort is now stable.

## Jobs

| Step | Job | Time | Memory |
| --- | --- | --- | --- |
| refit | 26375943 | 15-19 min per task | GPU slice, 24 GB |
| Fig. 2 score | 26376069 | 11 min | |
| Fig. 3 score | 26376590 | 52 min | 5.7 GB |
| plots and tables | 26376591 | 3 min | 1.2 GB |

The old fits are in `cache_v2/fits_stale_unstained_in_training_20261222/`. The old tables and figures are in `../figures/output/{tables,png,pdf}_pre_holdout_20261222/`.
