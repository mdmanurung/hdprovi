# Pilot: uncertainty for protein decontamination (2026-12-21)

> **Correction, 2026-12-22.** The Mulè fits here trained on the unstained cells: the script relabelled them before it built the split. The script is fixed. Results with a true hold-out are in `experiments/2026-12-22-release-checks/runs/heldout-protein-status.tsv`. The simulation results are not affected.

Exploratory. Nothing here is a package result. Goal: pick evidence-based answers for the
interval decision points (I1-I7, Q1) in the uncertainty grill plan.

## What ran
- `01_fit.py`: 17 refits with the benchmark settings (150 epochs, KL warm-up 100, batch 256).
  - 5 seeds each on sim_realistic_s301 and sim_stress_s301.
  - 5 seeds on the Mulè holdout arm, which holds out unstained cells and RatIgG2bk.
  - 2 seeds on the Mulè holdout with `ambient_efficiency="observed"`, `ambient_burden_prior=(0, 0.25)`.
  - The models are saved without AnnData. Per-draw components are saved in `draws.npz`: 200 draws for the sims; 100 for Mulè, unstained cells only.
  - Fit time is about 40 s per sim fit and 100-140 s per Mulè fit, on one MIG slice.
- Parity check: the refit of sim_realistic seed 20261107 matches the cached benchmark `native_posterior` (Pearson 0.9998; removal on true-zero entries 0.470 against 0.473).
- `02_coverage.py`, `03_calibrate.py`, `04_mule_controls.py`: coverage of the candidate intervals against truth.
- `05_figures.py`: two figures (inspected):
  - `figures/fig_reliability.png`
  - `figures/fig_mule_proteins.png`

## Findings
1. **Within-fit uncertainty is far smaller than the error.**
   - On true-zero entries the model's mean is 1.32 counts with a posterior SD of 0.03, so the median |z| is 43. On positive entries the median |z| is 11 (sim_realistic, seed 20261107).
   - The error is systematic bias from the weakly identified split, not draw noise.
2. **Rate intervals cannot be calibrated.**
   - Quantiles of `native_posterior` or `native` rates cover the true rate 6-28% of the time at nominal 95%.
   - Count intervals cover 75-93% (`tables/coverage_sim_*`).
3. **Count draws work best.** The draw is fg ~ Bernoulli(P(fg|y)), then native ~ Binomial(y, native share). It beats Binomial(y, P(fg|y) x share) by 0.5-1 point.
4. **Pooling seeds is the main gain.** Count intervals at nominal 95% (`fig_reliability.png`):

   | Dataset | Stratum | 1 seed | 3 seeds | 5 seeds |
   |---|---|---|---|---|
   | sim_realistic | true zero | 0.84 | 0.93 | 0.93 |
   | sim_realistic | positive | 0.83 | 0.89 | 0.89 |
   | sim_stress | true zero | 0.74 | 0.81 | 0.84 |
   | sim_stress | positive | 0.77 | 0.83 | 0.85 |

5. **Draws.** With one seed, 25 draws lose 4-9 points at 95% against 200 draws. 100 draws come within about 2 points of 200.
6. **Misses are one-sided.** Native is biased upward.
   - Positive entries: the truth falls below the lower bound 10.7% / 15.1% of the time, and above the upper bound 0.1%.
   - True-zero entries: the lower bound is above 0 for 6.9% / 15.6%.
7. **A count offset calibrated on controls fixes the simulations.**
   - Method: subtract the smallest integer `a` that brings zero-truth controls to 95% coverage.
   - It transfers to positive entries: 5 seeds, 100-200 draws, give 0.948-0.951 on both sims, with a = 1 (realistic) and a = 2 (stress).
   - Calibrating on whole-protein-absent targets gives the same `a`.
   - Per-protein worst coverage stays at 0.90 (realistic) and 0.68 (stress).
   - With a single seed and an offset, coverage ranges from 0.88 to 0.96 depending on the seed.
8. **On real data the held-out isotype is not a usable control.**
   - **Correction (2026-12-22):** the pilot's Mulè fits relabelled the unstained cells before the split, so they trained on about 90% of them; this Mulè result is in-sample. With a true hold-out (5 seeds), 6 of 84 proteins stay uncalibrated, and only 5.6% of unstained counts are removed (`experiments/2026-12-22-release-checks/NOTES.md`, sections 4 and 5). The simulation results are not affected.
   - The held-out isotype has 100% coverage at offset 0, so it calibrates nothing.
   - In the same 773 antibody-free unstained cells, 8 of 87 proteins get confident native counts: CD18 (coverage 0.23; median native 31 of 66 raw), HLA-ABC (0.41), CD5 (0.60), CD45RA (0.73), CD31 (0.82), CD32, CD4, CD2 (0.88-0.89) (`fig_mule_proteins.png`).
   - These are the proteins with the highest raw counts. This is the panel's pan-positive identifiability risk, now seen on real data.
   - No offset under 5 counts fixes it.
   - Caveat: some of these counts could be real binding of carried-over antibody to abundant epitopes. If so, "native = 0" is not exact for them. Untested.
9. **The drift-stopping settings help only partly** (2 seeds).
   - CD18 coverage rises from 0.23 to 0.64 and HLA-ABC from 0.41 to 0.72. CD5 barely moves (0.60 to 0.63).
   - Mean coverage rises from 0.964 to 0.973. 7 proteins stay below 0.9.

## Limits
- The simulations share the model's generative form, so coverage on them is optimistic (panel E2).
- Mulè gives only a one-sided check, because truth there is 0.
- Count scale only; `size_factor` was not tested.
- Each truth set is one dataset.
- Draws were stored as float16.
