# HDProVI default configuration: benchmark report

Run `default-20261208-c`, package state `db18ad6`. GPU time: about 47 of the 60 allowed hours, the `z` work included.

Rules: `benchmarks/frozen.yaml`, committed before this run scored any development data. It was amended four times before then; the last change, a search tie-break, came after tuning scores. The development sets were not unseen: earlier runs had scored them, and some default and `ambient_isotype` fits are reused from a 7 December run whose results had been read.

## Result

**Negative result: the default stays `protein_noise_model="totalvi"` with package settings.** No candidate was eligible under the frozen rule (`benchmarks/verdicts/default/verdict.json`).

The result is close for two alternatives, and the current default also fails a guard.

  | Arm (package settings)                                    | Removal vs default | Why it was not eligible                                                                                     |
  | --------------------------------------------------------- | ------------------ | ----------------------------------------------------------------------------------------------------------- |
  | totalVI with one signal factor per protein (`fore_scale`) | +0.23              | zeroes CD325 on PDC101 in 5 of 5 seeds (raw mean 0.02 counts); more proteins lose their ranking on 10x MALT |
  | `ambient_isotype` (needs empty droplets)                  | +0.07              | CD56 loses its raw ranking on 10x MALT more often than under the default                                    |
  | `totalvi` (default)                                       | reference          | zeroes 6 to 11 proteins on Mulè, 26 to 50 on PDC101, 0 to 2 on 10x 3’ v3.1                                  |

Positive Score, scIB batch, scIB biology and capture mixing of these two arms stayed within the floors (`figures/decision_forest.png`).

## Owner decision after the held-out test (2026-12-09)

The frozen verdict above stands. After it, the owner asked for `ambient_isotype` to be tested on the held-out set and then chose `protein_noise_model="auto"` as the default: `ambient_isotype` when an ambient profile and isotype names are given, `totalvi` with a warning otherwise (ADR-0015, `benchmarks/decisions.tsv` rows H1 and D1). ADR-0016 (2026-12-10) then made `"ambient_isotype"` the default value and removed `"auto"`.

Held-out result, five seeds, differences from the default on the same seed (`figures/holdout_ambient.png`): removal +0.26 (0.76 against 0.50), Positive Score -0.03, scIB biology +0.005, scIB batch -0.006, capture mixing -0.007, lineage AUROC +0.02, proteins zeroed -1.0 (0 against 1.0), **proteins flat +2.2 (3.2 against 1.0)**. The flat count fails the frozen flat guard on this set too.

The held-out table was rescored for this run; the default’s numbers match the first scoring except kBET (up to 0.01, scIB batch up to 0.002). Earlier readouts, not part of the rule (`figures/droplets_readout.png`, `figures/coexpression.png`, `figures/fore_vs_ambient.png`): droplets help modestly, the gated output (raw counts times foreground probability) matters more, and `fore_scale` flattens signal inside positive cells (rank agreement with raw 0.37 against 0.84 for `ambient_isotype`).

## Descriptive comparisons after the verdict (Mulè and the real data sets)

These plots were made after the frozen verdict, outside its rules, one training seed per method on Mulè unless noted. They describe; they decided nothing.

- **Marker patterns** (`figures/marker_dotplots.png`, `figures/marker_violins.png`): raw, dsb, the default, `ambient_isotype`, scAR and the original scPDA show similar lineage patterns. The original DecontPro removes real signal (CD64, CD11b, CD31 vanish from monocytes). totalVI 1.5.2 keeps the most signal in negative cells.
- **Marker pairs** (`figures/coexpression.png`, log1p counts, cells with at least 1 count of both): CD19 with CD14 is 12.8% for the default and 0.4% for `ambient_isotype`; CD19 with CD20, a real pair, stays near 11 to 12%. `fore_scale` collapses positive cells onto lines.
- **`fore_scale` against `ambient_isotype`** (`figures/fore_vs_ambient.png`): `fore_scale` removes more on 5 of 6 real sets, but rank agreement with raw counts inside positive lineages is 0.37, against 0.84 for `ambient_isotype` and 0.79 for the default (median over 10 markers on Mulè). Positive Score only checks detection, so it missed this.
- **Droplets and the gated output** (`figures/droplets_readout.png`): droplets help modestly. The gated readout (raw counts times foreground probability) removes 0.90 and 0.79 of the background for the droplet-free default on Mulè and PDC101, and 0.95 and 0.86 for `ambient_isotype`.
- **`ambient_isotype` against scAR** (`figures/scar_vs_ambient.png`, 5 seeds, native counts): higher removal on 6 of 7 real sets (0.96 against 0.78 on Mulè, 0.76 against 0.36 on the held-out set), far lower on PDC101 (0.13 against 0.85). It zeroes no protein; scAR zeroes 8.4 per fit on Mulè. It has more flat proteins on the held-out set (3.2 against 0) and PDC101. scAR used its own defaults and per-batch profiles.

## The question and the arms

Three axes: batch correction (scIB batch on `u`), biology conservation (scIB bio on `u`) and protein denoising (removal on negative cells, Positive Score on positive cells, from `native` counts).

Candidates: five protein models (`totalvi`, `fore_scale`, `ambient`, `ambient_isotype`, `decontpro` form), each with package and tuned settings, and all but `decontpro` with searched settings (no `decontpro` setting was feasible). Baselines: raw counts, totalVI 1.5.2, scVI, scAR, dsb, the original scPDA and DecontPro. 5 training seeds, paired differences.

Data: a simulation with known truth (4 sets), Mulè, PDC101, four public 10x sets, and one held-out public set (GSE328561, 13 captures, 80,230 cells) that no earlier work had used.

## Evidence

### A droplet-free arm had the highest removal of the four main package-setting arms

Averaged over development groups, `ambient` and `ambient_isotype` removed 0.55 to 0.58 of the raw counts on negative cells. The default removed 0.48. `fore_scale`, which uses no droplets, removed 0.71. Positive Score was 0.98 to 0.99 for all four (`figures/pareto_denoise.png`; values from `benchmarks/results.tsv`). `fore_scale` is not eligible, and its lead does not hold on every data set: `ambient_isotype` is ahead on 10x 5’.

### Tuned and searched settings did not help

The inherited tuned settings were worse on batch correction or Positive Score for every protein model (`figures/decision_forest.png`). The searched settings (50 search iterations on separate simulation seeds) gave no eligible arm. The tuning simulations were saturated (most settings scored 1.000 on both denoising metrics), so this says little about what a search on harder data would find.

### Against totalVI 1.5.2

  |                              | Removal | Positive Score | scIB biology | scIB batch |
  | ---------------------------- | ------- | -------------- | ------------ | ---------- |
  | Development, HDProVI default | 0.48    | 0.99           | 0.70         | 0.84       |
  | Development, totalVI 1.5.2   | -0.68   | 1.00           | 0.66         | 0.86       |
  | Held out, HDProVI default    | 0.50    | 0.96           | 0.62         | 0.65       |
  | Held out, totalVI 1.5.2      | -0.50   | 0.98           | 0.60         | 0.68       |

totalVI 1.5.2 had higher batch scores (by 0.02 in development and 0.03 held out) and HDProVI higher biology scores (by 0.03 and 0.03). Both gaps reach the 0.02 floor (`figures/pareto_latent.png`).

The denoising columns are not like for like. totalVI’s output keeps the background rate in the foreground, while HDProVI’s `native` subtracts it. The negative removal of totalVI (values above the raw counts) follows from that definition at least in part (`figures/pareto_denoise.png`). The HDProVI default removed nothing on PDC101 (-0.01).

### Held-out set

The chosen arm was the reference, so rule 4 needed no confirmation (`benchmarks/verdicts/holdout/verdict.json`). The held-out set describes the default only. Capture mixing within donor was 0.66 for the default, 0.56 for totalVI, 0.51 for scVI and 0.37 without integration (`figures/capture_mixing.png`). The default zeroed up to 2 proteins per seed there, and its biology score (0.62) was level with unintegrated PCA (0.62).

## `z` and donor separation

`z` is not a map of cells. It separates donors far more than totalVI does (`figures/z_mixing.png`). Upstream MrVI (RNA only) does too (table fallback: not plotted).

  | Mulè, donor mixing within a run (1 = mixed), median of 5 seeds | Range over 5 lineages |
  | -------------------------------------------------------------- | --------------------- |
  | `u`                                                            | 0.88 to 0.96          |
  | totalVI, donor as batch key                                    | 0.88 to 0.96          |
  | totalVI, run as batch key                                      | 0.49 to 0.69          |
  | `z`                                                            | 0.08 to 0.18          |
  | upstream MrVI `z`                                              | 0.07 to 0.10          |

In the simulation, `z` separated donors in cell types with no planted donor effect (per-simulation means 0.00 to 0.06, single fits up to 0.24; table fallback: not plotted). Sample distances there were 0.80 times as large as in cell types with an effect (table fallback: three summary numbers per simulation, `distances_default.tsv`).

A search over this behaviour (19 of a planned 50 iterations) found that `z_u_prior_scale=-2.0` mixed donors like totalVI on one screening seed (table fallback: `benchmarks/z_search/results.tsv`). The owner decided not to depart from MrVI, so the search stopped and nothing changed. The 5-seed confirmation did not finish.

## Limits

- **The result depends on two sharp guards.** Without the flat-protein guard, `ambient_isotype` would have been chosen. Without both the dead and flat guards, `fore_scale` would have been chosen. Without the dead guard alone, nothing changes. A single near-empty antibody can fail the dead guard, and the reference itself fails it. The MALT flat failure concerns CD56 (raw mean 32), whose rank correlation with raw is weak under the default too (0.10 to 0.18), so it depends on the 0.1 cut. These are sensitivity statements, not a change of rule.
- `fore_scale` ran to the 400-epoch cap on PDC101 and the simulations, while the default stopped early. Its removal gain there mixes the model with training length.
- The simulation is too easy for denoising: many arms reach removal near 1.
- Positives and negatives on real data are proxies (unstained cells, sorted populations, RNA-defined marker contrasts).
- Mulè has one donor in both runs, so donor and run are nearly confounded there.
- Several fits stop before KL warm-up ends: Mulè at 148 epochs (weight 0.69), the held-out set at 100 epochs (0.47; scVI 0.25), and some MALT, PDC101 and 10x 5' fits. The capture-mixing comparison with scVI is at unequal KL weight.
- Held-out set: the three captures with 36,601 genes have only 2 classical monocytes, and timepoint is confounded with capture.
- `fore_scale` and `decontpro` are patched ports, not the original scPDA or DecontPro. The originals were run as baselines.
- Earlier work on Mulè (3 seeds, one resolution) found that two high-removal fits, read as prior-gate or r*y values, split lineages into more protein clusters than raw or dsb values (`mrtotalvi_bench/tuso_dsb_20261202/ws/G_latent_umap/figures/top5/adt_fragmentation.png`). This run did not retest it with `native`.
- `z` was not part of the frozen axes. Its donor separation was found after the rules were frozen.
- Differential expression was not tested.
- `auto-optimize-code` was permitted but not used.

## Files

  | What                                                                                   | Where                                                                                          |
  | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
  | Rules, decisions                                                                       | `benchmarks/frozen.yaml`, `benchmarks/decisions.tsv`                                           |
  | Scores                                                                                 | `benchmarks/results.tsv`, `benchmarks/readout_scores.tsv`, `benchmarks/search_scores.tsv`      |
  | Verdicts                                                                               | `benchmarks/verdicts/{latent,denoise,default,holdout}/verdict.json`                            |
  | Figures                                                                                | `figures/` beside this report                                                                  |
  | Marker plots, pairs, `fore_scale` and scAR comparisons, held-out `ambient_isotype`     | `benchmarks/marker_dotplots.py`, `coexpression.py`, `scar_vs_ambient.py`, `holdout_ambient.py` |
  | MrVI and simulation `z` numbers (work folder `mrtotalvi_bench/bench_default_20261208`) | `z_mixing/diagnose_mrvi_s*.tsv`, `tuso_z/candidates/f000/finalists.tsv`                        |
  | `z` work                                                                               | `benchmarks/z_mixing.py`, `benchmarks/z_diagnose.py`, `benchmarks/z_search/`                   |

dsb values are not counts, so dsb has a lineage AUROC only and no point in the Pareto figures. scVI has no protein output. One-batch sets (MALT, 10x 3’ v3.1) have no batch axis.
