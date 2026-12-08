# HDProVI default configuration: benchmark report

Run `default-20261208-c`, package state `db18ad6`. Rules: `benchmarks/frozen.yaml`, committed before any score was read. GPU time: about 45 of the 60 allowed hours, the `z` work included.

## Result

**Negative result: the default stays `protein_noise_model="totalvi"` with package settings.** No candidate was eligible under the frozen rule (`benchmarks/verdicts/default/verdict.json`).

The result is close for two alternatives, and the current default also fails a guard.

| Arm (package settings) | Removal vs default | Why it was not eligible |
|---|---|---|
| totalVI with one signal factor per protein (`fore_scale`) | +0.23 | zeroes CD325 on PDC101 in 5 of 5 seeds (raw mean 0.02 counts); more proteins lose their ranking on 10x MALT |
| `ambient_isotype` (needs empty droplets) | +0.07 | CD56 loses its raw ranking on 10x MALT more often than under the default |
| `totalvi` (default) | reference | zeroes 6 to 11 proteins on Mulè, 26 to 50 on PDC101, 1 to 2 on 10x 3' v3.1 |

Positive Score, scIB batch, scIB biology and capture mixing of these two arms stayed within the floors (`figures/decision_forest.png`).

## The question and the arms

Three axes: batch correction (scIB batch on `u`), biology conservation (scIB bio on `u`) and protein denoising (removal on negative cells, Positive Score on positive cells, from `native` counts).

Candidates: five protein models (`totalvi`, `fore_scale`, `ambient`, `ambient_isotype`, `decontpro` form), each with package, tuned and searched settings. Baselines: raw counts, totalVI 1.5.2, scVI, scAR, dsb, the original scPDA and DecontPro. 5 training seeds, paired differences.

Data: a simulation with known truth (4 sets), Mulè, PDC101, four public 10x sets, and one held-out public set (GSE328561, 13 captures, 80,230 cells) that no earlier work had used.

## Evidence

### Droplets are not needed for the best denoising seen

Averaged over development groups, `ambient` and `ambient_isotype` removed 0.55 to 0.58 of the background on negative cells. The default removed 0.48. `fore_scale`, which uses no droplets, removed 0.71. Positive Score was 0.98 to 0.99 for all four (`figures/pareto_denoise.png`; values from `benchmarks/results.tsv`).

### Tuned and searched settings did not help

The inherited tuned settings were worse on batch correction or Positive Score for every protein model (`figures/decision_forest.png`). The searched settings (50 search iterations on separate simulation seeds) gave no eligible arm.

### Against totalVI 1.5.2

| | Removal | Positive Score | scIB biology | scIB batch |
|---|---|---|---|---|
| Development, HDProVI default | 0.48 | 0.99 | 0.70 | 0.84 |
| Development, totalVI 1.5.2 | -0.68 | 1.00 | 0.66 | 0.86 |
| Held out, HDProVI default | 0.50 | 0.96 | 0.62 | 0.65 |
| Held out, totalVI 1.5.2 | -0.50 | 0.98 | 0.60 | 0.68 |

Negative removal means the `native` values on negative cells exceed the raw counts. HDProVI removed background and conserved more biology; totalVI 1.5.2 had slightly higher batch scores (`figures/pareto_denoise.png`, `figures/pareto_latent.png`). These two arms also differ in how `native` is produced, so the comparison is of the two outputs, not of one component.

### Held-out set

The chosen arm was the reference, so rule 4 needed no confirmation (`benchmarks/verdicts/holdout/verdict.json`). The held-out set describes the default only. Capture mixing within donor was 0.66 for the default, 0.56 for totalVI, 0.52 for scVI and 0.37 without integration (`figures/capture_mixing.png`).

## `z` and donor separation

`z` is not a map of cells. It separates donors far more than totalVI does, as upstream MrVI does (`figures/z_mixing.png`).

| Mulè, donor mixing within a run (1 = mixed), 5 seeds | Range over 5 lineages |
|---|---|
| `u` | 0.88 to 0.96 |
| totalVI, donor as batch key | 0.88 to 0.96 |
| totalVI, run as batch key | 0.49 to 0.69 |
| `z` | 0.08 to 0.18 |
| upstream MrVI `z` | 0.07 to 0.10 |

In the simulation, `z` separated donors (0.00 to 0.06) in cell types with no planted donor effect. Sample distances there were 0.80 times as large as in cell types with an effect (table fallback: three summary numbers per simulation, `distances_default.tsv`).

A search over this behaviour (19 of a planned 50 iterations) found that `z_u_prior_scale=-2.0` mixed donors like totalVI on one screening seed (table fallback: `benchmarks/z_search/results.tsv`). The owner decided not to depart from MrVI, so the search stopped and nothing changed. The 5-seed confirmation did not finish.

## Limits

- **The result depends on two sharp guards.** A single near-empty antibody can fail an arm, and the reference itself fails the dead-protein guard. Without the flat-protein guard, `ambient_isotype` would have been eligible. This is a sensitivity statement, not a change of rule.
- The simulation is too easy for denoising: many arms reach removal near 1.
- Positives and negatives on real data are proxies (unstained cells, sorted populations, RNA-defined marker contrasts).
- Mulè has one donor in both runs, so donor and run are nearly confounded there.
- Mulè fits stop at 148 epochs with a final KL weight of 0.69.
- Held-out set: the three captures with 36,601 genes have only 2 classical monocytes, and timepoint is confounded with capture.
- `fore_scale` and `decontpro` are patched ports, not the original scPDA or DecontPro. The originals were run as baselines.
- Earlier work on this panel found that high-removal fits split lineages into more protein clusters than raw or dsb values; this run did not retest it.
- `z` was not part of the frozen axes. Its donor separation was found after the rules were frozen.
- Differential expression was not tested.
- `auto-optimize-code` was permitted but not used.

## Files

| What | Where |
|---|---|
| Rules, decisions | `benchmarks/frozen.yaml`, `benchmarks/decisions.tsv` |
| Scores | `benchmarks/results.tsv`, `benchmarks/readout_scores.tsv`, `benchmarks/search_scores.tsv` |
| Verdicts | `benchmarks/verdicts/{latent,denoise,default,holdout}/verdict.json` |
| Figures | `figures/` beside this report |
| `z` work | `benchmarks/z_mixing.py`, `benchmarks/z_diagnose.py`, `benchmarks/z_search/` |

dsb values are not counts, so dsb has a lineage AUROC only and no point in the Pareto figures. scVI has no protein output. One-batch sets (MALT, 10x 3' v3.1) have no batch axis.
