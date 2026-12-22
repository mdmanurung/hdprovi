# Release checks (2026-12-22)

Rules written before the runs were scored.

## 1. Latent checks on simulations (`01_latent-checks.py`)

- **Donor prediction from `u`:** the benchmark simulator with every donor effect set to 0, 16 donors, 6,400 cells. The score is the package's own cross-validated balanced accuracy. Chance is 1/16 = 0.0625. Reported for the default model and for `u_encoder_mode="sample_blind"`.
- **Width of `u`:** `z` has no width of its own by default, because its donor part is a point estimate (`use_map=True`). One set of latent rates gives two independent sets of counts. If the widths of `u` cover the count noise, the difference of the two posterior means over the root of the summed variances has an SD of at most 1. An SD above 1 means the widths are too narrow.

## 2. Controls on real data (`02_controls.py`)

One fresh default fit per data set, seed 20261112, which no earlier fit used. The limits come from the 5 stored benchmark seeds, with a margin.

| Control | Pass rule | Stored seeds |
| --- | --- | --- |
| Unstained cells, kept out of training (Mulè) | at least 60% of counts removed | 71-79% |
| Sorted T cells (PDC101) | at most 2% of cells double positive for CD4 and CD8 at 3 counts | 0.9% (mean) |
| Sex genes, CD4 T cells (Mulè) | XIST higher in F; RPS4Y1 and DDX3Y higher in M; all three called | all called |

## 3. Time and memory (`03_resources.py`)

Three repeats per size, each in its own process, default arguments, Mulè cells.

## 4. Unstained cells: held out or trained on (`04_unstained-holdout.py`)

Written after control 1 failed (2.9% removed, limit 60%) and before these runs.

The benchmark runner relabels the unstained cells before it builds the hold-out split. The split then finds no cell labelled `unstained` and returns `None`, so the stored HDProVI fits trained on those cells (`fit_info.json`: `"holdout_unstained": false`).

Same code, seeds 20261107 to 20261109, two arms: `held_out` and `trained_on`.

- If `trained_on` is within 0.05 of the stored fits (0.756, 0.730, 0.759) and `held_out` is below 0.60 on all three seeds, the hold-out bug explains the published value, and the claim has to change.
- If `trained_on` does not reproduce the stored fits, the difference has another cause and the claim stays open.

### Result (jobs 26375459_0 to _5)

Share of raw counts removed from 773 unstained cells, all 83 target proteins:

| Seed | Stored fit | `trained_on` | `held_out` |
| --- | --- | --- | --- |
| 20261107 | 0.756 | 0.755 | -0.040 |
| 20261108 | 0.730 | 0.729 | 0.137 |
| 20261109 | 0.759 | 0.759 | 0.108 |

Both parts of the first rule hold, so the hold-out bug explains the published value.

- **False claim:** "with unstained cells held out of training, it removes 75.6%". Those fits trained on about 90% of the unstained cells.
- **Same fault:** `../2026-12-22-protein-uncertainty/pilot/01_fit.py` relabels before it splits. Its "8 of 87 proteins stay uncalibrated" is also an in-sample result.
- **Not affected:** simulations, PDC101, MALT and 10x fits; the 13-capture test behind the default (ADR-0015), which scores cells that cannot express the marker.
- **Affected by wording:** Mulè tables that say "unstained cells held out". TOTALVI did hold them out, so the two methods had different training cells there (773 of 53,974).

## 5. True hold-out, five seeds (`06_heldout-seeds.py`, jobs 26375640 and 26375641)

`fig_heldout.png`. Settings as in `fig2_heldout_iso.tsv`: RatIgG2b is not declared as an isotype. The script stops if an unstained cell reaches training or validation.

- Unstained counts removed: mean 5.6%, range -0.8% to 13.9% (published: 75.6%).
- Undeclared isotype removed: mean 95.3%, range 94.5% to 96.6% (published: 94.7%).
- Interval status, five seeds pooled: 6 of 84 proteins uncalibrated (published: 8 of 87).

## 6. Other results

- **Section 1 (`fig_latent.png`):** donor accuracy from `u` is 0.061-0.086 by default and 0.055-0.057 for `"sample_blind"`; chance is 0.0625. The SD of standardised `u` differences is 0.10-0.15, so the widths of `u` are not too narrow for count noise. From `z` the donor is predicted in 0.72-0.99 of cells, although no donor effect exists.
- **Section 2 (table fallback: one value per rule, `runs/controls_s20261112.tsv`):** sorted T cells 0.8% double positive, pass; XIST, RPS4Y1 and DDX3Y right sign and called, pass; unstained cells 2.9%, **fail**, explained in section 4. The 60% limit came from stored seeds that had trained on these cells.
- **Section 3 (`fig_resources.png`):** three runs per size.
- **Failure messages (`runs/failure-messages.tsv`):** an ambient profile with its proteins in reverse order raised no flag.

## Figure suite refitted

The Mulè fits behind Figs. 2 and 3 and ED Figs. 1, 2, 3 and 7 were refitted with the unstained cells held out. Old and new numbers: `../2026-12-22-mule-refit/NOTES.md`.

