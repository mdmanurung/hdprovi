# Which default schedule for cohorts below 5,000 cells? (decision D6)

Written before any fit was scored, 2026-12-22.

- **Data:** `benchmarks/simulate.py`, 16 donors, every donor in both captures, capture SD 0.15, 4x more ambient in stimulated donors. Sizes 480, 960, 2,000 and 4,000 cells. Data seeds 301 and 302, the benchmark's.
- **Schedules:**
  - A: 150 epochs, 100-epoch warm-up (the 2.0 default).
  - B: 400 epochs, warm-up over 0.75 x cells steps (the default before 2.0).
  - S: as many epochs as give 3,000 optimiser steps, two thirds of them warm-up. The smallest benchmark data set took about 3,000 steps.
- **Training seeds:** 20261107, 20261108, 20261109. All model settings are package defaults.
- **Endpoint 1, real effects found:** `differential_expression` in cell type ct2, high-level against low-level donors, balanced over stimulation. Recovery is the mean fitted log2 fold change of the 5 graded proteins over the true one. A fit succeeds when recovery is at least 0.5.
- **Endpoint 2, false calls:** `differential_expression` in ct0, stimulated against control. No protein has a native difference there, but ambient differs 4x. The endpoint is the share of the 29 proteins called.
- **Rule:** replace A below 5,000 cells only by a schedule whose success share is at least 0.25 higher, and whose mean false-call share is at most 0.10 higher, over all 24 fits per schedule. If both B and S pass, take the one with fewer false calls. Otherwise keep A and its warning.

## Result

Scored after all 72 fits finished (`03_score.py`, `summary.tsv`, `fig_small.png`; figure inspected).

| Schedule | Fits that found the real effects | Mean false-call share | Native count left on absent proteins |
| --- | --- | --- | --- |
| A: 150 epochs | 21 of 24 | 0.000 | 0.71 |
| B: 400 epochs, old warm-up | 24 of 24 | 0.007 | 0.99 |
| S: 3,000 steps | 23 of 24 | 0.004 | 1.31 |

- **Rule:** B gains 0.125 and S gains 0.083 in success share, both below the required 0.25. A stays.
- The 3 misses of A came at 480 cells (2 of 6 fits) and 2,000 cells (1 of 6). At 4,000 cells all schedules found the effects.
- 21 of 24 against 24 of 24 is not a clear difference (Fisher exact p = 0.23), so 24 fits cannot rule out that B is better.
- False calls were rare under every schedule although ambient differed 4x. The 8-donor cohort in `../2026-12-22-default-schedule/` leaked more; it has 4 donors per group and other settings.
- **Limits:** simulated data that shares the model's form, 16 donors, 2 data sets per size.
