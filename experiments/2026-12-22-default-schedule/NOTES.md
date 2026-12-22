# Training schedule on the 8-donor drift cohort (2026-12-22)

Question: does the 2.0 default schedule (150 epochs, KL warm-up 100 epochs) stop ambient from leaking into native protein?

- **Data:** the synthetic cohort of `tests/conftest.py`, 480 cells, 8 donors, 4 against 4. P_2 and P_3 differ between groups only in ambient. P_0, P_1 and P_7 have a real difference.
- **Fits:** package default model, CPU, 3 seeds per schedule (`01_fit-drift.py`). Figure: `fig_schedule.png` (`02_plot-drift.py`).

| Schedule | Native P_2, truth 1.18 | Seeds that call all 3 real effects | Seeds that call P_2 or P_3 |
| --- | --- | --- | --- |
| Before 2.0: 400 epochs, warm-up 360 steps | 2.88-3.39 | 3 of 3 | 1 of 3 |
| 2.0 default: 150 epochs, warm-up 100 epochs | 1.05-1.82 | 1 of 3 | 0 of 3 |
| 150 epochs, batch size 64 | 3.49-4.67 | 2 of 3 | 2 of 3 |
| 400 epochs, warm-up 100 epochs | 2.81-3.34 | 2 of 3 | 1 of 3 |

Reading: on this very small cohort the new default leaks less, but often misses real donor effects. It takes about 300 optimiser steps here, against about 3,000 on the smallest benchmark data set (5,527 cells). No schedule tested does well on both.

Limits: one simulated data set far below the benchmarked size, and 3 seeds. It says nothing about cohorts above 5,000 cells.
