"""Purpose: compare training schedules on the 8-donor drift cohort.

Run:     PYTHONPATH=src python experiments/2026-12-22-default-schedule/02_plot-drift.py
Inputs:  runs/drift_*.tsv  one row per protein and fit [01_fit-drift.py]
Outputs: fig_schedule.png  fitted native counts and fold changes, one point per seed
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
# schedule label -> (epochs, batch size, warm-up steps; 0 = the 2.0 rule)
SCHEDULES = {"before 2.0:\n400 epochs": (400, 256, 360), "2.0 default:\n150 epochs": (150, 256, 0),
             "150 epochs,\nbatch 64": (150, 64, 0), "400 epochs,\nwarm-up 100": (400, 256, 0)}
AMBIENT_ONLY = ["P_2", "P_3"]  # no planted difference; ambient is 4x higher in treated donors
PLANTED = ["P_0", "P_1", "P_7"]  # planted difference in native protein
SEED_COLOURS = {0: "#0072B2", 1: "#D55E00", 2: "#009E73"}


def main():
    """Read the runs, then draw one panel per question."""
    runs = pd.concat([pd.read_csv(f, sep="\t") for f in sorted((HERE / "runs").glob("drift_*.tsv"))])
    runs["warmup_steps"] = runs["warmup_steps"].fillna(0).astype(int) if "warmup_steps" in runs else 0
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    panels = [(axes[0], AMBIENT_ONLY, "native_fit", "Fitted native count", "Ambient-only proteins (P_2, P_3)"),
              (axes[1], PLANTED, "lfc", "log2 fold change, treated / control", "Proteins with a real effect (P_0, P_1, P_7)")]
    for ax, proteins, column, ylabel, title in panels:
        for x, key in enumerate(SCHEDULES.values()):
            rows = runs[(runs.epochs == key[0]) & (runs.batch_size == key[1]) & (runs.warmup_steps == key[2])
                        & runs.protein.isin(proteins)]
            for seed, one in rows.groupby("seed"):
                ax.scatter([x + (seed - 1) * 0.15] * len(one), one[column], s=16, color=SEED_COLOURS[seed],
                           label=f"seed {seed}" if x == 0 else None)
        ax.set_xticks(range(len(SCHEDULES)), SCHEDULES)
        ax.set(ylabel=ylabel, title=title, ylim=(-0.1, None))
        ax.spines[["top", "right"]].set_visible(False)
    truth = runs[runs.protein.isin(AMBIENT_ONLY)]["native_true"].mean()
    axes[0].axhline(truth, ls=":", color="grey", label="truth (mean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper", frameon=False)
    fig.savefig(HERE / "fig_schedule.png", dpi=300)


if __name__ == "__main__":
    main()
