"""Purpose: apply the rule in NOTES.md and plot the 72 fits.

Run:     python 03_score.py
Inputs:  runs/task*.tsv     one row per schedule and fit [01_fit-schedules.py]
Outputs: summary.tsv        endpoints per schedule and size
         fig_small.png      recovery of real effects and false calls, one point per fit
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
LABELS = {"A": "A: 150 epochs (default)", "B": "B: 400 epochs, old warm-up", "S": "S: 3,000 steps"}
COLOURS = {"A": "#0072B2", "B": "#D55E00", "S": "#009E73"}
SEED = 20261107  # horizontal jitter only


def summarise(table):
    """Endpoints of NOTES.md for one group of fits."""
    return pd.Series({
        "fits": len(table), "success": (table["recovery"] >= 0.5).mean(), "recovery": table["recovery"].median(),
        "false_calls": table["false_call_share"].mean(), "absent_native": table["absent_native"].mean(),
        "minutes": table["seconds"].median() / 60,
    })


def main():
    """Summarise, print the comparison with A, and draw both endpoints."""
    runs = pd.concat([pd.read_csv(f, sep="\t") for f in sorted((HERE / "runs").glob("task*.tsv"))])
    per_size = runs.groupby(["cells", "schedule"]).apply(summarise, include_groups=False)
    overall = runs.groupby("schedule").apply(summarise, include_groups=False)
    per_size.to_csv(HERE / "summary.tsv", sep="\t")
    print(per_size.round(2).to_string(), "\n", overall.round(3).to_string())
    print((overall[["success", "false_calls"]] - overall.loc["A", ["success", "false_calls"]]).round(3).to_string())

    plt.rcParams.update({"font.size": 7})
    rng = np.random.default_rng(SEED)
    sizes = sorted(runs["cells"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), layout="constrained")
    for ax, column, ylabel in ((axes[0], "recovery", "Fitted / true log2 fold change"),
                               (axes[1], "false_call_share", "Share of 29 unchanged proteins called")):
        for i, name in enumerate(LABELS):
            for x, size in enumerate(sizes):
                y = runs.loc[(runs["schedule"] == name) & (runs["cells"] == size), column]
                ax.scatter(x + (i - 1) * 0.25 + rng.uniform(-0.05, 0.05, len(y)), y, s=12, color=COLOURS[name],
                           label=LABELS[name] if x == 0 else None)
        ax.set_xticks(range(len(sizes)), [f"{s:,}" for s in sizes])
        ax.set(xlabel="Cells (16 donors)", ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(0.5, ls=":", color="grey", label="success threshold")
    axes[0].set_title("Real donor effects found")
    axes[1].set_title("False calls where only ambient differs")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper", frameon=False)
    fig.savefig(HERE / "fig_small.png", dpi=300)


if __name__ == "__main__":
    main()
