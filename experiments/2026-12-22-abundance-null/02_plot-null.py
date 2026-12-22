"""Purpose: show the null rejection rate of differential_abundance_test by cells per sample.

Run:     python experiments/2026-12-22-abundance-null/02_plot-null.py
Inputs:  null_<CELLS_A>_<CELLS_B>.tsv  one p-value per simulation and cell type [01_null-cells.py]
Outputs: fig_null.png  share of p <= 0.05 with its 95% Wilson interval
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).parent
SETTINGS = [(300, 300), (300, 450), (100, 1000)]
COLOURS = {"type0": "#0072B2", "type1": "#D55E00", "type2": "#009E73"}


def main():
    """One point per cell type and setting."""
    plt.rcParams.update({"font.size": 7})
    fig, ax = plt.subplots(figsize=(3.5, 2.3), layout="constrained")
    for x, (a, b) in enumerate(SETTINGS):
        table = pd.read_csv(HERE / f"null_{a}_{b}.tsv", sep="\t")
        for i, (kind, rows) in enumerate(table.groupby("type")):
            test = binomtest(int((rows["pvalue"] <= 0.05).sum()), len(rows))
            rate, ci = test.k / test.n, test.proportion_ci(method="wilson")
            ax.errorbar(x + (i - 1) * 0.15, rate, yerr=[[rate - ci.low], [ci.high - rate]], fmt="o", ms=4,
                        color=COLOURS[kind], label=f"cell {kind[:4]} {int(kind[4]) + 1}" if x == 0 else None)
    ax.axhline(0.05, ls=":", color="grey", label="nominal 5%")
    ax.set_xticks(range(len(SETTINGS)), [f"{a} vs {b}" for a, b in SETTINGS])
    ax.set(xlabel="Cells per sample, 8 vs 8 samples", ylabel="Nulls rejected at 0.05 (95% CI)", ylim=(0, 0.2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside right upper", frameon=False)
    fig.savefig(HERE / "fig_null.png", dpi=300)


if __name__ == "__main__":
    main()
