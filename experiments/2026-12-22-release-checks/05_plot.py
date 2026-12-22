"""Purpose: figures for the release checks.

Run:     PYTHONPATH=../figures python 05_plot.py   (from this folder)
Inputs:  runs/unstained_*.tsv, runs/latent*.tsv, runs/resources_*.tsv
         stored removal per seed, from fits/hdprovi_ambient_isotype/mule/s<SEED>/native_posterior.parquet (NOTES.md, section 4)
Outputs: fig_unstained.png  share removed from unstained cells, per seed and arm
         fig_latent.png     donor accuracy from u and z, and SD of standardised u differences
         fig_resources.png  time, GPU memory and host memory against cells
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
STORED = {20261107: 0.756, 20261108: 0.730, 20261109: 0.759}
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def read(pattern):
    """Rows of every matching run table."""
    return pd.concat([pd.read_csv(f, sep="\t") for f in sorted((HERE / "runs").glob(pattern))])


# Unstained cells -------------------------------------------------------------
d = read("unstained_*.tsv").set_index(["arm", "seed"])["removed_total"] * 100
fig, ax = plt.subplots(figsize=(3.5, 2.2), layout="constrained")
arms = ["stored fit", "trained on", "held out"]
for seed, stored in STORED.items():
    ax.plot(arms, [stored * 100, d["trained_on", seed], d["held_out", seed]], "o-", ms=4, lw=0.8, label=str(seed))
ax.axhline(0, color="0.7", lw=0.6)
ax.set(ylabel="Counts removed from\n773 unstained cells (%)", ylim=(-10, 100), xlabel="Unstained cells during training")
fig.legend(*ax.get_legend_handles_labels(), title="Seed", loc="outside right center")
fig.savefig(HERE / "fig_unstained.png", dpi=300)
plt.close(fig)

# Latent checks ---------------------------------------------------------------
d = read("latent*.tsv")
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.2), layout="constrained")
modes = ["sample_conditioned", "sample_blind"]
for i, mode in enumerate(modes):
    sub = d[d.u_encoder_mode == mode]
    axes[0].plot([i - 0.1] * 3, sub.donor_acc_u, "o", color="#0072B2", ms=4, label="u" if i == 0 else None)
    axes[0].plot([i + 0.1] * 3, sub.donor_acc_z, "s", color="#D55E00", ms=4, label="z" if i == 0 else None)
    axes[1].plot([i] * 3, sub.sd_standardised_u, "o", color="#0072B2", ms=4)
axes[0].axhline(1 / 16, color="0.5", lw=0.7, ls="--")
axes[0].set(ylabel="Donor accuracy (16 donors)", ylim=(0, 1.05))
axes[0].legend(loc="center right")
axes[1].axhline(1, color="0.5", lw=0.7, ls="--")
axes[1].set(ylabel="SD of standardised u difference", ylim=(0, 1.1))
for ax in axes:
    ax.set_xticks(range(2), ["donor-\nconditioned", "donor-\nblind"])
    ax.set_xlim(-0.5, 1.5)
fig.savefig(HERE / "fig_latent.png", dpi=300)
plt.close(fig)

# Time and memory -------------------------------------------------------------
d = read("resources_*.tsv")
names = {"train": "training", "decomposition": "protein decomposition", "de": "differential expression",
         "diagnostics": "diagnostics", "divergence": "sample divergence", "latent": "latent u"}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), layout="constrained")
for step, label in names.items():
    sub = d[d.step == step].sort_values("cells")
    for ax, column in zip(axes, ["seconds", "gpu_gib", "peak_host_gib"], strict=True):
        line = ax.plot(sub.groupby("cells")[column].mean(), lw=0.8, label=label)[0]
        ax.plot(sub.cells, sub[column], "o", ms=2.5, color=line.get_color())
for ax, label in zip(axes, ["Seconds", "Peak GPU memory (GiB)", "Peak host memory (GiB)"], strict=True):
    ax.set(xlabel="Cells", ylabel=label, xscale="log")
axes[0].set_yscale("log")
axes[1].set_ylim(0)
axes[2].set_ylim(0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
fig.savefig(HERE / "fig_resources.png", dpi=300)
plt.close(fig)

# Published values and the repaired hold-out ----------------------------------
old = pd.read_csv(HERE.parent / "figures/output/tables/fig2_heldout_iso.tsv", sep="\t").set_index("seed") * 100
new = read("heldout-removal_s*.tsv").set_index("seed") * 100
status = pd.read_csv(HERE / "runs/heldout-protein-status.tsv", sep="\t", index_col=0)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), layout="constrained", width_ratios=[1, 1, 1.6])
for ax, before, after, title in (
    (axes[0], old.unstained_removal, new.unstained_removal, "Unstained cells"),
    (axes[1], old.heldout_iso_removal, new.undeclared_iso_removal, "Undeclared isotype"),
):
    for seed in new.index:
        ax.plot(["trained on", "held out"], [before[seed], after[seed]], "o-", color="#0072B2", ms=3.5, lw=0.7)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set(title=title, ylabel="Counts removed (%)", ylim=(-10, 102), xlim=(-0.4, 1.4))
    ax.title.set_fontsize(7)
low = status.sort_values("coverage").head(12)[::-1]
axes[2].plot(low.coverage * 100, low.index.str.replace("_PROT", "").str.strip(), "o", color="#D55E00", ms=3.5)
axes[2].axvline(90, color="0.5", lw=0.7, ls="--")
axes[2].set(xlabel="Unstained cells whose interval holds 0 (%)", xlim=(0, 100), title="12 worst of 84 proteins, held out")
axes[2].title.set_fontsize(7)
fig.savefig(HERE / "fig_heldout.png", dpi=300)
