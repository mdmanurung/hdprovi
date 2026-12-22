"""Purpose: pilot figures. (a) reliability of pooled count intervals on the simulations;
(b) Mulè unstained cells (native = 0): per-protein coverage at offset 0 against raw counts.

Run (repo root): $PY experiments/2026-12-22-protein-uncertainty/pilot/05_figures.py
Inputs:
  pilot/tables/coverage_curve.tsv          [pilot/03_calibrate.py]
  pilot/models/ho_mule_s<seed>/draws.npz   [pilot/01_fit.py]
  pilot/models/ho_obs_mule_s<seed>/draws.npz (optional; drift-stopping settings)
Outputs:
  pilot/figures/fig_reliability.png, pilot/figures/fig_mule_proteins.png (+ source tsv per panel)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6, "pdf.fonttype": 42})
STRATUM_COLOR = {"native0": "#1b9e77", "absent_protein": "#7570b3", "native>0": "#d95f02"}
STRATUM_LABEL = {"native0": "true native = 0 (entries)", "absent_protein": "protein absent everywhere",
                 "native>0": "true native > 0"}
SEED_STYLE = {1: ":", 3: "--", 5: "-"}

# Panel a: reliability curves -----------------------------------------------------
curve = pd.read_csv(HERE / "tables" / "coverage_curve.tsv", sep="\t")
curve.to_csv(FIG / "fig_reliability_source.tsv", sep="\t", index=False)
fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 70 * MM), sharey=True)
for ax, ds in zip(axes, ["sim_realistic", "sim_stress"]):
    for (s, k), g in curve[curve.dataset == ds].groupby(["stratum", "seeds"]):
        g = g.sort_values("level")
        ax.plot(g.level, g.coverage, SEED_STYLE[k], color=STRATUM_COLOR[s], lw=1)
    ax.plot([0.5, 1], [0.5, 1], color="grey", lw=0.6)
    ax.axhline(0.95, color="grey", lw=0.4, ls=":")
    ax.set(title=f"{ds} (6,400 cells, 29 targets)", xlabel="nominal level", xlim=(0.5, 1), ylim=(0.4, 1))
axes[0].set_ylabel("empirical coverage of true native count")
handles = [plt.Line2D([], [], color=c, lw=1.2, label=STRATUM_LABEL[s]) for s, c in STRATUM_COLOR.items()]
handles += [plt.Line2D([], [], color="black", ls=ls, lw=1, label=f"{k} seed{'s' * (k > 1)} pooled") for k, ls in SEED_STYLE.items()]
fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.80, 0.5), frameon=False)
fig.subplots_adjust(left=0.07, right=0.79, bottom=0.17, top=0.9, wspace=0.08)
fig.savefig(FIG / "fig_reliability.png", dpi=300)

# Panel b: Mulè unstained cells per protein --------------------------------------
rng = np.random.default_rng(20261107)


def mule_cov(prefix):
    """Per-protein share of unstained cells whose pooled 95% interval includes 0, plus raw mean."""
    runs = [np.load(p, allow_pickle=True) for p in sorted((HERE / "models").glob(f"{prefix}_mule_s*/draws.npz"))]
    if not runs:
        return None
    y = runs[0]["y"].astype(np.int64)
    draws = []
    for r in runs:
        pos = r["pos_prob"].astype(np.float32)
        share = np.clip(r["share"].astype(np.float32), 0, 1)
        fg = rng.random(pos.shape) < pos
        draws.append(np.where(fg, rng.binomial(np.broadcast_to(y, pos.shape), share), 0))
    lo = np.quantile(np.concatenate(draws), 0.025, axis=0)
    return pd.DataFrame({"protein": runs[0]["names"].astype(str), "coverage": (lo <= 0).mean(0),
                         "raw_mean": y.mean(0), "n_seeds": len(runs)})


base = mule_cov("ho")
obs = mule_cov("ho_obs")
base = base[~base.protein.str.contains("sotype") | (base.protein == "RatIgG2bkIsotype_PROT")]
src = base.assign(setting="default")
if obs is not None:
    obs = obs[obs.protein.isin(base.protein)]
    src = pd.concat([src, obs.assign(setting="observed efficiency, burden prior (0, 0.25)")])
src.to_csv(FIG / "fig_mule_proteins_source.tsv", sep="\t", index=False)

fig, ax = plt.subplots(figsize=(120 * MM, 75 * MM))
ax.scatter(base.raw_mean, base.coverage, s=8, color="#d95f02", label=f"default ({int(base.n_seeds.iloc[0])} seeds pooled)", zorder=3)
if obs is not None:
    ax.scatter(obs.raw_mean, obs.coverage, s=8, marker="^", color="#1b9e77",
               label=f"observed efficiency,\nburden prior (0, 0.25)\n({int(obs.n_seeds.iloc[0])} seeds pooled)", zorder=3)
# label the default-setting proteins below 0.9; alternate label side so close points do not collide
for i, (_, r) in enumerate(base[base.coverage < 0.9].sort_values("coverage").iterrows()):
    dx = 4 if i % 2 == 0 else -4
    ax.annotate(r.protein.replace("_PROT", ""), (r.raw_mean, r.coverage), fontsize=5.5, xytext=(dx, -2),
                textcoords="offset points", ha="left" if dx > 0 else "right")
iso = base[base.protein == "RatIgG2bkIsotype_PROT"]
ax.scatter(iso.raw_mean, iso.coverage, s=20, facecolor="none", edgecolor="black", lw=0.7, label="held-out isotype", zorder=4)
ax.axhline(0.95, color="grey", lw=0.5, ls=":")
ax.set(xscale="log", xlabel="mean raw count in unstained cells (log scale)",
       ylabel="share of cells whose 95% interval includes 0",
       title="Mulè: 773 held-out unstained cells, true native = 0")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.subplots_adjust(left=0.11, right=0.66, bottom=0.15, top=0.9)
fig.savefig(FIG / "fig_mule_proteins.png", dpi=300)
print("written", FIG)
