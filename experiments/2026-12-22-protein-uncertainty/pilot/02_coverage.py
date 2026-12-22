"""Purpose: score candidate per-cell native-protein intervals against simulation truth
(coverage at 50-95%, width), for one or more seeds pooled, and at 25/100/200 draws.

Run (repo root): $PY experiments/2026-12-22-protein-uncertainty/pilot/02_coverage.py <dataset> <seed> [<seed> ...]

Inputs:
  pilot/models/default_<dataset>_s<seed>/draws.npz        [pilot/01_fit.py]
  /exports/archive/.../prepared/<dataset>_s301/truth.pkl   [simulator; N = realised native counts, native = rate]
Outputs:
  pilot/tables/coverage_<dataset>_<seeds>.tsv   one row per method x level x n_draws x stratum
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
DRAW_COUNTS = tuple(int(x) for x in __import__("os").environ.get("DRAWS", "25,100,200").split(","))
RNG_SEED = 20261107  # project seed (experiments/figures/config.yaml)
HERE = Path(__file__).parent
PREP = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/prepared")

DATASET, SEEDS = sys.argv[1], [int(s) for s in sys.argv[2:]]

# Load truth and draws ----------------------------------------------------------
truth = pickle.load(open(PREP / f"{DATASET}_s301" / "truth.pkl", "rb"))
runs = [np.load(HERE / "models" / f"default_{DATASET}_s{s}" / "draws.npz", allow_pickle=True) for s in SEEDS]
names, cells = runs[0]["names"].astype(str), runs[0]["cells"].astype(str)
for r in runs[1:]:
    assert (r["names"].astype(str) == names).all() and (r["cells"].astype(str) == cells).all()

# one name-alignment check where truth meets the draws
targets = [p for p in names if p not in truth["isotypes"]]
col = [list(names).index(p) for p in targets]
N_true = truth["N"].loc[cells, targets].to_numpy(float)
rate_true = truth["native"].loc[cells, targets].to_numpy(float)
y = runs[0]["y"][:, col].astype(np.int64)
recon = (truth["N"] + truth["A"] + truth["B"]).loc[cells, targets].to_numpy()
print("y == N+A+B for", round(float((recon == y).mean()), 4), "of entries")


# Candidate intervals -----------------------------------------------------------
def draws_for(run, method, n, rng):
    """(n, cells, targets) draws of one candidate native quantity."""
    pos = run["pos_prob"][:n][:, :, col].astype(np.float32)
    share = np.clip(run["share"][:n][:, :, col].astype(np.float32), 0, 1)
    if method == "rate_np":  # expected native given y (what native_posterior averages)
        return run["rate_np"][:n][:, :, col].astype(np.float32)
    if method == "rate_nu":  # expected native ignoring y (z-conditional)
        return run["rate_nu"][:n][:, :, col].astype(np.float32)
    if method == "count_bern":  # fg ~ Bernoulli(P(fg|y)); native | fg ~ Binomial(y, native share)
        fg = rng.random(pos.shape) < pos
        return np.where(fg, rng.binomial(np.broadcast_to(y, pos.shape), share), 0)
    if method == "count_soft":  # native ~ Binomial(y, P(fg|y) * share)
        return rng.binomial(np.broadcast_to(y, pos.shape), pos * share)
    raise ValueError(method)


rows = []
rng = np.random.default_rng(RNG_SEED)
strata = {"all": np.ones_like(N_true, bool), "native0": N_true == 0, "native>0": N_true > 0}
for method in __import__("os").environ.get("METHODS", "rate_np,rate_nu,count_bern,count_soft").split(","):
    target = rate_true if method.startswith("rate") else N_true
    for n in DRAW_COUNTS:
        # pool the first n draws of every seed: an equal-weight mixture over seeds
        d = np.concatenate([draws_for(r, method, n, rng) for r in runs], axis=0)
        for lvl in LEVELS:
            lo, hi = np.quantile(d, [(1 - lvl) / 2, (1 + lvl) / 2], axis=0)
            hit = (target >= lo) & (target <= hi)
            width = hi - lo
            for sname, m in strata.items():
                per_prot = np.nanmean(np.where(m, hit, np.nan), axis=0)
                rows.append({
                    "dataset": DATASET, "seeds": len(SEEDS), "method": method, "n_draws": n, "level": lvl,
                    "stratum": sname, "coverage": float(hit[m].mean()),
                    "prot_cov_median": float(np.nanmedian(per_prot)), "prot_cov_min": float(np.nanmin(per_prot)),
                    "width_median": float(np.median(width[m])), "n_entries": int(m.sum()),
                })

out = HERE / "tables" / f"coverage_{DATASET}_{'-'.join(map(str, SEEDS))}.tsv"
out.parent.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
print(out)
