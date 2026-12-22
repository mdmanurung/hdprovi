"""Purpose: test control-calibrated levels. Pick the nominal level at which zero-truth
"control" entries reach 95% coverage, then read the coverage of native>0 entries at that level.
Real data has only zero-truth controls (unstained cells, held-out isotypes), so this tells whether
they can calibrate intervals for real signal.

Run (repo root): $PY experiments/2026-12-22-protein-uncertainty/pilot/03_calibrate.py
Inputs:
  pilot/models/default_<sim>_s<seed>/draws.npz   [pilot/01_fit.py]
  /exports/archive/.../prepared/<sim>_s301/truth.pkl
Outputs:
  pilot/tables/calibration_transfer.tsv   one row per dataset x seeds pooled x control definition
  pilot/tables/coverage_curve.tsv         coverage by nominal level, stratum, seeds pooled (for the figure)
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 0.95  # coverage the controls must reach
GRID = np.round(np.concatenate([np.arange(0.50, 0.95, 0.05), np.arange(0.95, 0.996, 0.005)]), 3)
SEEDS = [20261107, 20261108, 20261109, 20261110, 20261111]  # experiments/figures/config.yaml
N_DRAWS = 200
RNG_SEED = 20261107
HERE = Path(__file__).parent
PREP = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/prepared")

curve, transfer = [], []
rng = np.random.default_rng(RNG_SEED)
for ds in ("sim_realistic", "sim_stress"):
    # Load truth and per-seed count draws ------------------------------------
    truth = pickle.load(open(PREP / f"{ds}_s301" / "truth.pkl", "rb"))
    runs = [np.load(HERE / "models" / f"default_{ds}_s{s}" / "draws.npz", allow_pickle=True) for s in SEEDS]
    names, cells = runs[0]["names"].astype(str), runs[0]["cells"].astype(str)
    targets = [p for p in names if p not in truth["isotypes"]]
    col = [list(names).index(p) for p in targets]
    N = truth["N"].loc[cells, targets].to_numpy(float)
    y = runs[0]["y"][:, col].astype(np.int64)

    # count draws: fg ~ Bernoulli(P(fg|y)); native | fg ~ Binomial(y, native share)
    per_seed = []
    for r in runs:
        pos = r["pos_prob"][:N_DRAWS][:, :, col].astype(np.float32)
        share = np.clip(r["share"][:N_DRAWS][:, :, col].astype(np.float32), 0, 1)
        fg = rng.random(pos.shape) < pos
        per_seed.append(np.where(fg, rng.binomial(np.broadcast_to(y, pos.shape), share), 0).astype(np.int32))

    # strata: all zero-truth entries, whole-protein-absent targets (isotype-like), positives
    absent = np.isin(targets, truth["absent_targets"])[None, :] & np.ones_like(N, bool)
    strata = {"native0": N == 0, "absent_protein": absent, "native>0": N > 0}

    for k in (1, 3, 5):
        d = np.concatenate(per_seed[:k], axis=0)
        qs = np.quantile(d, np.concatenate([(1 - GRID) / 2, (1 + GRID) / 2]), axis=0)
        lo, hi = qs[: GRID.size], qs[GRID.size:]
        cov = {}
        for i, lvl in enumerate(GRID):
            hit = (N >= lo[i]) & (N <= hi[i])
            for s, m in strata.items():
                cov[(s, lvl)] = float(hit[m].mean())
                curve.append({"dataset": ds, "seeds": k, "level": float(lvl), "stratum": s, "coverage": cov[(s, lvl)]})
        # smallest level at which the control stratum reaches TARGET
        for ctrl in ("native0", "absent_protein"):
            ok = [lvl for lvl in GRID if cov[(ctrl, lvl)] >= TARGET]
            lvl_star = float(min(ok)) if ok else float("nan")
            transfer.append({
                "dataset": ds, "seeds": k, "control": ctrl, "calibrated_level": lvl_star,
                "control_cov": cov[(ctrl, lvl_star)] if ok else float("nan"),
                "positive_cov_at_level": cov[("native>0", lvl_star)] if ok else float("nan"),
                "positive_cov_at_nominal95": cov[("native>0", 0.95)],
                "control_max_cov": max(cov[(ctrl, lvl)] for lvl in GRID),
            })

(HERE / "tables").mkdir(exist_ok=True)
pd.DataFrame(curve).to_csv(HERE / "tables" / "coverage_curve.tsv", sep="\t", index=False)
pd.DataFrame(transfer).to_csv(HERE / "tables" / "calibration_transfer.tsv", sep="\t", index=False)
print(pd.DataFrame(transfer).round(3).to_string(index=False))
