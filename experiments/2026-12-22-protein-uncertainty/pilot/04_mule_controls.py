"""Purpose: real-data check of the control-calibrated offset on Mulè. Held-out unstained cells have
native = 0 for every protein. Calibrate the count offset on the held-out isotype (the control a user
would have), then score it on all target proteins of the same cells.

Run (repo root): $PY experiments/2026-12-22-protein-uncertainty/pilot/04_mule_controls.py
Inputs:
  pilot/models/ho_mule_s<seed>/draws.npz   [pilot/01_fit.py; draws stored for unstained cells only]
Outputs:
  pilot/tables/mule_controls.tsv   one row per seeds pooled x offset
"""

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = 0.95
HELD_OUT_ISO = "RatIgG2bkIsotype_PROT"  # experiments/figures/fig2_denoising/run_fig2.py:64
SEEDS = [20261107, 20261108, 20261109, 20261110, 20261111]
RNG_SEED = 20261107
HERE = Path(__file__).parent

# Load per-seed draws for the held-out unstained cells ----------------------------
runs = [np.load(p, allow_pickle=True) for s in SEEDS if (p := HERE / "models" / f"ho_mule_s{s}" / "draws.npz").exists()]
names = runs[0]["names"].astype(str)
trained_iso = [n for n in names if "sotype" in n and n != HELD_OUT_ISO]  # still anchors, native undefined
targets = [n for n in names if n not in trained_iso and n != HELD_OUT_ISO]
iso_col, tgt_col = list(names).index(HELD_OUT_ISO), [list(names).index(n) for n in targets]
y = runs[0]["y"].astype(np.int64)
print(f"{y.shape[0]} unstained cells, {len(targets)} targets, {len(runs)} seeds; trained isotypes: {trained_iso}")

rng = np.random.default_rng(RNG_SEED)
per_seed = []
for r in runs:
    # count draws: fg ~ Bernoulli(P(fg|y)); native | fg ~ Binomial(y, native share)
    pos = r["pos_prob"].astype(np.float32)
    share = np.clip(r["share"].astype(np.float32), 0, 1)
    fg = rng.random(pos.shape) < pos
    per_seed.append(np.where(fg, rng.binomial(np.broadcast_to(y, pos.shape), share), 0).astype(np.int32))

# Offset calibrated on the held-out isotype, scored on all targets ----------------
rows = []
for k in range(1, len(runs) + 1):
    d = np.concatenate(per_seed[:k], axis=0)
    lo = np.quantile(d, 0.025, axis=0)
    for a in range(0, 15):
        # truth is 0 everywhere: covered when the lower bound minus the offset reaches 0
        iso_cov = float((lo[:, iso_col] - a <= 0).mean())
        tgt_cov = (lo[:, tgt_col] - a <= 0)
        rows.append({"seeds": k, "offset": a, "iso_cov": iso_cov, "target_cov": float(tgt_cov.mean()),
                     "target_prot_min": float(tgt_cov.mean(axis=0).min()),
                     "median_native_draw": float(np.median(d[:, :, tgt_col]))})
tab = pd.DataFrame(rows)
(HERE / "tables").mkdir(exist_ok=True)
tab.to_csv(HERE / "tables" / "mule_controls.tsv", sep="\t", index=False)
for k, g in tab.groupby("seeds"):
    hit = g[g.iso_cov >= TARGET]
    a = int(hit.offset.min()) if len(hit) else None
    row = g[g.offset == (a if a is not None else 0)].iloc[0]
    print(f"seeds={k}: offset from isotype={a}  iso_cov={row.iso_cov:.3f}  target_cov={row.target_cov:.3f}"
          f"  target_prot_min={row.target_prot_min:.3f}  | offset 0: target_cov={g[g.offset == 0].target_cov.iloc[0]:.3f}")
