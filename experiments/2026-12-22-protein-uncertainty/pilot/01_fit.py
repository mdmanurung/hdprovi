"""Purpose: refit HDProVI (default ambient_isotype) with the benchmark settings and save the model,
so the uncertainty pilot can draw per-draw protein components (the benchmark cache keeps only means).

Run (repo root, GPU node):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src:$PWD/experiments/figures \
    $PY experiments/2026-12-22-protein-uncertainty/pilot/01_fit.py <dataset> <seed> [arm]
  dataset: sim_realistic | sim_stress | mule ; arm: default (ambient_isotype) | ho (Mulè holdout)

Inputs:
  /exports/archive/.../mrtotalvi_bench/prepared/<dataset>  [experiments/figures/common/datasets.py]
Outputs:
  experiments/2026-12-22-protein-uncertainty/pilot/models/<arm>_<dataset>_s<seed>/  model.pt, draws.npz (float16 per-draw components), fit_info.json

Settings copy experiments/figures/common/runners.py:run_hdprovi_arm (150 epochs, KL warm-up 100,
batch 256, Mulè unstained blinded and held out; `ho` also holds out RatIgG2bkIsotype_PROT).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch

import hdprovi
from common.runners import _load_cached_dataset, _unstained_holdout_split

DATASET, SEED = sys.argv[1], int(sys.argv[2])
ARM = sys.argv[3] if len(sys.argv) > 3 else "default"
# arm "ho_obs": Mulè holdout plus the drift-stopping opt-in (audit_tierC.md): observed efficiency, narrow burden prior
EXTRA_INIT = {"ambient_efficiency": "observed", "ambient_burden_prior": (0.0, 0.25)} if ARM.endswith("_obs") else {}
N_DRAWS = 200 if sys.argv[1].startswith("sim") else 100  # 200 lets the pilot test 25/100/200
HELD_OUT_ISO = "RatIgG2bkIsotype_PROT"  # experiments/figures/fig2_denoising/run_fig2.py:64
OUT = Path(__file__).parent / "models" / f"{ARM}_{DATASET}_s{SEED}"

# Load data -------------------------------------------------------------------
# same loader and data seed as the benchmark; copy before changing obs
adata, ambient, isotypes, _ = _load_cached_dataset(DATASET, 301)
adata = adata.copy()
adata.uns.pop("_scvi_uuid", None)
if ARM.startswith("ho"):
    isotypes = [i for i in isotypes if i != HELD_OUT_ISO]

# Hold-out split ----------------------------------------------------------------
# built from the true labels, so before the relabelling; until 2026-12-22 it came after it and was always None
split = _unstained_holdout_split(adata, SEED) if DATASET == "mule" else None

# Blind unstained Mulè cells ----------------------------------------------------
# runners.py: unstained cells get a random stained donor label in their batch
if DATASET == "mule":
    rng = np.random.default_rng(SEED)
    s = adata.obs["sample"].astype(str).to_numpy().copy()
    b = adata.obs["batch"].astype(str).to_numpy()
    unst = s == "unstained"
    for bv in np.unique(b[unst]):
        donors = np.unique(s[(~unst) & (b == bv)])
        idx = np.flatnonzero(unst & (b == bv))
        s[idx] = rng.choice(donors, size=idx.size, replace=True)
    adata.obs["unstained_truth"] = unst
    adata.obs["sample"] = pd.Categorical(s)

# Fit ---------------------------------------------------------------------------
# benchmark seeding, setup and training arguments
scvi.settings.seed = SEED
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
setup_kw = {"protein_expression_obsm_key": "protein", "sample_key": "sample"}
if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
    setup_kw["batch_key"] = "batch"
if "counts" in adata.layers:
    setup_kw["layer"] = "counts"
hdprovi.HDProVI.setup_anndata(adata, **setup_kw)
model = hdprovi.HDProVI(
    adata, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=ambient, isotype_names=isotypes,
    **EXTRA_INIT,
)
train_kw = {"max_epochs": 150, "n_epochs_kl_warmup": 100, "accelerator": "gpu", "devices": 1,
            "batch_size": 256, "enable_progress_bar": False}
if split is not None:
    train_kw["external_indexing"] = split
t0 = time.perf_counter()
model.train(**train_kw)

# Save --------------------------------------------------------------------------
# model weights only (anndata write fails on nullable strings); data is rebuilt by this loader
model.save(OUT, overwrite=False, save_anndata=False)

# Per-draw protein components ---------------------------------------------------
# same math as HDProVAE.protein_components, without averaging over draws
from scvi import REGISTRY_KEYS
mod = model.module
mod.eval()
names = np.asarray(model.adata_manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names).astype(str)
if DATASET == "mule":
    keep_cells = np.flatnonzero(adata.obs["unstained_truth"].to_numpy())  # held-out N=0 cells
else:
    keep_cells = np.arange(adata.n_obs)
store = {k: [] for k in ("rate_np", "rate_nu", "pos_prob", "share")}
ys = []
loader = model._make_data_loader(adata=adata, indices=keep_cells, batch_size=256)
with torch.inference_mode():
    for tensors in loader:
        tensors = {k: v.to(mod.device) if isinstance(v, torch.Tensor) else v for k, v in tensors.items()}
        inf_out = mod.inference(**mod._get_inference_input(tensors), n_samples=N_DRAWS)
        gen_out = mod.generative(**mod._get_generative_input(tensors, inf_out))
        py_, eff = gen_out["py_"], gen_out["per_batch_efficiency"]
        y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY]
        pos = mod._bayes_posterior_positivity(y, eff * py_["rate_back"], eff * py_["rate_fore"], None, py_["r"],
                                              mixing_logits=py_["mixing"])
        fg = 1.0 - torch.sigmoid(py_["mixing"])
        store["rate_np"].append((eff * torch.nan_to_num(pos, nan=0.0) * py_["native_mean"]).half().cpu())
        store["rate_nu"].append((eff * fg * py_["native_mean"]).half().cpu())
        store["pos_prob"].append(torch.nan_to_num(pos, nan=0.0).half().cpu())
        store["share"].append((py_["native_mean"] / py_["rate_fore"].clamp_min(1e-8)).half().cpu())
        ys.append(y.cpu())
arrays = {k: torch.cat(v, dim=1).numpy() for k, v in store.items()}  # (draws, cells, proteins)
np.savez(OUT / "draws.npz", y=torch.cat(ys).numpy().astype(np.int32), names=names,
         cells=np.asarray(adata.obs_names[keep_cells]), **arrays)

hist = model.history
(OUT / "fit_info.json").write_text(json.dumps({
    "dataset": DATASET, "seed": SEED, "arm": ARM, "extra_init": {k: list(v) if isinstance(v, tuple) else v for k, v in EXTRA_INIT.items()}, "isotypes": isotypes, "n_draws": N_DRAWS,
    "seconds": round(time.perf_counter() - t0, 1),
    "epochs": int(len(hist["elbo_train"])) if "elbo_train" in hist else None,
}, indent=1))
print(OUT, "done")
