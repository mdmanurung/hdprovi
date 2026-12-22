"""Purpose: check that the package functions (hdprovi.protein_native_intervals and
hdprovi.calibrate_protein_intervals) reproduce the pilot's coverage on the saved pilot models.

Run (repo root, GPU node):
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD/src:$PWD/experiments/figures \
    $PY experiments/2026-12-22-protein-uncertainty/06_validate_package.py
Inputs:
  pilot/models/default_<sim>_s<seed>/, pilot/models/ho_mule_s<seed>/   [pilot/01_fit.py]
  /exports/archive/.../prepared/<sim>_s301/truth.pkl
Outputs:
  tables/package_validation.tsv   coverage per dataset and stratum, before and after calibration
  tables/mule_protein_status.tsv  per-protein calibration status on Mulè unstained cells
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scvi

import hdprovi
from common.runners import _load_cached_dataset

SEEDS = [20261107, 20261108, 20261109, 20261110, 20261111]  # experiments/figures/config.yaml
N_DRAWS = 100  # approved I2
HERE = Path(__file__).parent
PREP = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/prepared")
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)


def setup(dataset):
    """Data registered exactly as in pilot/01_fit.py (Mulè: unstained cells relabelled as seed 1 did)."""
    adata, _, _, _ = _load_cached_dataset(dataset, 301)
    adata = adata.copy()
    adata.uns.pop("_scvi_uuid", None)
    if dataset == "mule":
        rng = np.random.default_rng(SEEDS[0])
        s = adata.obs["sample"].astype(str).to_numpy().copy()
        b = adata.obs["batch"].astype(str).to_numpy()
        unst = s == "unstained"
        for bv in np.unique(b[unst]):
            donors = np.unique(s[(~unst) & (b == bv)])
            idx = np.flatnonzero(unst & (b == bv))
            s[idx] = rng.choice(donors, size=idx.size, replace=True)
        adata.obs["unstained_truth"] = unst
        adata.obs["sample"] = pd.Categorical(s)
    kw = {"protein_expression_obsm_key": "protein", "sample_key": "sample"}
    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        kw["batch_key"] = "batch"
    if "counts" in adata.layers:
        kw["layer"] = "counts"
    hdprovi.HDProVI.setup_anndata(adata, **kw)
    return adata


rows = []
# Simulations: calibrate on whole-protein-absent targets, score against planted truth ----------
for ds in ("sim_realistic", "sim_stress"):
    adata = setup(ds)
    models = [hdprovi.HDProVI.load(HERE / "pilot" / "models" / f"default_{ds}_s{s}", adata=adata) for s in SEEDS]
    scvi.settings.seed = SEEDS[0]
    iv = hdprovi.protein_native_intervals(models, adata, n_draws=N_DRAWS, batch_size=256)
    truth = pickle.load(open(PREP / f"{ds}_s301" / "truth.pkl", "rb"))
    N = truth["N"].loc[iv["q0.5"].index, iv["q0.5"].columns]  # one name-aligned table
    controls = pd.DataFrame(False, index=N.index, columns=N.columns)
    controls[[p for p in truth["absent_targets"] if p in controls.columns]] = True
    cal = hdprovi.calibrate_protein_intervals(iv, controls)
    for label, lo, hi in (("raw", iv["q0.025"], iv["q0.975"]), ("calibrated", cal["lower"], cal["upper"])):
        hit = (N.to_numpy() >= lo.to_numpy()) & (N.to_numpy() <= hi.to_numpy())
        for stratum, m in (("native0", N.to_numpy() == 0), ("native>0", N.to_numpy() > 0)):
            per = np.nanmean(np.where(m, hit, np.nan), axis=0)
            rows.append({"dataset": ds, "intervals": label, "offset": cal["offset"], "stratum": stratum,
                         "coverage": float(hit[m].mean()), "prot_cov_min": float(np.nanmin(per))})

# Mulè: calibrate on held-out unstained cells; per-protein status ------------------------------
adata = setup("mule")
models = [hdprovi.HDProVI.load(HERE / "pilot" / "models" / f"ho_mule_s{s}", adata=adata) for s in SEEDS]
unst = np.flatnonzero(adata.obs["unstained_truth"].to_numpy())
scvi.settings.seed = SEEDS[0]
iv = hdprovi.protein_native_intervals(models, adata, unst, n_draws=N_DRAWS, batch_size=256)
cal = hdprovi.calibrate_protein_intervals(iv, iv["q0.5"].index)
cal["proteins"].assign(raw_mean=adata.obsm["protein"].iloc[unst][cal["proteins"].index].mean().values).to_csv(
    OUT / "mule_protein_status.tsv", sep="\t"
)
rows.append({"dataset": "mule_unstained", "intervals": "raw", "offset": cal["offset"], "stratum": "native0",
             "coverage": cal["pooled_coverage"], "prot_cov_min": float(cal["proteins"].coverage.min())})
pd.DataFrame(rows).to_csv(OUT / "package_validation.tsv", sep="\t", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(cal["proteins"].sort_values("coverage").head(10).round(3).to_string())
