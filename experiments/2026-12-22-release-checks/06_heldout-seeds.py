"""Purpose: Mulè fits that never train on the unstained cells, and the interval check on those cells.

Run:     PYTHONPATH=src:benchmarks:experiments/figures python 06_heldout-seeds.py fit SEED   (GPU, one process per seed)
         PYTHONPATH=src:benchmarks:experiments/figures python 06_heldout-seeds.py score      (GPU, after the five fits)
Inputs:  Mulè data set through experiments/figures/common/datasets.py
Outputs: runs/models/ho_mule_s<SEED>/        saved models, git-ignored
         runs/heldout-removal_s<SEED>.tsv    share removed: unstained cells, and the isotype that was not declared
         runs/heldout-protein-status.tsv     interval status per protein, five seeds pooled
Same settings as fig2_heldout_iso.tsv and the interval pilot, with the hold-out split repaired (NOTES.md, section 4).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch
from common.datasets import load_dataset
from common.runners import _unstained_holdout_split

import hdprovi

SEEDS = [20261107, 20261108, 20261109, 20261110, 20261111]
HELD_OUT_ISO = "RatIgG2bkIsotype_PROT"  # not declared as an isotype, as in run_fig2.py
N_DRAWS = 100
RUNS = Path(__file__).parent / "runs"


def prepare(seed):
    """Data with the unstained label hidden behind a random donor of the same batch."""
    adata, ambient, isotypes, _ = load_dataset("mule")
    adata = adata.copy()
    split = _unstained_holdout_split(adata, seed)
    unstained = (adata.obs["sample"].astype(str) == "unstained").to_numpy()
    labels, batch = adata.obs["sample"].astype(str).to_numpy().copy(), adata.obs["batch"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    for b in np.unique(batch[unstained]):
        hidden = np.flatnonzero(unstained & (batch == b))
        labels[hidden] = rng.choice(np.unique(labels[~unstained & (batch == b)]), size=hidden.size)
    adata.obs["sample"] = pd.Categorical(labels)
    keys = {"layer": "counts"} if "counts" in adata.layers else {}
    hdprovi.HDProVI.setup_anndata(
        adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch", **keys
    )
    return adata, ambient, [i for i in isotypes if i != HELD_OUT_ISO], unstained, split


def fit(seed):
    """Fit one seed, check the split, save the model and the shares removed."""
    adata, ambient, isotypes, unstained, split = prepare(seed)
    scvi.settings.seed = seed
    torch.cuda.manual_seed_all(seed)
    model = hdprovi.HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
    model.train(enable_progress_bar=False, external_indexing=split)
    if unstained[np.r_[model.train_indices, model.validation_indices]].any():
        raise ValueError("Unstained cells reached the training or validation set")
    model.save(RUNS / "models" / f"ho_mule_s{seed}", save_anndata=False)
    native = model.get_protein_noise_decomposition(n_draws=25, batch_size=512)["native_posterior"].dropna(axis=1)
    raw = adata.obsm["protein"].loc[:, native.columns]
    targets = [c for c in native.columns if c != HELD_OUT_ISO]
    row = {
        "seed": seed,
        "unstained_removal": 1 - native.loc[unstained, targets].to_numpy().sum() / raw.loc[unstained, targets].to_numpy().sum(),
        "undeclared_iso_removal": 1 - native.loc[~unstained, HELD_OUT_ISO].sum() / raw.loc[~unstained, HELD_OUT_ISO].sum(),
    }
    pd.DataFrame([row]).to_csv(RUNS / f"heldout-removal_s{seed}.tsv", sep="\t", index=False)


def score():
    """Pool the seeds and calibrate the native-count intervals on the unstained cells."""
    adata, _, _, unstained, _ = prepare(SEEDS[0])
    models = [hdprovi.HDProVI.load(RUNS / "models" / f"ho_mule_s{s}", adata=adata) for s in SEEDS]
    scvi.settings.seed = SEEDS[0]
    cells = np.flatnonzero(unstained)
    intervals = hdprovi.protein_native_intervals(models, adata, cells, n_draws=N_DRAWS, batch_size=256)
    calibrated = hdprovi.calibrate_protein_intervals(intervals, intervals["q0.5"].index)
    table = calibrated["proteins"].copy()
    table["raw_mean"] = adata.obsm["protein"].iloc[cells][table.index].mean()
    table["offset"] = calibrated["offset"]
    table.to_csv(RUNS / "heldout-protein-status.tsv", sep="\t")


if __name__ == "__main__":
    fit(int(sys.argv[2])) if sys.argv[1] == "fit" else score()
