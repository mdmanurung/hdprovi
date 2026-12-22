"""Purpose: score three training schedules on one small simulated cohort.

Run:     PYTHONPATH=src:benchmarks python 01_fit-schedules.py TASK   (TASK 0-23: size x data seed x training seed)
Inputs:  benchmarks/simulate.py  simulator with planted native, ambient and nonspecific counts
Outputs: runs/task<TASK>.tsv     one row per schedule: recovery of real effects, false calls, native error
Rules and endpoints: NOTES.md.
"""

import itertools
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch
from simulate import simulate_citeseq_v3

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

CELLS_PER_DONOR = [30, 60, 125, 250]  # 16 donors: 480, 960, 2,000 and 4,000 cells
DATA_SEEDS = [301, 302]
TRAIN_SEEDS = [20261107, 20261108, 20261109]
STEPS_TARGET = 3000  # optimiser steps of the smallest benchmark data set (5,527 cells, 150 epochs)
BATCH = 256  # package default
TASK = int(sys.argv[1])
MAX_EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else None  # smoke test only
OUT = Path(__file__).parent / "runs" / f"task{TASK:02d}.tsv"


def schedules(n_cells):
    """train() arguments per schedule."""
    per_epoch = math.ceil(n_cells * 0.9 / BATCH)
    long = math.ceil(STEPS_TARGET / per_epoch)
    return {
        "A": {"max_epochs": 150, "n_epochs_kl_warmup": 100},
        "B": {"max_epochs": 400, "n_steps_kl_warmup": int(0.75 * n_cells)},
        "S": {"max_epochs": long, "n_epochs_kl_warmup": 2 * long // 3},
    }


def true_lfc(rates, donors, group1, group2):
    """log2 ratio of donor-mean native rates, averaged over donors as the model's test does."""
    means = rates.groupby(donors, observed=True).mean()
    return np.log2(means.loc[group1].mean() / means.loc[group2].mean())


def main():
    """Simulate one cohort, then fit and score every schedule."""
    torch.set_num_threads(1)
    per_donor, data_seed, seed = list(itertools.product(CELLS_PER_DONOR, DATA_SEEDS, TRAIN_SEEDS))[TASK]
    adata, truth, empties = simulate_citeseq_v3(
        seed=data_seed, cells_per_donor=per_donor, crossed=True, stim_ambient_fold=4.0, rna_batch_sd=0.15,
        adt_batch_sd=0.15,
    )
    ambient = estimate_adt_ambient(
        empties["raw_counts"], empties["raw_barcodes"], adata.obs_names, empties["feature_names"],
        empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")

    # Donor groups: upper and lower half of the planted levels within each condition
    graded, kind = truth["graded_targets"], truth["graded_cell_type"]
    level = truth["donor_log2_effect"][graded[0]]
    condition = adata.obs.drop_duplicates("donor").set_index("donor")["condition"].astype(str)
    high = [d for c in condition.unique() for d in level[condition[condition == c].index].nlargest(4).index]
    low = [d for d in condition.index if d not in high]
    stim = condition.index[condition == condition[level.index[-1]]].tolist()
    ctrl = [d for d in condition.index if d not in stim]
    in_kind = (adata.obs["cell_type"] == kind).to_numpy()
    expected = true_lfc(truth["native"].loc[in_kind, graded], adata.obs.loc[in_kind, "donor"], high, low)

    rows = []
    for name, train in schedules(adata.n_obs).items():
        if MAX_EPOCHS:
            train = {"max_epochs": MAX_EPOCHS}
        scvi.settings.seed = seed
        start = time.perf_counter()
        model = HDProVI(adata, sample_key="donor", ambient_profile=ambient, isotype_names=truth["isotypes"])
        model.train(accelerator="cpu", enable_progress_bar=False, **train)
        seconds = time.perf_counter() - start
        test = {"cell_type_key": "cell_type", "exclude_switched_off": False}
        real = model.differential_expression(adata, group1=high, group2=low, cell_type=kind, **test)["protein"]
        null = model.differential_expression(adata, group1=stim, group2=ctrl, cell_type="ct0", **test)["protein"]
        native = model.get_protein_noise_decomposition(n_draws=10)["native_posterior"]
        rows.append({
            "schedule": name, "cells": adata.n_obs, "data_seed": data_seed, "seed": seed,
            "epochs": len(model.history["elbo_train"]), "seconds": seconds,
            "recovery": float(real.loc[graded, "lfc_mean"].mean() / expected.mean()),
            "graded_called": float(real.loc[graded, "is_de_fdr"].mean()),
            "false_call_share": float(null["is_de_fdr"].mean()), "null_lfc": float(null["lfc_mean"].mean()),
            "absent_native": float(native[truth["absent_targets"]].to_numpy().mean()),
            "absent_ambient_true": float(truth["ambient"][truth["absent_targets"]].to_numpy().mean()),
        })
    pd.DataFrame(rows).to_csv(OUT, sep="\t", index=False)


if __name__ == "__main__":
    main()
