"""Purpose: time and memory of training and the main getters at one size.

Run:     PYTHONPATH=src:benchmarks:experiments/figures python 03_resources.py CELLS REPEAT   (GPU, one process per run)
Inputs:  Mulè stained cells through experiments/figures/common/datasets.py
Outputs: runs/resources_<CELLS>_<REPEAT>.tsv  seconds per step, peak GPU and host memory
"""

import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch
from common.datasets import load_dataset

from hdprovi import HDProVI

CELLS, REPEAT = int(sys.argv[1]), int(sys.argv[2])
SEED = 20261107 + REPEAT


def main():
    """Time each step once in this process."""
    adata, ambient, isotypes, _ = load_dataset("mule")
    stained = np.flatnonzero((adata.obs["sample"].astype(str) != "unstained").to_numpy())
    rng = np.random.default_rng(SEED)
    adata = adata[rng.choice(stained, size=CELLS, replace=len(stained) < CELLS)].copy()
    adata.obs_names_make_unique()
    adata.obs["sample"] = adata.obs["sample"].astype(str).astype("category")
    loaded_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
    scvi.settings.seed = SEED
    model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
    donors = model.sample_order
    steps = {
        "train": lambda: model.train(enable_progress_bar=False),
        "latent": lambda: model.get_latent_representation(),
        "decomposition": lambda: model.get_protein_noise_decomposition(),
        "diagnostics": lambda: model.run_diagnostics(adata),
        "divergence": lambda: model.get_sample_divergence(adata),
        "de": lambda: model.differential_expression(adata, group1=donors[:10], group2=donors[10:20]),
    }
    rows = []
    for name, call in steps.items():
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        rows.append({
            "cells": CELLS, "repeat": REPEAT, "step": name, "seconds": time.perf_counter() - start,
            "gpu_gib": torch.cuda.max_memory_allocated() / 2**30, "loaded_host_gib": loaded_gib,
            "peak_host_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            "gpu": torch.cuda.get_device_name(),
        })
    pd.DataFrame(rows).to_csv(
        Path(__file__).parent / "runs" / f"resources_{CELLS}_{REPEAT}.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    main()
