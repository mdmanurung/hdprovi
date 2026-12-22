"""Purpose: does plain model.train() on the release code reproduce the stored benchmark fits?

Run:     PYTHONPATH=src:. python experiments/2026-12-22-default-schedule/03_benchmark-parity.py   (GPU)
Inputs:  <archive>/cache_v2/fits/hdprovi_ambient_isotype/<dataset>/s<SEED>/  stored matrices [run_fig2.py]
Outputs: benchmark_parity.tsv  per data set: correlation and total-count ratio of native_posterior, new vs stored
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch

from experiments.figures.common.datasets import load_dataset
from hdprovi import HDProVI

SEED = 20261107  # first benchmark seed
DATASETS = ["sim_realistic", "malt", "pdc101"]  # one simulation, one tumour, one sorted-cell set
STORED = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/cache_v2/fits/hdprovi_ambient_isotype")


def main():
    """Refit each data set with default arguments and compare."""
    rows = []
    for name in DATASETS:
        adata, ambient, isotypes, _ = load_dataset(name, data_seed=301)
        adata = adata.copy()
        scvi.settings.seed = SEED
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        setup = {"protein_expression_obsm_key": "protein", "sample_key": "sample"}
        if adata.obs["batch"].nunique() > 1:
            setup["batch_key"] = "batch"
        if "counts" in adata.layers:
            setup["layer"] = "counts"
        HDProVI.setup_anndata(adata, **setup)
        model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
        model.train(enable_progress_bar=False)
        scvi.settings.seed = SEED
        new = model.get_protein_noise_decomposition(n_draws=25, batch_size=512)["native_posterior"]
        folder = STORED / name / f"s{SEED}"
        old = pd.read_parquet(folder / "native_posterior.parquet").loc[new.index, new.columns]
        a, b = np.log1p(new.to_numpy().ravel()), np.log1p(old.to_numpy().ravel())
        ok = np.isfinite(a) & np.isfinite(b)
        rows.append({
            "dataset": name, "cells": adata.n_obs, "epochs_new": len(model.history["elbo_train"]),
            "epochs_stored": json.loads((folder / "fit_info.json").read_text())["epochs"],
            "pearson_log1p": np.corrcoef(a[ok], b[ok])[0, 1],
            "total_ratio": np.nansum(new.to_numpy()) / np.nansum(old.to_numpy()),
        })
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(Path(__file__).parent / "benchmark_parity.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
