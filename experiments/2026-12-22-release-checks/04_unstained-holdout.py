"""Purpose: counts removed from unstained Mulè cells when they are held out of training or trained on.

Run:     PYTHONPATH=src:benchmarks:experiments/figures python 04_unstained-holdout.py SEED held_out|trained_on
Inputs:  Mulè data set through experiments/figures/common/datasets.py
Outputs: runs/unstained_<ARM>_s<SEED>.tsv           one row: share removed in total, median cell, latent distance
         runs/unstained-proteins_<ARM>_s<SEED>.tsv  raw and native sums per protein
Rules: NOTES.md, section 4.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch
from common.datasets import load_dataset
from common.runners import _unstained_holdout_split

from hdprovi import HDProVI

SEED, ARM = int(sys.argv[1]), sys.argv[2]
RUNS = Path(__file__).parent / "runs"


def main():
    """Fit one arm and score the unstained cells."""
    if ARM not in ("held_out", "trained_on"):
        raise ValueError(f"Unknown arm {ARM!r}")
    adata, ambient, isotypes, _ = load_dataset("mule")
    adata = adata.copy()
    unstained = (adata.obs["sample"].astype(str) == "unstained").to_numpy()

    # The split needs the true labels, so it comes before the relabelling
    split = _unstained_holdout_split(adata, SEED) if ARM == "held_out" else None

    # Hide the label: a random stained donor of the same batch, as in the benchmark
    labels, batch = adata.obs["sample"].astype(str).to_numpy().copy(), adata.obs["batch"].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    for b in np.unique(batch[unstained]):
        hidden = np.flatnonzero(unstained & (batch == b))
        labels[hidden] = rng.choice(np.unique(labels[~unstained & (batch == b)]), size=hidden.size)
    adata.obs["sample"] = pd.Categorical(labels)

    # Default model and schedule
    scvi.settings.seed = SEED
    torch.cuda.manual_seed_all(SEED)
    keys = {"layer": "counts"} if "counts" in adata.layers else {}
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch", **keys)
    model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
    model.train(enable_progress_bar=False, external_indexing=split)
    trained = np.zeros(adata.n_obs, dtype=bool)
    trained[model.train_indices] = True

    # Score
    native = model.get_protein_noise_decomposition(n_draws=25, batch_size=512)["native_posterior"].dropna(axis=1)
    raw = adata.obsm["protein"].loc[:, native.columns]
    cell = 1 - native[unstained].sum(axis=1) / raw[unstained].sum(axis=1)
    u = model.get_latent_representation()
    near = np.linalg.norm(u[unstained][:, None] - u[~unstained][:5000][None], axis=2).min(axis=1)
    row = {
        "seed": SEED,
        "arm": ARM,
        "n_unstained": int(unstained.sum()),
        "n_unstained_trained": int((trained & unstained).sum()),
        "epochs": len(model.history["elbo_train"]),
        "removed_total": 1 - native[unstained].to_numpy().sum() / raw[unstained].to_numpy().sum(),
        "removed_median_cell": float(cell.median()),
        "removed_stained": 1 - native[~unstained].to_numpy().sum() / raw[~unstained].to_numpy().sum(),
        "median_u_distance_to_stained": float(np.median(near)),
    }
    pd.DataFrame([row]).to_csv(RUNS / f"unstained_{ARM}_s{SEED}.tsv", sep="\t", index=False)
    proteins = pd.DataFrame({"raw": raw[unstained].sum(), "native": native[unstained].sum()}).rename_axis("protein")
    proteins.to_csv(RUNS / f"unstained-proteins_{ARM}_s{SEED}.tsv", sep="\t")


if __name__ == "__main__":
    main()
