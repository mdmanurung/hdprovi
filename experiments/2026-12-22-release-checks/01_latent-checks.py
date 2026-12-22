"""Purpose: can the donor be predicted from u without a donor effect, and is the width of u honest?

Run:     PYTHONPATH=src:benchmarks python 01_latent-checks.py TASK   (TASK 0-5: training seed x encoder mode)
Inputs:  benchmarks/simulate.py  simulator; donor effects are switched off here
Outputs: runs/latent<TASK>.tsv   one row: donor accuracy from u and z, SD of the standardised differences
Rules: NOTES.md, section 1.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import simulate
import torch

from hdprovi import HDProVI
from hdprovi.diagnostics._latent import _cv_balanced_accuracy
from hdprovi.preprocessing import estimate_adt_ambient

SEEDS = [20261107, 20261108, 20261109]
MODES = ["sample_conditioned", "sample_blind"]
DATA_SEED = 301
TASK = int(sys.argv[1])
MAX_EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else None  # smoke test only


def simulate_null(count_seed):
    """The same cells and rates every time; only the count noise follows count_seed."""
    own = np.random.default_rng(count_seed)
    simulate._nb = lambda rng, mu, theta: own.poisson(own.gamma(theta, mu / theta))
    simulate.RNA_PROGRAM_LEVELS = (0.0, 0.0, 0.0, 0.0)
    return simulate.simulate_citeseq_v3(
        seed=DATA_SEED, donor_log2_max=0.0, crossed=True, rna_batch_sd=0.15, adt_batch_sd=0.15
    )


def posterior(model, adata):
    """Posterior mean and variance of u in every cell."""
    model.module.eval()
    means, variances = [], []
    with torch.inference_mode():
        for tensors in model._make_data_loader(adata=adata, batch_size=512):
            out = model.module.inference(**model.module._get_inference_input(tensors))
            means.append(out["qu"].loc.cpu())
            variances.append(out["qu"].scale.cpu() ** 2)
    return torch.cat(means).numpy(), torch.cat(variances).numpy()


def main():
    """Fit on one set of counts, then compare with a second set from the same rates."""
    torch.set_num_threads(1)
    seed, mode = list(itertools.product(SEEDS, MODES))[TASK]
    adata, truth, empties = simulate_null(1)
    twin, twin_truth, _ = simulate_null(2)
    if not np.allclose(truth["native"], twin_truth["native"]):
        raise ValueError("the two data sets do not share their latent rates")
    ambient = estimate_adt_ambient(
        empties["raw_counts"], empties["raw_barcodes"], adata.obs_names, empties["feature_names"],
        empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = seed
    model = HDProVI(
        adata, sample_key="donor", ambient_profile=ambient, isotype_names=truth["isotypes"], u_encoder_mode=mode
    )
    model.train(max_epochs=MAX_EPOCHS, accelerator="cpu", enable_progress_bar=False)
    donor = adata.obs["donor"].cat.codes.to_numpy()
    u, z = model.get_latent_representation(), model.get_latent_representation(give_z=True)

    mean1, var1 = posterior(model, adata)
    mean2, var2 = posterior(model, model._validate_anndata(twin))
    standardised = (mean1 - mean2) / np.sqrt(var1 + var2)
    pd.DataFrame([{
        "seed": seed, "u_encoder_mode": mode, "donor_acc_u": _cv_balanced_accuracy(u, donor),
        "donor_acc_z": _cv_balanced_accuracy(z, donor), "chance": 1 / len(np.unique(donor)),
        "sd_standardised_u": standardised.std(), "coverage95_u": (np.abs(standardised) <= 1.96).mean(),
        "sd_worst_dim_u": standardised.std(axis=0).max(),
    }]).to_csv(Path(__file__).parent / "runs" / f"latent{TASK}.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
