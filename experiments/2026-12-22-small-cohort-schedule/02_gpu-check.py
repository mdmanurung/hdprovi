"""Purpose: check the default model on a GPU: one default fit, and CPU against GPU inference of one model.

Run:     PYTHONPATH=src:. python 02_gpu-check.py
Inputs:  tests/_simulate_adt.py  small simulated cohort
Outputs: gpu_check.tsv           largest relative difference per output, CPU against GPU
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

SEED = 20261107


def main():
    """Fit on the GPU with default arguments, reload on both devices and compare."""
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU visible")
    adata, _, empties = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"], empties["raw_barcodes"], adata.obs_names, empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = SEED
    model = HDProVI(adata, sample_key="donor", ambient_profile=profile, isotype_names=ISOTYPES)
    model.train(enable_progress_bar=False)
    print("fit on", model.device, torch.cuda.get_device_name(), "epochs", len(model.history["elbo_train"]))
    with tempfile.TemporaryDirectory() as folder:
        model.save(folder, overwrite=True)
        pair = [HDProVI.load(folder, adata=adata, accelerator=a) for a in ("cpu", "gpu")]
    rows = []
    for name, call in {"u": lambda m: m.get_latent_representation(),
                       "z": lambda m: m.get_latent_representation(give_z=True)}.items():
        cpu, gpu = (np.asarray(call(m)) for m in pair)
        rows.append({"output": name, "max_abs_diff": np.abs(cpu - gpu).max(), "scale": np.abs(cpu).max()})
    # protein parts use random draws, so compare averages over many
    parts = [m.get_protein_noise_decomposition(n_draws=100) for m in pair]
    for name in ("native", "native_posterior", "ambient", "nonspecific"):
        cpu, gpu = (p[name].mean(axis=0).to_numpy() for p in parts)
        rows.append({"output": name, "max_abs_diff": np.abs(cpu - gpu).max(), "scale": np.abs(cpu).max()})
    table = pd.DataFrame(rows).assign(relative=lambda d: d["max_abs_diff"] / d["scale"])
    table.to_csv(Path(__file__).parent / "gpu_check.tsv", sep="\t", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
