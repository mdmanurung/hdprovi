"""Purpose: does differential_abundance_test keep its error rate when groups differ in cells per sample?

Run:     PYTHONPATH=src:. python experiments/2026-12-22-abundance-null/01_null-cells.py CELLS_A CELLS_B N_SIM
Inputs:  none; samples are simulated, 8 against 8, with no group difference
Outputs: null_<CELLS_A>_<CELLS_B>.tsv  one row per simulation and cell type: p-value and statistic
"""

import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from hdprovi.model._cohort import differential_abundance_test
from tests.test_da_density_estimator import StubModel

CELLS_A, CELLS_B, N_SIM = (int(a) for a in sys.argv[1:4])
SEED = 20261107
SAMPLES = [f"{g}{i}" for g in "ab" for i in range(8)]
CENTRES = np.array([0.0, 3.0, 6.0])  # three cell types along the first latent axis
CONCENTRATION = 30.0  # Dirichlet total; donors differ in composition but groups do not


def simulate(rng):
    """One cohort: latent u, sample label and cell type of every cell."""
    latent, names, types = [], [], []
    for sample in SAMPLES:
        n = CELLS_A if sample[0] == "a" else CELLS_B
        kind = rng.choice(3, size=n, p=rng.dirichlet(np.full(3, CONCENTRATION / 3)))
        x = rng.normal(size=(n, 8))
        x[:, 0] += CENTRES[kind]
        latent.append(x)
        names += [sample] * n
        types += [f"type{t}" for t in kind]
    obs = pd.DataFrame({"sample": names, "group": [s[0] for s in names], "type": types})
    obs.index = obs.index.astype(str)
    return np.vstack(latent), obs


def main():
    """Test every simulated cohort and keep the p-values."""
    torch.set_num_threads(1)
    warnings.filterwarnings("ignore", category=UserWarning)
    rows = []
    for sim in range(N_SIM):
        u, obs = simulate(np.random.default_rng([SEED, sim]))
        adata = ad.AnnData(np.zeros((len(obs), 1), dtype=np.float32), obs=obs)
        table = differential_abundance_test(
            StubModel(u, obs["sample"]), adata=adata, sample_key="sample", group_key="group", cell_type_key="type",
            validated_sample_order=SAMPLES, k=30, n_permutations=199, max_exact=1, random_state=sim,
        )
        rows.append(table[["statistic", "pvalue"]].assign(sim=sim).reset_index())
    out = Path(__file__).parent / f"null_{CELLS_A}_{CELLS_B}.tsv"
    pd.concat(rows).to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    main()
