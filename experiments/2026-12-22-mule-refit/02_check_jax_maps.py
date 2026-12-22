"""Purpose: count memory mappings after each scIB call, with and without clearing JAX's compiled code.

Run: 02_check_jax_maps.py keep|clear
Inputs: none (random data)
Outputs: printed counts only
"""

import sys
from pathlib import Path

import anndata as ad
import jax
import numpy as np
import pandas as pd
from fig3_hierarchical_latents.run_fig3 import _scib_scores


def n_maps() -> int:
    """Count the memory maps of this process."""
    return len(Path("/proc/self/maps").read_text().splitlines())


rng = np.random.default_rng(20261107)
print("start", n_maps(), flush=True)
for i in range(6):
    # a new shape each call, as the real data sets and subsets differ
    n = 900 + 40 * i
    obs = pd.DataFrame(
        {
            "b": pd.Categorical(rng.integers(0, 3, n).astype(str)),
            "l": pd.Categorical(rng.integers(0, 5, n).astype(str)),
        },
        index=[str(k) for k in range(n)],
    )
    adata = ad.AnnData(np.zeros((n, 2), dtype="float32"), obs=obs)
    adata.obsm["X_pca"] = rng.normal(size=(n, 10)).astype("float32")
    emb = {"e": rng.normal(size=(n, 10)).astype("float32")}
    _scib_scores(adata, emb, "b", "l")
    before = n_maps()
    if sys.argv[1] == "clear":
        jax.clear_caches()
    print("call", i, before, n_maps(), flush=True)
