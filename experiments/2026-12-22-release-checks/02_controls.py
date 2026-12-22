"""Purpose: three real-data controls with pass rules, on fresh default fits.

Run:     PYTHONPATH=src:benchmarks:experiments/figures python 02_controls.py SEED   (GPU, about 5 minutes)
Inputs:  Mulè and PDC101 data sets through experiments/figures/common/datasets.py
Outputs: runs/controls_s<SEED>.tsv  one row per control: value, limit, pass; exit code 1 if any fails
Rules: NOTES.md, section 2.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch
from common.datasets import load_dataset
from common.metrics import resolve_protein_col
from common.runners import _unstained_holdout_split

from hdprovi import HDProVI

SEED = int(sys.argv[1])
MIN_UNSTAINED_REMOVAL = 0.60
MAX_SORTED_DOUBLE = 0.02
DOUBLE_COUNTS = 3  # counts on both markers
CD4_T = "Tcm/Naive helper T cells"
OUT = Path(__file__).parent / "runs" / f"controls_s{SEED}.tsv"


def fit(adata, ambient, isotypes, **train):
    """Default model and schedule."""
    keys = {"protein_expression_obsm_key": "protein", "sample_key": "sample"}
    if adata.obs["batch"].nunique() > 1:
        keys["batch_key"] = "batch"
    if "counts" in adata.layers:
        keys["layer"] = "counts"
    HDProVI.setup_anndata(adata, **keys)
    scvi.settings.seed = SEED
    torch.cuda.manual_seed_all(SEED)
    model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
    model.train(enable_progress_bar=False, **train)
    return model


def main():
    """Fit, measure and compare with the limits."""
    rows = []

    # Unstained cells: hidden among the stained donors of their batch and never trained on
    adata, ambient, isotypes, _ = load_dataset("mule")
    adata = adata.copy()
    unstained = (adata.obs["sample"].astype(str) == "unstained").to_numpy()
    split = _unstained_holdout_split(adata, SEED)
    labels, batch = adata.obs["sample"].astype(str).to_numpy().copy(), adata.obs["batch"].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)
    for b in np.unique(batch[unstained]):
        hidden = np.flatnonzero(unstained & (batch == b))
        labels[hidden] = rng.choice(np.unique(labels[~unstained & (batch == b)]), size=hidden.size)
    adata.obs["sample"] = pd.Categorical(labels)
    model = fit(adata, ambient, isotypes, external_indexing=split)
    native = model.get_protein_noise_decomposition(n_draws=25, batch_size=512)["native_posterior"].dropna(axis=1)
    raw = adata.obsm["protein"].loc[:, native.columns]
    removal = 1 - native[unstained].to_numpy().sum() / raw[unstained].to_numpy().sum()
    rows.append(("unstained counts removed", removal, f">= {MIN_UNSTAINED_REMOVAL}", removal >= MIN_UNSTAINED_REMOVAL))

    # Sex genes, on the same fit
    sex = adata.obs.loc[~unstained, ["sample", "sex"]].drop_duplicates().set_index("sample")["sex"].astype(str)
    cells = np.flatnonzero(~unstained & (adata.obs["celltypist"] == CD4_T).to_numpy())
    rna = model.differential_expression(
        adata, group1=sex.index[sex == "F"].tolist(), group2=sex.index[sex == "M"].tolist(), indices=cells
    )["rna"]
    for gene, sign in {"XIST": 1, "RPS4Y1": -1, "DDX3Y": -1}.items():
        lfc = float(rna.loc[gene, "lfc_mean"])
        rows.append((f"{gene}, log2 F/M", lfc, "right sign and called", sign * lfc > 0 and bool(rna.loc[gene, "is_de_fdr"])))
    rows.append(("genes called for sex", int(rna["is_de_fdr"].sum()), "reported only", True))

    # Sorted T cells: CD4 and CD8 were separated by flow cytometry
    adata, ambient, isotypes, _ = load_dataset("pdc101")
    adata = adata.copy()
    model = fit(adata, ambient, isotypes)
    native = model.get_protein_noise_decomposition(n_draws=25, batch_size=512)["native_posterior"]
    pair = [resolve_protein_col(native.columns, stem) for stem in ("CD4", "CD8")]
    if None in pair:
        raise KeyError(f"CD4 or CD8 is absent from the panel: {pair}")
    t_cells = adata.obs["lineage"].astype(str).isin(["CD4 T", "CD8 T"]).to_numpy()
    double = native.loc[t_cells, pair] >= DOUBLE_COUNTS
    share = float(double.all(axis=1).mean())
    rows.append((f"sorted T cells double positive (n={t_cells.sum()})", share, f"<= {MAX_SORTED_DOUBLE}",
                 share <= MAX_SORTED_DOUBLE))

    table = pd.DataFrame(rows, columns=["control", "value", "limit", "pass"])
    table.to_csv(OUT, sep="\t", index=False)
    print(table.to_string(index=False))
    sys.exit(0 if table["pass"].all() else 1)


if __name__ == "__main__":
    main()
