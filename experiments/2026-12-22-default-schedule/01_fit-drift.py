"""Purpose: does ambient leak into native protein under the 2.0 default schedule (150 epochs, warm-up 100)?

Run:     PYTHONPATH=src:. python experiments/2026-12-22-default-schedule/01_fit-drift.py SEED EPOCHS BATCH [WARMUP_STEPS]
Inputs:  tests/conftest.py  8-donor synthetic cohort (480 cells) with planted native and ambient counts
Outputs: runs/drift_e<EPOCHS>_b<BATCH>[_w<STEPS>]_s<SEED>.tsv  one row per protein: fitted and true parts, DE result
All model settings are the package defaults; only seed, epochs and batch size vary.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
import torch

from hdprovi import HDProVI, estimate_adt_ambient_per_sample
from tests.conftest import _build_multidonor_citeseq

SEED, EPOCHS, BATCH = (int(a) for a in sys.argv[1:4])
WARMUP_STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else None  # 360 = 0.75 x cells, the rule before 2.0
TAG = f"_w{WARMUP_STEPS}" if WARMUP_STEPS else ""
OUT = Path(__file__).parent / "runs" / f"drift_e{EPOCHS}_b{BATCH}{TAG}_s{SEED}.tsv"
PROTEINS = ["P_0", "P_1", "P_2", "P_3", "P_7"]  # P_2 and P_3 differ between groups in ambient only


def main():
    """Fit the default model and compare its protein parts with the planted ones."""
    torch.set_num_threads(1)
    scvi.settings.seed = SEED
    fx = _build_multidonor_citeseq(seed=42)
    adata = fx["adata"].copy()
    ambient = estimate_adt_ambient_per_sample(
        {s: fx["lanes"][s] for s in sorted(fx["lanes"])},
        adt_features=fx["adt_features"],
        index_key="sample",
        method="umi_window",
    )
    HDProVI.setup_anndata(
        adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
    )
    model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=fx["isotype_names"])
    model.train(max_epochs=EPOCHS, batch_size=BATCH, accelerator="cpu", n_steps_kl_warmup=WARMUP_STEPS,
                enable_progress_bar=False)

    # DE between groups in T cells, as in tests/test_ambient_burden_drift.py
    de = model.differential_expression(
        adata, group1="treated", group2="control", group_key="condition", cell_type_key="cell_type",
        cell_type="T_cell", n_bootstrap=400, delta=0.5, protein_pseudocount=1.0, switched_off_proteins=["P_8"],
    )["protein"]
    parts = model.get_protein_noise_decomposition(adata, n_draws=25)
    treated_t = ((adata.obs["cell_type"] == "T_cell") & (adata.obs["condition"] == "treated")).to_numpy()
    rows = []
    for name in PROTEINS:
        j = fx["adt_features"].index(name)
        row = {"seed": SEED, "epochs": EPOCHS, "batch_size": BATCH, "warmup_steps": WARMUP_STEPS, "protein": name}
        for part in ("native", "ambient", "nonspecific"):
            row[f"{part}_fit"] = float(parts[part].loc[treated_t, name].mean())
            row[f"{part}_true"] = float(np.asarray(fx["truth"][part])[treated_t, j].mean())
        row |= {"lfc": float(de.loc[name, "lfc_mean"]), "called": bool(de.loc[name, "is_de_fdr"])}
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT, sep="\t", index=False)


if __name__ == "__main__":
    main()
