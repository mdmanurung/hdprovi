"""prepare_holdout.py

Purpose: build the held-out set GSE328561 of benchmarks/frozen.yaml (data.holdout) with the rules of
         public_citeseq_20261125/scripts/01_prepare.py and 02_ambient.py: Cell Ranger filtered cells, CellTypist
         Immune_All_Low with majority voting, 4000 seurat_v3 HVGs by batch, pooled and per-capture ambient ADT profiles.
         It computes no protein summary, denoising or score beyond the ambient estimation.
         Two stages, because CellTypist and hdprovi live in different environments.
         The captures use two Cell Ranger feature lists (38606 and 36601 genes, two antibody naming styles), so genes
         are joined on Ensembl id and antibodies on their barcode sequence, never on names or positions.
Run:     <scvi-test>/bin/python -I -B benchmarks/prepare_holdout.py cells                          (CPU job)
         PYTHONPATH=<mrtotalvi_pkg/db18ad6>/src <mrtotalvi .venv>/bin/python benchmarks/prepare_holdout.py ambient
Inputs:  <work>/holdout_gse328561/extracted/GSM*_<capture>_{filtered,raw}_feature_bc_matrix.h5   [GSE328561_RAW.tar]
         <work>/holdout_gse328561/download/GSE328561_feature_reference.csv.gz                    [GEO]
         benchmarks/metrics.py                                                                   ISOTYPES["holdout"]
Outputs: <work>/data/holdout/
           adata.h5ad              X = raw counts of the HVGs; var gene_ids; obs sample, batch (= capture), donor,
                                   celltypist; obsm["protein"] = raw ADT counts (<name>_ADT, <name>_control_ADT)
           captures.tsv            batch, donor, number of cells
           labels.tsv              batch, CellTypist majority-voting label, number of cells
           ambient_pooled.pkl      one AmbientProfile over all captures
           ambient_per_batch.pkl   dict capture -> AmbientProfile
"""

import pickle
import sys
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))  # python -I leaves the script folder off the path
from metrics import ISOTYPES  # noqa: E402

# Parameters -------------------------------------------------------------------
N_HVG = 4000  # frozen.yaml data.holdout
CELLTYPIST_MODEL = "Immune_All_Low.pkl"  # frozen.yaml data.holdout
SYMBOL_CAPTURE = "CP006_12m"  # gene symbols from the 36601-gene list, the older names the CellTypist model uses
WORK = HERE.parents[1] / "mrtotalvi_bench/bench_default_20261208"
EXTRACTED = WORK / "holdout_gse328561/extracted"
REFERENCE = WORK / "holdout_gse328561/download/GSE328561_feature_reference.csv.gz"
OUT = WORK / "data/holdout"
# capture name (CP003_12m) -> path of its filtered matrix; the raw matrix sits next to it
CAPTURES = {
    path.name.split("_", 1)[1].removesuffix("_filtered_feature_bc_matrix.h5"): path
    for path in sorted(EXTRACTED.glob("*_filtered_feature_bc_matrix.h5"))
}


def read_10x(path):
    """Droplets x features CSR, barcodes and a feature table (id, name, type) of one 10x h5."""
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        counts = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:]).T.tocsr()
        features = pd.DataFrame({k: m["features"][k][:].astype(str) for k in ["id", "name", "feature_type"]})
        return counts, m["barcodes"][:].astype(str), features


def antibody_table():
    """Feature reference with the benchmark's protein names, in reference order."""
    table = pd.read_csv(REFERENCE)
    table["name"] = table["name"].str.strip()  # one human(TCR) carries a trailing space
    # Names used by several antibodies (PTPRC, human(TCR)) get the reference feature id.
    name = table["name"].where(~table["name"].duplicated(keep=False), table["name"] + "_" + table["id"])
    control = name + "_control_ADT"
    table["protein"] = control.where(control.isin(ISOTYPES["holdout"]), name + "_ADT")
    if not set(ISOTYPES["holdout"]) <= set(table["protein"]):
        raise ValueError("isotypes of metrics.ISOTYPES['holdout'] are missing from the feature reference")
    return table


def antibody_columns(features, table):
    """Series protein name -> column of the antibody in this capture's matrix, in reference order."""
    adt = features[features["feature_type"] == "Antibody Capture"]
    # Feature ids are either the reference id (C18) or <name>_<barcode sequence>.
    sequence = adt["id"].map(table.set_index("id")["sequence"]).fillna(adt["id"].str.rsplit("_", n=1).str[-1])
    protein = sequence.map(table.set_index("sequence")["protein"]).fillna("unmatched")
    if sorted(protein) != sorted(table["protein"]):
        raise ValueError("antibodies of a capture do not match the feature reference one to one")
    return pd.Series(adt.index, index=protein)[table["protein"]]


def prepare_cells():
    """adata.h5ad and the counts tables (scvi-test environment)."""
    import celltypist

    if OUT.exists():
        raise ValueError(f"{OUT} exists; prepared data are never overwritten")
    table = antibody_table()

    # Read the filtered cells of each capture --------------------------------------------------
    rna, protein = {}, []
    for capture, path in CAPTURES.items():
        counts, barcodes, features = read_10x(path)
        cells = pd.Index(capture + "_" + barcodes)
        genes = features[features["feature_type"] == "Gene Expression"]
        columns = antibody_columns(features, table)
        obs = pd.DataFrame({"sample": capture, "batch": capture, "donor": capture.split("_")[0]}, index=cells)
        var = pd.DataFrame({"symbol": genes["name"].to_numpy()}, index=genes["id"].to_numpy())
        rna[capture] = ad.AnnData(X=counts[:, genes.index.to_numpy()].astype("float32"), obs=obs, var=var)
        values = counts[:, columns.to_numpy()].toarray().astype("float32")
        protein.append(pd.DataFrame(values, index=cells, columns=columns.index))

    # Join on Ensembl id, then name the genes by symbol ----------------------------------------
    adata = ad.concat(list(rna.values()), join="inner")
    for capture, one in rna.items():
        print(capture, f"genes outside the shared set: {one.n_vars - adata.n_vars} of {one.n_vars}", flush=True)
    adata.var["gene_ids"] = adata.var_names
    adata.var_names = rna[SYMBOL_CAPTURE].var.loc[adata.var_names, "symbol"].to_numpy()
    adata.var_names_make_unique()
    adata.obsm["protein"] = pd.concat(protein).loc[adata.obs_names]
    adata.layers["counts"] = adata.X.copy()

    # CellTypist on RNA only: log1p of counts per 10,000, as the model expects ------------------
    norm = adata.copy()
    sc.pp.normalize_total(norm, target_sum=1e4)
    sc.pp.log1p(norm)
    pred = celltypist.annotate(norm, model=CELLTYPIST_MODEL, majority_voting=True)
    adata.obs["celltypist"] = pred.predicted_labels["majority_voting"].astype(str).reindex(adata.obs_names).to_numpy()

    # HVGs on raw counts, batch-aware -----------------------------------------------------------
    sc.pp.highly_variable_genes(adata, n_top_genes=N_HVG, flavor="seurat_v3", batch_key="batch", layer="counts")
    adata = adata[:, adata.var["highly_variable"]].copy()
    adata.X = adata.layers["counts"].copy()
    del adata.layers["counts"]

    # Write -------------------------------------------------------------------------------------
    OUT.mkdir(parents=True)
    adata.write_h5ad(OUT / "adata.h5ad")
    per_capture = adata.obs.groupby(["batch", "donor"], observed=True).size().rename("n_cells")
    per_capture.to_csv(OUT / "captures.tsv", sep="\t")
    per_label = adata.obs.groupby(["batch", "celltypist"], observed=True).size().rename("n_cells")
    per_label.to_csv(OUT / "labels.tsv", sep="\t")
    print(adata, per_capture.to_string(), sep="\n", flush=True)


def prepare_ambient():
    """Ambient profiles per capture and pooled, at the package defaults (.venv, db18ad6 clone)."""
    from hdprovi.preprocessing import estimate_adt_ambient

    if (OUT / "ambient_pooled.pkl").exists():
        raise ValueError("ambient profiles exist; they are never overwritten")
    table = antibody_table()
    obs = ad.read_h5ad(OUT / "adata.h5ad").obs
    proteins = list(table["protein"])

    # One raw matrix per capture: all genes (by Ensembl id) plus the antibodies -----------------
    per_batch, raws = {}, []
    for capture, path in CAPTURES.items():
        counts, barcodes, features = read_10x(path.with_name(path.name.replace("_filtered_", "_raw_")))
        genes = features[features["feature_type"] == "Gene Expression"]
        columns = antibody_columns(features, table)
        counts = counts[:, np.concatenate([genes.index.to_numpy(), columns.to_numpy()])]
        names = pd.Index(list(genes["id"]) + proteins)
        droplets = capture + "_" + barcodes
        cells = obs.index[obs["batch"] == capture].to_numpy()
        per_batch[capture] = estimate_adt_ambient(counts, droplets, cells, list(names), adt_features=proteins)
        raws.append((counts, droplets, cells, names))
        print(capture, "cell-free droplets:", per_batch[capture].n_cell_free, flush=True)

    # Pooled: stack the raw matrices on the features they all share -----------------------------
    shared = raws[0][3]
    for *_, names in raws[1:]:
        shared = shared[shared.isin(names)]
    stacked = sp.vstack([counts[:, names.get_indexer(shared)] for counts, _, _, names in raws]).tocsr()
    droplets = np.concatenate([r[1] for r in raws])
    cells = np.concatenate([r[2] for r in raws])
    del raws
    pooled = estimate_adt_ambient(stacked, droplets, cells, list(shared), adt_features=proteins)
    print("pooled cell-free droplets:", pooled.n_cell_free, flush=True)

    # Write -------------------------------------------------------------------------------------
    (OUT / "ambient_per_batch.pkl").write_bytes(pickle.dumps(per_batch))
    (OUT / "ambient_pooled.pkl").write_bytes(pickle.dumps(pooled))


def main():
    """Run one stage and log the package versions."""
    {"cells": prepare_cells, "ambient": prepare_ambient}[sys.argv[1]]()
    # sc.logging.print_versions() fails in scvi-test on a dead editable install
    print({name: version(name) for name in ["anndata", "numpy", "pandas", "scanpy", "scipy"]})
    if sys.argv[1] == "cells":
        print("celltypist", version("celltypist"))


if __name__ == "__main__":
    main()
