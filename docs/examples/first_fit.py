"""Purpose: fit HDProVI on one public CITE-seq sample and check two denoised proteins.

Run:     python first_fit.py DATA_DIR [EPOCHS]
Inputs:  both in DATA_DIR, from the 10x Genomics datasets page
  5k_pbmc_protein_v3_nextgem_filtered_feature_bc_matrix.h5  cells
  5k_pbmc_protein_v3_nextgem_raw_feature_bc_matrix.h5       all droplets
Outputs: two printed lines, one for CD3 and one for CD19
"""

import sys

import scanpy as sc
import scvi

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

DATA_DIR = sys.argv[1]
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 150  # the package default; about 10 minutes on one CPU thread
SEED = 20261107  # any fixed value; medians change by a third between seeds
PREFIX = "5k_pbmc_protein_v3_nextgem"
N_GENES = 2000  # variable genes the model fits
# each protein, and a gene whose RNA marks the same cells
MARKERS = {"CD3_TotalSeqB": "CD3E", "CD19_TotalSeqB": "MS4A1"}


def main():
    """Load, fit and check."""
    scvi.settings.seed = SEED
    # Load ---------------------------------------------------------------------
    # filtered holds the cells; raw also holds the empty droplets
    filtered = sc.read_10x_h5(f"{DATA_DIR}/{PREFIX}_filtered_feature_bc_matrix.h5", gex_only=False)
    raw = sc.read_10x_h5(f"{DATA_DIR}/{PREFIX}_raw_feature_bc_matrix.h5", gex_only=False)
    filtered.var_names_make_unique()
    raw.var_names_make_unique()

    # split the features into RNA and protein
    is_protein = (filtered.var["feature_types"] == "Antibody Capture").to_numpy()
    proteins = filtered.var_names[is_protein].tolist()
    isotypes = [name for name in proteins if "control" in name]

    # Ambient profile ----------------------------------------------------------
    # what each antibody reads in droplets without a cell
    ambient = estimate_adt_ambient(
        raw.X,
        raw_barcodes=raw.obs_names.to_numpy(),
        cell_barcodes=filtered.obs_names.to_numpy(),
        feature_names=raw.var_names.tolist(),
        adt_features=proteins,
    )

    # Prepare AnnData ----------------------------------------------------------
    # RNA counts in a layer, protein counts in obsm
    adata = filtered[:, ~is_protein].copy()
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["protein"] = filtered[:, is_protein].to_df()
    adata.obs["sample"] = "pbmc_5k"  # one donor here; use your donor column
    adata.obs["batch"] = "pbmc_5k"

    # note which cells express each marker gene before most genes are dropped
    has_rna = {gene: adata[:, gene].X.toarray().ravel() > 0 for gene in MARKERS.values()}
    sc.pp.highly_variable_genes(adata, n_top_genes=N_GENES, flavor="seurat_v3", layer="counts", subset=True)

    # Fit ----------------------------------------------------------------------
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    # the default protein model needs the ambient profile and the isotype names
    model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
    model.train(max_epochs=EPOCHS, accelerator="cpu")

    # Check --------------------------------------------------------------------
    # native_posterior: exact Bayes denoised protein counts, cells x proteins
    native = model.get_protein_noise_decomposition(n_draws=10)["native_posterior"]

    # each protein should be high only in cells that have its marker RNA
    for protein, gene in MARKERS.items():
        positive = native.loc[has_rna[gene], protein].median()
        negative = native.loc[~has_rna[gene], protein].median()
        print(f"{protein} median native count, RNA-positive: {positive:.1f} RNA-negative: {negative:.1f}")


if __name__ == "__main__":
    main()
