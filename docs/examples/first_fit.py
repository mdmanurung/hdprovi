"""First fit on one public 10x data set: 5k PBMC with TotalSeq-B antibodies (raw and filtered matrices).

Run: python first_fit.py FOLDER [EPOCHS]   (FOLDER holds the two 10x HDF5 files named below)
"""

import sys

import scanpy as sc

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

DIR = sys.argv[1]  # folder with the two 10x files below
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
stem = "5k_pbmc_protein_v3_nextgem"
filtered = sc.read_10x_h5(f"{DIR}/{stem}_filtered_feature_bc_matrix.h5", gex_only=False)
raw = sc.read_10x_h5(f"{DIR}/{stem}_raw_feature_bc_matrix.h5", gex_only=False)
for a in (filtered, raw):
    a.var_names_make_unique()
is_adt = (filtered.var["feature_types"] == "Antibody Capture").to_numpy()
adt_names = filtered.var_names[is_adt].tolist()
isotypes = [name for name in adt_names if "control" in name]

profile = estimate_adt_ambient(
    raw.X, raw.obs_names.to_numpy(), filtered.obs_names.to_numpy(), raw.var_names.tolist(), adt_features=adt_names
)
adata = filtered[:, ~is_adt].copy()
adata.layers["counts"] = adata.X.copy()
adata.obsm["protein"] = filtered[:, is_adt].to_df()
# RNA-positive cells for the marker check at the end, taken before genes are subset
rna_positive = {gene: (adata[:, gene].X > 0).toarray().ravel() for gene in ("CD3E", "MS4A1")}
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", layer="counts", subset=True)
adata.obs["sample"] = "pbmc_5k"
adata.obs["batch"] = "pbmc_5k"

HDProVI.setup_anndata(
    adata, layer="counts", protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch"
)
model = HDProVI(
    adata, sample_key="sample", protein_noise_model="ambient_isotype", ambient_profile=profile, isotype_names=isotypes
)
model.train(max_epochs=EPOCHS, accelerator="cpu")
native = model.get_protein_noise_decomposition(n_samples=10)["native"]  # denoised protein counts, cells x proteins

# Marker check: native CD3 should be higher in cells with CD3E RNA, and native CD19 in cells with MS4A1 RNA.
for protein, gene in (("CD3_TotalSeqB", "CD3E"), ("CD19_TotalSeqB", "MS4A1")):
    positive = rna_positive[gene]
    print(
        protein,
        "median native count, RNA-positive:",
        native.loc[positive, protein].median(),
        "RNA-negative:",
        native.loc[~positive, protein].median(),
    )
