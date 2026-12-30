# Quickstart

HDProVI models CITE-seq RNA and protein counts jointly in a two-level sample-aware latent space combining the totalVI likelihood {cite:p}`Gayoso_2021` with the MrVI sample hierarchy {cite:p}`Boyeau_2025`:

- **`u`** is the cell state with donor differences reduced. Use it for UMAPs, clustering, and reference mapping. It can still carry some donor information ([scope](scope.md)).
- **`z = z_base(u) + eps(u, sample)`** adds a sample-specific residual. Use it for donor-level comparisons and counterfactual decoding.

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

The encoder reads RNA counts, protein counts (masked by `M_{s,p}` for partial panels/`MuData` and trained with 15% modality dropout), and the sample label to produce `u`. An attention block over `u` and a learned sample embedding gives the residual `eps`. The totalVI decoder reads `z`, batch, and library size. The default protein model is `ambient_isotype`, returning conjugate Gamma-Poisson `native_posterior` counts and `gate_proteins()` positivity calls.
```

## Choose your protein noise model

All RNA and protein inputs must be raw, non-negative, integer-like counts.

| What you have | Constructor arguments |
| --- | --- |
| Empty droplets and isotype controls | `ambient_profile=..., isotype_names=...` (default `ambient_isotype`) |
| Empty droplets, no isotype controls | `protein_noise_model="ambient", ambient_profile=...` |
| Neither | `protein_noise_model="totalvi"` |

## Try it without a download

From a clone of the repository, this script simulates 8 donors with empty droplets and isotype controls, then runs every main step on the CPU:

```bash
OMP_NUM_THREADS=1 python docs/examples/v2_multidonor_workflow.py --accelerator cpu
```

It takes about 2 minutes on one CPU thread. The data are very small, so expect warnings about cells and donors. On a busy shared machine, more threads made it much slower.

## Fit the 10x 5k PBMC data

Download the filtered and raw `.h5` matrices of the public 10x Genomics dataset *"5k PBMCs from a healthy donor with cell surface proteins (Next GEM)"* (32 antibodies including 3 isotype controls).

```python
import scanpy as sc
from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

# 1. Load called cells (filtered) and all droplets (raw)
prefix = "data/5k_pbmc_protein_v3_nextgem"
filtered = sc.read_10x_h5(f"{prefix}_filtered_feature_bc_matrix.h5", gex_only=False)
raw = sc.read_10x_h5(f"{prefix}_raw_feature_bc_matrix.h5", gex_only=False)
filtered.var_names_make_unique()
raw.var_names_make_unique()

is_prot = (filtered.var["feature_types"] == "Antibody Capture").to_numpy()
proteins = filtered.var_names[is_prot].tolist()
isotypes = [p for p in proteins if "control" in p]

# 2. Estimate ambient protein profile from empty droplets
ambient = estimate_adt_ambient(
    raw.X,
    raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(),
    adt_features=proteins,
)

# 3. Prepare AnnData (raw RNA counts in a layer, protein counts in obsm)
adata = filtered[:, ~is_prot].copy()
adata.layers["counts"] = adata.X.copy()
adata.obsm["protein"] = filtered[:, is_prot].to_df()
adata.obs["sample"] = "pbmc_5k"
adata.obs["batch"] = "pbmc_5k"
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", layer="counts", subset=True)

# 4. Fit HDProVI
HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="sample",
    batch_key="batch",
)
model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
model.train()  # 150 epochs, KL warm-up over the first 100

# 5. Populate latents & denoised protein posteriors (or fetch individually)
model.populate_adata(adata)  # writes X_hdprovi_u, X_hdprovi_z, native_posterior, positive_probability
u = adata.obsm["X_hdprovi_u"]  # cell state
z = adata.obsm["X_hdprovi_z"]  # donor-aware
native_posterior = adata.obsm["native_posterior"]
```

On this dataset, denoised `native_posterior` counts stay high in RNA-positive cells (median 505 for CD3 and 404 for CD19) and drop near zero in RNA-negative cells (8 for CD3 and 0 for CD19). Those reference medians were measured with a fixed `scvi.settings.seed` on GPU (two runs on the same GPU type gave identical medians; other seeds gave 497 and 542 for CD3, and 385 and 519 for CD19). The standalone script `python docs/examples/first_fit.py data/` passes `accelerator="cpu"` so it runs without a GPU (~10 minutes on one CPU thread; change `accelerator` to `"gpu"` when a GPU is available).

## Next steps

- **[Scope and limits](scope.md)**: The data the package was tested on, package comparisons, and when not to use it.
- **[Reading the outputs](guides/outputs.md)**: Which output to use, and what to do when a diagnostic fails.
- **[PBMC cohort showcase](guides/pbmc_showcase.md)**: Multi-donor denoising, Bayes gating, and diagnostics on the 53,974-cell Mulè et al. (2022) PBMC cohort.
- **[RNA denoising & batch correction](guides/rna_and_batch_correction.md)**: Whole-transcriptome ambient RNA removal, sparse `WholeTranscriptomeDecoder`, sparsity-preserving batch correction, and RNA dispersion diagnostics.
- **[Cohort statistics & DE](guides/cohort_and_de.md)**: Donor-aware differential abundance, sample-cloud MDS, counterfactual DE, and multi-seed stability.
- **[MuData, partial panels & query mapping](guides/mudata_and_query.md)**: Multi-lane ambient profiling, `MuData`, RNA-only donors, and surgical query mapping.
