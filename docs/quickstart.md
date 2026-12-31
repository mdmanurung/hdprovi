# Quickstart

In this tutorial, we walk through a first end-to-end **HDProVI** fit on CITE-seq data—from estimating an empty-droplet ambient profile to training the model and extracting denoised surface-protein counts and cell-state representations.

Multi-donor CITE-seq studies present two intertwined challenges: surface-protein (ADT) counts are contaminated by ambient antibody soup and nonspecific binding, while biological differences across donors mix with cell-state identity in a single flat latent space. HDProVI addresses both jointly by combining the totalVI multimodal likelihood {cite:p}`Gayoso_2021` with the MrVI sample hierarchy {cite:p}`Boyeau_2025`, producing two latent representations:

- **`u` (cell-state space):** A low-dimensional representation with donor differences reduced. Use `u` for UMAP visualization, clustering, and reference mapping (note that `u` can still retain residual donor signal; see [Scope and limits](scope.md)).
- **`z = z_base(u) + eps(u, sample)` (donor-aware space):** Adds a sample-specific attention residual `eps` on top of `u`. Use `z` for donor-level comparisons and counterfactual decoding.

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

Overview of the HDProVI architecture. RNA and protein counts pass through a sample-conditioned encoder to produce cell-state `u` and sample residual `eps`, while the default `ambient_isotype` decoder separates ambient soup, nonspecific binding, and native surface-protein signal.
```

## Choosing a protein noise model

Before loading data, choose the protein noise model that matches the experimental controls in your dataset:

| Noise model | Available controls | Constructor arguments |
| --- | --- | --- |
| `ambient_isotype` *(default)* | Empty droplets and isotype controls | `ambient_profile=..., isotype_names=...` |
| `ambient` | Empty droplets, no isotype controls | `protein_noise_model="ambient", ambient_profile=...` |
| `totalvi` | Neither (two-component NB mixture) | `protein_noise_model="totalvi"` |

```{note}
All RNA and protein inputs passed to HDProVI must be **raw, non-negative, integer-like counts**—do not pass log-normalized, `dsb`-denoised, or `scAR`-subtracted matrices. Both `scipy.sparse.spmatrix` and `sparray` formats are accepted.
```

```{tip}
**Quick no-download check:** From a repository clone, run `OMP_NUM_THREADS=1 python docs/examples/v2_multidonor_workflow.py --accelerator cpu` (~2 minutes on one CPU thread) to simulate 8 donors with empty droplets and isotypes and exercise the full multi-donor workflow. Because the synthetic cohort is intentionally small, expect informational warnings about cell and donor counts; pinning `OMP_NUM_THREADS=1` avoids thread contention on shared machines.
```

## Imports and loading data

For a real-data fit, we use the public 10x Genomics dataset *"5k PBMCs from a healthy donor with cell surface proteins (Next GEM)"* (32 antibodies including 3 isotype controls). Download both the **filtered** (called cells) and **raw** (all droplets, including empty droplets) `.h5` feature-barcode matrices into `data/`.

We start by importing `scanpy` and `hdprovi`, then loading both matrices and separating Antibody Capture features and isotype controls from RNA genes:

```python
import scanpy as sc
from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

prefix = "data/5k_pbmc_protein_v3_nextgem"
filtered = sc.read_10x_h5(f"{prefix}_filtered_feature_bc_matrix.h5", gex_only=False)
raw = sc.read_10x_h5(f"{prefix}_raw_feature_bc_matrix.h5", gex_only=False)
filtered.var_names_make_unique()
raw.var_names_make_unique()

is_prot = (filtered.var["feature_types"] == "Antibody Capture").to_numpy()
proteins = filtered.var_names[is_prot].tolist()
isotypes = [p for p in proteins if "control" in p]
```

## Estimating the ambient profile and preprocessing

Next, we estimate the ambient surface-protein composition from empty droplets using {func}`~hdprovi.preprocessing.estimate_adt_ambient`. Passing both the unfiltered `raw` droplet matrix and called `cell_barcodes` lets HDProVI identify cell-free droplets and compute the empty-droplet antibody mix and per-droplet UMI burden:

```python
ambient = estimate_adt_ambient(
    raw.X,
    raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(),
    adt_features=proteins,
)
```

We now assemble an `AnnData` object storing raw RNA counts in `.layers["counts"]` and raw protein counts in `.obsm["protein"]` (for two-modality `MuData`, see [MuData, partial panels & query mapping](guides/mudata_and_query.md)). Here we select **2,000 HVGs** with `flavor="seurat_v3"` for a fast single-donor fit; for multi-donor cohorts we recommend **4,000 HVGs** (paired with {class}`~hdprovi.WholeTranscriptomeDecoder` if you later need denoised non-HVG genes, and optional upstream batch-aware HVG selection tools such as `scFair` before calling `HDProVI.setup_anndata()`):

```python
adata = filtered[:, ~is_prot].copy()
adata.layers["counts"] = adata.X.copy()
adata.obsm["protein"] = filtered[:, is_prot].to_df()
adata.obs["sample"] = "pbmc_5k"
adata.obs["batch"] = "pbmc_5k"

sc.pp.highly_variable_genes(
    adata,
    n_top_genes=2000,
    flavor="seurat_v3",
    layer="counts",
    subset=True,
)
```

```{warning}
Remove hashtag oligos (HTOs), doublets, and dead cells before fitting HDProVI. Because hashtag counts reflect demultiplexing barcoding rather than surface-marker abundance, leaving HTOs inside the protein matrix can distort the ambient burden encoder (HDProVI emits a warning if feature names match common HTO patterns).
```

## Model setup and training

Just as in `scvi-tools`, we first register the data fields with {meth}`~hdprovi.HDProVI.setup_anndata`, pointing `layer` to raw integer RNA counts, `protein_expression_obsm_key` to raw protein counts, and specifying `sample_key` and `batch_key`:

```python
HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="sample",
    batch_key="batch",
)
```

We then instantiate {class}`~hdprovi.HDProVI` with our empty-droplet `ambient_profile` and `isotype_names`, and call {meth}`~hdprovi.HDProVI.train`. By default, training runs for up to 150 epochs with linear KL warm-up over the first 100 epochs and early stopping enabled after warm-up:

```python
model = HDProVI(
    adata,
    sample_key="sample",
    ambient_profile=ambient,
    isotype_names=isotypes,
)
model.train()
```

```{tip}
The standalone script `python docs/examples/first_fit.py data/` runs this entire workflow with `accelerator="cpu"` (~10 minutes on a single CPU thread). Switch to `accelerator="gpu"` when a CUDA GPU is available (~12 seconds for 5,000 cells; see [Installation](installation.md) for scaling benchmarks).
```

## Inspecting the outputs

Once training finishes, {meth}`~hdprovi.HDProVI.populate_adata` writes the most commonly used outputs directly onto `adata` in one call—`X_hdprovi_u`, `X_hdprovi_z`, `native_posterior`, and `positive_probability` (or fetch each individually via {meth}`~hdprovi.HDProVI.get_latent_representation` and {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition`):

```python
model.populate_adata(adata)

u = adata.obsm["X_hdprovi_u"]                    # cell-state representation (UMAP / clustering)
z = adata.obsm["X_hdprovi_z"]                    # donor-aware representation
native_posterior = adata.obsm["native_posterior"]  # denoised protein counts
```

Next, run {meth}`~hdprovi.HDProVI.run_diagnostics` with a few canonical protein–gene pairs to check `report.model_status`, protein health, ambient/isotype calibration, and RNA–protein marker concordance (see [Reading the outputs](guides/outputs.md) for every flag code):

```python
report = model.run_diagnostics(
    adata,
    marker_pairs={"CD3_TotalSeqB": "CD3E", "CD19_TotalSeqB": "MS4A1"},
)
print(report.to_markdown())
```

### What we observe on 10x 5k PBMCs

In illustrative GPU runs on this dataset (`docs/examples/first_fit.py`), denoised `native_posterior` counts stay high in RNA-positive populations—around median **505** counts for CD3 in T cells and **404** for CD19 in B cells—while dropping near zero in RNA-negative cells (**8** for CD3 and **0** for CD19). Two runs with the same fixed `scvi.settings.seed` on the same GPU type reproduced identical medians, whereas other random seeds varied modestly (497–542 for CD3 and 385–519 for CD19; exact count scales also shift slightly across releases as priors evolve).

## Next steps

- **[Scope and limits](scope.md):** Review tested data regimes, package comparisons, and where HDProVI should not be relied on.
- **[PBMC cohort showcase](guides/pbmc_showcase.md):** Walk through multi-donor denoising, false-coexpression checks, Bayes gating, and executable diagnostics on 53,974 human PBMCs.
- **[RNA denoising & batch correction](guides/rna_and_batch_correction.md):** Add whole-transcriptome ambient RNA removal, sparse post-fit non-HVG decoding, and sparsity-preserving batch correction.
- **[Reading the outputs](guides/outputs.md):** Quick lookup table for every output scale and every diagnostic flag.
- **[Cohort statistics & DE](guides/cohort_and_de.md):** Run donor-aware differential abundance, sample-cloud MDS/PERMANOVA, `PyDESeq2` pseudobulk DE, and exploratory counterfactual DE.
- **[MuData, partial panels & query mapping](guides/mudata_and_query.md):** Combine multi-lane ambient profiles, native `MuData`, partial antibody panels, RNA-only donors, `scvi.hub`, and surgical query mapping.
