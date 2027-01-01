# Quickstart

In this tutorial, we run an end-to-end **HDProVI** fit on CITE-seq data: estimating an empty-droplet ambient profile, training the model, and extracting denoised surface-protein counts and cell-state representations.

Multi-donor CITE-seq studies face two coupled challenges: surface-protein (ADT) counts contain background from ambient antibodies and nonspecific binding, and donor-specific variation mixes with cell-state identity in a single flat latent space. HDProVI models both jointly by combining the totalVI multimodal likelihood {cite:p}`Gayoso_2021` with the MrVI sample hierarchy {cite:p}`Boyeau_2025`, yielding two latent representations:

- **`u` (cell-state space):** A low-dimensional representation with donor differences reduced, suited for UMAP visualization, clustering, and reference mapping. Because `u` can still retain residual donor signal, review [Scope and limits](scope.md) before treating it as donor-invariant.
- **`z = z_base(u) + eps(u, sample)` (donor-aware space):** Adds a sample-specific attention residual `eps` to `u` for donor-level comparisons and counterfactual decoding.

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

Overview of the HDProVI architecture. RNA and protein counts pass through a sample-conditioned encoder to produce the cell-state representation `u` and sample residual `eps`, and the default `ambient_isotype` decoder separates ambient background, nonspecific binding, and native surface-protein signal.
```

## Choosing a protein noise model

Before loading data, choose the protein noise model that matches the experimental controls in your dataset:

| Noise model | Available controls | Constructor arguments |
| --- | --- | --- |
| `ambient_isotype` *(default)* | Empty droplets and isotype controls | `ambient_profile=..., isotype_names=...` |
| `ambient` | Empty droplets, no isotype controls | `protein_noise_model="ambient", ambient_profile=...` |
| `totalvi` | Neither (two-component NB mixture) | `protein_noise_model="totalvi"` |

```{note}
All RNA and protein inputs passed to HDProVI must be **raw, non-negative, integer-like counts**. Do not pass log-normalized, `dsb`-denoised, or `scAR`-subtracted matrices. Both `scipy.sparse.spmatrix` and `sparray` formats are accepted.
```

```{tip}
**Quick no-download check:** From a repository clone, run `OMP_NUM_THREADS=1 python docs/examples/v2_multidonor_workflow.py --accelerator cpu` (~2 minutes on one CPU thread) to simulate 8 donors with empty droplets and isotype controls and run the full multi-donor workflow. Because this synthetic cohort is intentionally small, expect informational warnings about cell and donor counts; pinning `OMP_NUM_THREADS=1` prevents thread contention on shared machines.
```

## Imports and loading data

For a real-data fit, we use the public 10x Genomics dataset *"5k PBMCs from a healthy donor with cell surface proteins (Next GEM)"*, which profiles 32 antibodies including 3 isotype controls. Download both the **filtered** `.h5` feature-barcode matrix (called cells) and the **raw** `.h5` matrix (all droplets, including empty droplets) into `data/`.

We import `scanpy` and `hdprovi`, load both matrices, and separate Antibody Capture features and isotype controls from RNA genes:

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

Next, we estimate the ambient surface-protein profile from empty droplets with {func}`~hdprovi.preprocessing.estimate_adt_ambient`. Passing both the `raw` droplet matrix and the called `cell_barcodes` lets HDProVI identify cell-free droplets, estimate their ambient antibody composition, and compute the per-droplet UMI burden:

```python
ambient = estimate_adt_ambient(
    raw.X,
    raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(),
    adt_features=proteins,
)
```

We next build an `AnnData` object storing raw RNA counts in `.layers["counts"]` and raw protein counts in `.obsm["protein"]`; for two-modality `MuData` inputs, see [MuData, partial panels & query mapping](guides/mudata_and_query.md). For this fast single-donor fit, we select **2,000 highly variable genes (HVGs)** with `flavor="seurat_v3"`. For multi-donor cohorts, we recommend **4,000 HVGs**, optionally selected upstream with a batch-aware tool such as `scFair` before calling `HDProVI.setup_anndata()`, and paired with {class}`~hdprovi.WholeTranscriptomeDecoder` if you later need denoised counts for non-HVG genes:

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
Remove hashtag oligos (HTOs), doublets, and dead cells before fitting HDProVI. Because hashtag counts reflect sample-multiplexing barcodes rather than surface-marker abundance, leaving HTOs in the protein matrix can distort the ambient burden encoder. HDProVI emits a warning if protein feature names match common HTO patterns.
```

## Model setup and training

As in `scvi-tools`, we first register the data fields with {meth}`~hdprovi.HDProVI.setup_anndata`, passing raw integer RNA counts via `layer`, raw protein counts via `protein_expression_obsm_key`, and metadata column names via `sample_key` and `batch_key`:

```python
HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="sample",
    batch_key="batch",
)
```

We then instantiate {class}`~hdprovi.HDProVI` with our empty-droplet `ambient_profile` and `isotype_names` and call {meth}`~hdprovi.HDProVI.train`. By default, training runs for up to 150 epochs with linear KL warm-up over the first 100 epochs and early stopping enabled after warm-up:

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
The standalone script `python docs/examples/first_fit.py data/` runs this entire workflow with `accelerator="cpu"` (~10 minutes on a single CPU thread). Switch to `accelerator="gpu"` when a CUDA GPU is available (~15 seconds for 5,000 cells; see [Installation](installation.md) for hardware sizing).
```

## Inspecting the outputs

Once training finishes, {meth}`~hdprovi.HDProVI.populate_adata` writes `X_hdprovi_u`, `X_hdprovi_z`, `native_posterior`, and `positive_probability` directly onto `adata` in one call. You can also retrieve them individually with {meth}`~hdprovi.HDProVI.get_latent_representation` and {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition`:

```python
model.populate_adata(adata)

u = adata.obsm["X_hdprovi_u"]                    # cell-state representation (UMAP / clustering)
z = adata.obsm["X_hdprovi_z"]                    # donor-aware representation
native_posterior = adata.obsm["native_posterior"]  # denoised protein counts
```

Next, run {meth}`~hdprovi.HDProVI.run_diagnostics` with a few canonical protein–gene pairs to inspect `report.model_status`, per-protein signal diagnostics, ambient and isotype calibration, and RNA–protein marker concordance (see [Reading the outputs](guides/outputs.md) for every flag code):

```python
report = model.run_diagnostics(
    adata,
    marker_pairs={"CD3_TotalSeqB": "CD3E", "CD19_TotalSeqB": "MS4A1"},
)
print(report.to_markdown())
```

### What to verify on 10x 5k PBMCs

After running `docs/examples/first_fit.py`, verify two outcomes. First, denoised `native_posterior` counts should remain high in lineage-positive populations (CD3 in `CD3E`-expressing T cells and CD19 in `MS4A1`-expressing B cells) and collapse near zero in RNA-negative cells. Second, `report.model_status` should report `"OK"` or `"WARN"` with positive RNA–protein marker concordance. Set `scvi.settings.seed` for deterministic reruns on the same GPU; modest count-scale variation across different random seeds is expected.

## Next steps

- **[Scope and limits](scope.md):** Review modeling assumptions, empirical limits, and when to choose another tool.
- **[PBMC cohort showcase](guides/pbmc_showcase.md):** Walk through multi-donor denoising, false-coexpression checks, Bayes gating, and executable diagnostics on 53,974 human PBMCs.
- **[RNA denoising & batch correction](guides/rna_and_batch_correction.md):** Add whole-transcriptome ambient RNA removal, sparse post-fit non-HVG decoding, and sparsity-preserving batch correction.
- **[Reading the outputs](guides/outputs.md):** Look up every output scale, unit, and diagnostic flag.
- **[Cohort statistics & DE](guides/cohort_and_de.md):** Run donor-aware differential abundance, sample-cloud MDS/PERMANOVA, `PyDESeq2` pseudobulk DE, and exploratory counterfactual DE.
- **[MuData, partial panels & query mapping](guides/mudata_and_query.md):** Combine multi-lane ambient profiles, native `MuData`, partial antibody panels, RNA-only donors, `scvi.hub`, and surgical query mapping.
