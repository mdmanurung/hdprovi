# Quickstart

This walkthrough fits **HDProVI** on CITE-seq data: estimating an empty-droplet ambient protein profile, training the model, and extracting denoised protein counts and two latent spaces—`u` (cell-state space with reduced donor shifts; see [Scope and limits](scope.md)) and `z = z_base(u) + eps(u, sample)` (donor-aware space).

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

HDProVI jointly models RNA and protein counts {cite:p}`Gayoso_2021,Boyeau_2025` through cell-state (`u`) and donor-aware (`z`) latent spaces; the default `ambient_isotype` decoder separates ambient background, nonspecific binding, and native signal.
```

## Protein noise models

| Noise model | Available controls | Constructor arguments |
| --- | --- | --- |
| `ambient_isotype` *(default)* | Empty droplets and isotype controls | `ambient_profile=..., isotype_names=...` |
| `ambient` | Empty droplets, no isotype controls | `protein_noise_model="ambient", ambient_profile=...` |
| `totalvi` | Neither (two-component NB mixture) | `protein_noise_model="totalvi"` |

```{note}
All RNA and protein inputs must be **raw, non-negative, integer-like counts**. Do not pass log-normalized, `dsb`-denoised, or `scAR`-subtracted matrices. Both `scipy.sparse.spmatrix` and `sparray` are accepted.
```

```{tip}
**No-download synthetic check:** From a repository clone, run `docs/examples/v2_multidonor_workflow.py` via `OMP_NUM_THREADS=1 python docs/examples/v2_multidonor_workflow.py --accelerator cpu` (~2 min on 1 CPU thread) to simulate 8 donors with empty droplets and isotype controls and run the multi-donor workflow (small-cohort warnings are expected).
```

## 1. Load data and estimate ambient profile

Download the **filtered** (called cells) and **raw** (all droplets) `.h5` matrices for 10x Genomics *"5k PBMCs from a healthy donor with cell surface proteins (Next GEM)"* (32 antibodies, 3 isotype controls) into `data/`, then estimate the ambient protein profile with {func}`~hdprovi.preprocessing.estimate_adt_ambient`:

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

ambient = estimate_adt_ambient(
    raw.X, raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(), adt_features=proteins,
)
```

Store raw RNA counts in `.layers["counts"]` and raw protein counts in `.obsm["protein"]` (for `MuData` inputs, see [MuData, partial panels & query mapping](guides/mudata_and_query.md)). Here we select 2,000 HVGs for speed; on multi-donor cohorts, use **4,000 HVGs** and pair with {class}`~hdprovi.WholeTranscriptomeDecoder` if you need denoised counts for non-HVG genes:

```python
adata = filtered[:, ~is_prot].copy()
adata.layers["counts"] = adata.X.copy()
adata.obsm["protein"] = filtered[:, is_prot].to_df()
adata.obs["sample"] = "pbmc_5k"
adata.obs["batch"] = "pbmc_5k"
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", layer="counts", subset=True)
```

```{warning}
Remove hashtag oligos (HTOs), doublets, and dead cells before fitting HDProVI. Leaving HTOs in the protein matrix distorts the ambient burden encoder; HDProVI warns if protein names match common HTO patterns.
```

## 2. Set up and train

Register the fields with {meth}`~hdprovi.HDProVI.setup_anndata`, instantiate {class}`~hdprovi.HDProVI`, and call {meth}`~hdprovi.HDProVI.train` (defaults: up to 150 epochs, 100-epoch KL warm-up, early stopping after warm-up):

```python
HDProVI.setup_anndata(
    adata, layer="counts", protein_expression_obsm_key="protein",
    sample_key="sample", batch_key="batch",
)
model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
model.train()
```

```{tip}
Run this complete workflow via `python docs/examples/first_fit.py data/` (~10 min on 1 CPU thread with `accelerator="cpu"`, or ~15 s on CUDA with `accelerator="gpu"`; see [Installation](installation.md)).
```

## 3. Extract outputs and run diagnostics

{meth}`~hdprovi.HDProVI.populate_adata` writes `X_hdprovi_u`, `X_hdprovi_z`, `native_posterior`, and `positive_probability` onto `adata` (also retrievable via {meth}`~hdprovi.HDProVI.get_latent_representation` and {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition`). Then audit the fit with {meth}`~hdprovi.HDProVI.run_diagnostics` (see [Reading the outputs](guides/outputs.md) for flag codes):

```python
model.populate_adata(adata)
u = adata.obsm["X_hdprovi_u"]                    # cell-state representation (UMAP / clustering)
z = adata.obsm["X_hdprovi_z"]                    # donor-aware representation
native_posterior = adata.obsm["native_posterior"]  # denoised protein counts

report = model.run_diagnostics(
    adata, marker_pairs={"CD3_TotalSeqB": "CD3E", "CD19_TotalSeqB": "MS4A1"},
)
print(report.to_markdown())
```

### Verify the fit

After running `docs/examples/first_fit.py`, `native_posterior` counts should stay high in lineage-positive cells (CD3 in `CD3E+` T cells, CD19 in `MS4A1+` B cells) and collapse near zero in RNA-negative cells. `report.model_status` should be `"OK"` or `"WARN"` with positive RNA–protein marker concordance. Set `scvi.settings.seed` for deterministic reruns on the same GPU; minor count-scale variation across random seeds is expected.

## Next steps

- [Scope and limits](scope.md) — modeling assumptions, validated range, and alternative tools.
- [PBMC cohort walkthrough](guides/pbmc_showcase.md) — multi-donor denoising, compound gating, diagnostics, and decontamination summaries.
- [RNA denoising & batch correction](guides/rna_and_batch_correction.md) — ambient RNA removal, sparse non-HVG decoding, and batch correction.
- [Reading the outputs](guides/outputs.md) — output scales, units, and diagnostic flags.
- [Cohort statistics & DE](guides/cohort_and_de.md) — differential abundance, sample-cloud tests, pseudobulk export, and exploratory counterfactual DE.
- [MuData, partial panels & query mapping](guides/mudata_and_query.md) — multi-lane ambient profiles, `MuData`, partial panels, RNA-only donors, `scvi.hub`, and query mapping.
