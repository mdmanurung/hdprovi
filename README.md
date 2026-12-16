# HDProVI

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/mdmanurung/hdprovi/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/hdprovi/badge/

HDProVI (Hierarchical Denoising of Proteins via Variational Inference) models CITE-seq RNA and protein counts in a sample-aware latent space.
It combines the TOTALVI likelihood ([Gayoso et al. 2021][totalvi]) with the two-level latent space of MrVI ([Boyeau et al. 2025][mrvi]):

- `u` is the cell state, from an encoder conditioned on sample.
- `z = z_base(u) + eps(u, sample)` adds a sample-specific residual from an attention module.
- The TOTALVI decoder reads `z`, batch and library size.
- The protein model is `ambient_isotype` by default. It needs an ambient profile from empty droplets and the names of the isotype controls. Without them, set `protein_noise_model="totalvi"`.

It builds on [scvi-tools][] (>= 1.5.2).

## Installation

hdprovi needs Python 3.12 or newer. It is not on PyPI yet, so install it from GitHub:

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git          # latest
pip install git+https://github.com/mdmanurung/hdprovi.git@v2.0.0   # 2.0.0 release
```

See [installation][] for uv and GPU setups.

## Quick start

Fit one public data set and check the denoised proteins. It takes about 2 minutes on a CPU.

First, download the filtered and raw `.h5` matrices of the 10x Genomics data set “5k PBMCs from a healthy donor with cell surface proteins (Next GEM)”. It has 32 antibodies, three of them isotype controls.

### 1. Load the data

The filtered matrix holds the cells. The raw matrix also holds the empty droplets.

```python
import scanpy as sc

from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

prefix = "data/5k_pbmc_protein_v3_nextgem"  # folder and file prefix of your download
filtered = sc.read_10x_h5(f"{prefix}_filtered_feature_bc_matrix.h5", gex_only=False)
raw = sc.read_10x_h5(f"{prefix}_raw_feature_bc_matrix.h5", gex_only=False)
filtered.var_names_make_unique()
raw.var_names_make_unique()

is_protein = (filtered.var["feature_types"] == "Antibody Capture").to_numpy()
proteins = filtered.var_names[is_protein].tolist()
isotypes = [name for name in proteins if "control" in name]
```

### 2. Estimate the ambient profile

This is what each antibody reads in droplets without a cell.

```python
ambient = estimate_adt_ambient(
    raw.X,
    raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(),
    adt_features=proteins,
)
```

### 3. Prepare the AnnData

RNA counts go in a layer and protein counts in `obsm`.

```python
adata = filtered[:, ~is_protein].copy()
adata.layers["counts"] = adata.X.copy()
adata.obsm["protein"] = filtered[:, is_protein].to_df()
adata.obs["sample"] = "pbmc_5k"  # one donor here; use your donor column
adata.obs["batch"] = "pbmc_5k"

# note which cells express two marker genes, for the check in step 5
markers = {"CD3_TotalSeqB": "CD3E", "CD19_TotalSeqB": "MS4A1"}
has_rna = {gene: adata[:, gene].X.toarray().ravel() > 0 for gene in markers.values()}

sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat_v3", layer="counts", subset=True)
```

### 4. Fit the model

```python
HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="sample",
    batch_key="batch",
)
model = HDProVI(adata, sample_key="sample", ambient_profile=ambient, isotype_names=isotypes)
model.train(max_epochs=100)
```

### 5. Check the denoised proteins

`native` holds the denoised protein counts. Each protein should be high only in cells with its marker RNA.

```python
native = model.get_protein_noise_decomposition(n_samples=10)["native"]

for protein, gene in markers.items():
    positive = native.loc[has_rna[gene], protein].median()
    negative = native.loc[~has_rna[gene], protein].median()
    print(f"{protein} median native count, RNA-positive: {positive:.1f} RNA-negative: {negative:.1f}")
```

Expect a few hundred counts in the cells with the marker RNA and under 10 in the others. One run gave 465 against 2 for CD3, and 350 against 0 for CD19.

The same steps run as one script: `python docs/examples/first_fit.py data/`.

## Use it on your data

`adata` holds raw RNA counts in the `counts` layer and protein counts in `obsm["protein"]`. Set `sample_key` to your donor or sample column.

What you pass depends on what you have:

  | You have                            | Model arguments                                          |
  | ----------------------------------- | -------------------------------------------------------- |
  | empty droplets and isotype controls | `ambient_profile=..., isotype_names=...` (default model) |
  | empty droplets, no isotype controls | `protein_noise_model="ambient", ambient_profile=...`     |
  | neither                             | `protein_noise_model="totalvi"`                          |

After training:

```python
u = model.get_latent_representation()  # cell state (default); donor information can remain in u
z = model.get_latent_representation(give_z=True)  # cell state with the sample residual

# Unified v2.0 diagnostics & scCustomize-style pre/post decontamination summaries
# (pass cell_type_key and marker_pairs matching your obs / protein / var names when available)
report = model.run_diagnostics(adata, marker_pairs={"CD3_TotalSeqB": "CD3E"})
diff = model.get_decontamination_diff(adata, groupby="sample")
model.add_decontamination_diff(adata, inplace=True)  # writes hdprovi_* columns into adata.obs
```

### Key v2.0 capabilities

- **Multi-lane / multi-donor ambient profiles:** `estimate_adt_ambient_per_sample()` supports per-sample and hashed-lane empty droplets (`scAR` default, `umi_window`, and `empirical_bayes` shrinkage) without silently broadcasting across lanes.
- **Native `MuData` & mixed-panel / RNA-only cohorts:** `HDProVI.setup_mudata()` and `measured_proteins_by_sample` mask unmeasured proteins cleanly and support automatic per-sample `ambient_isotype` → `ambient` → `rna_only` fallback.
- **Exact Bayes positivity & diagnostics:** `get_protein_noise_decomposition()["positive_probability"]`, `gate_proteins()`, `run_diagnostics()`, and pre/post decontamination diff tables & plots (`plot_decontamination_diff`).
- **Counterfactuals, donor-aware DE & cohort statistics:** `sample_counterfactual_expression()`, `attribute_sample_shifts()`, donor-bootstrapped `differential_expression(group1=..., group2=...)`, `export_pseudobulk()`, `check_design()`, `sample_group_test()`, `decompose_sample_divergence()`, and `audit_sample_effects()`.
- **Surgical query mapping & migration:** `prepare_query_anndata()`, `prepare_query_mudata()`, `load_query_data()` (CITE-seq, partial-panel, and RNA-only queries), `get_query_ood_diagnostics()`, and `convert_legacy_save()`.
- **Multi-seed uncertainty & hyperparameter tuning:** `combine_hdprovi_seed_results()`, `summarize_protein_seed_stability()`, `latent_stability()`, `check_seed_stability()`, and `run_autotune()`.

See `docs/examples/v2_multidonor_workflow.py` for a complete runnable multi-donor workflow script. The ambient protein models are experimental. Follow the [quickstart][] for a 5-minute first fit, browse the task-oriented [user guide][] for multi-donor workflows with figures, and see the [API reference][] for every public class and function.

## Citation

An HDProVI paper is not out yet. Please cite the two methods it combines:

- Gayoso A, Steier Z, Lopez R, et al. Joint probabilistic modeling of single-cell multi-omic data with totalVI. *Nature Methods* 18, 272–282 (2021). [doi:10.1038/s41592-020-01050-x][totalvi]
- Boyeau P, Hong J, Gayoso A, et al. Deep generative modeling of sample-level heterogeneity in single-cell genomics. *Nature Methods* 22, 2264–2274 (2025). [doi:10.1038/s41592-025-02808-x][mrvi]

The ambient protein noise models, including the default, build on two further methods. Cite them if you use those models:

- Sheng C, Lopes R, Li G, et al. Probabilistic machine learning ensures accurate ambient denoising in droplet-based single-cell omics. *bioRxiv* (2022). [doi:10.1101/2022.01.14.476312][scar]
- Mulè MP, Martins AJ, Tsang JS. Normalizing and denoising protein expression data from droplet-based single cell profiling. *Nature Communications* 13, 2099 (2022). [doi:10.1038/s41467-022-29356-8][dsb]

Report bugs on the [issue tracker][].

## License

BSD 3-Clause. The code derives from the scvi-tools TOTALVI and MrVI implementations; see `LICENSE`.

[totalvi]: https://doi.org/10.1038/s41592-020-01050-x
[mrvi]: https://doi.org/10.1038/s41592-025-02808-x
[scar]: https://doi.org/10.1101/2022.01.14.476312
[dsb]: https://doi.org/10.1038/s41467-022-29356-8
[scvi-tools]: https://scvi-tools.org/
[issue tracker]: https://github.com/mdmanurung/hdprovi/issues
[tests]: https://github.com/mdmanurung/hdprovi/actions/workflows/test.yaml
[documentation]: https://hdprovi.readthedocs.io
[installation]: https://hdprovi.readthedocs.io/en/latest/installation.html
[quickstart]: https://hdprovi.readthedocs.io/en/latest/quickstart.html
[user guide]: https://hdprovi.readthedocs.io/en/latest/user_guide.html
[api reference]: https://hdprovi.readthedocs.io/en/latest/api.html
