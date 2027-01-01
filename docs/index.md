# HDProVI

**HDProVI** (*Hierarchical Denoising of Proteins via Variational Inference*) jointly models RNA and surface-protein counts from multi-donor CITE-seq studies in a two-level, sample-aware latent space. Built on `scvi-tools` (`>= 1.5.2`), it combines the totalVI multimodal likelihood {cite:p}`Gayoso_2021`, the MrVI sample hierarchy {cite:p}`Boyeau_2025`, and protein denoising anchored to empty droplets and isotype controls {cite:p}`Sheng_2022,Mule_2022`:

- **`u` (cell-state space):** Reduces donor shifts for UMAP, clustering, and reference mapping.
- **`z = z_base(u) + eps(u, sample)` (donor-aware space):** Adds a sample-specific residual for donor comparisons and counterfactual decoding.
- **`ambient_isotype` (default):** Separates protein counts into `native` / `native_posterior`, `ambient`, and `nonspecific` components with Bayes foreground probabilities and optional unstained control anchoring.
- **RNA & gene programs:** Supports opt-in ambient RNA removal (`rna_ambient_profile`), post-fit sparse non-HVG decoding ({class}`~hdprovi.WholeTranscriptomeDecoder`), sparsity-preserving batch correction (`scran_logcounts` or `pf_log1p_pf`), and split-additive gene programs (`decoder_mode="drvi"`, {func}`~hdprovi.consensus_drvi_programs`).
- **Cohort inference:** Provides QLF-NB differential abundance with pooled TMM (`differential_abundance_test`), exploratory counterfactual DE (`differential_expression`), and raw pseudobulk export (`export_pseudobulk`) for formal DE testing.

## Minimal example

```python
from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

ambient = estimate_adt_ambient(
    raw.X, raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(), adt_features=protein_names,
)
HDProVI.setup_anndata(
    adata, layer="counts", protein_expression_obsm_key="protein",
    sample_key="donor", batch_key="batch",
)
model = HDProVI(adata, sample_key="donor", ambient_profile=ambient, isotype_names=isotype_names)
model.train()
model.populate_adata(adata)  # writes X_hdprovi_u, X_hdprovi_z, native_posterior, positive_probability
report = model.run_diagnostics(adata, marker_pairs={"CD3_PROT": "CD3D"})
```

## Documentation map

| Section | What it covers |
| --- | --- |
| [Installation](installation.md) | Python 3.12+ installation via `uv` or `pip`, optional extras (`autotune`, `plots`), and hardware sizing. |
| [Quickstart](quickstart.md) | Choosing a protein noise model, running a synthetic check, and fitting 10x 5k PBMCs. |
| [Scope and limits](scope.md) | Modeling assumptions, validated operating range, and when to choose another tool. |
| [Tutorials & guides](user_guide.md) | Task-oriented walkthroughs: [PBMC walkthrough](guides/pbmc_showcase.md), [RNA & batch correction](guides/rna_and_batch_correction.md), [Reading the outputs](guides/outputs.md), [Cohort statistics & DE](guides/cohort_and_de.md), [Interpretable gene programs (DRVI)](guides/drvi_programs.md), [MuData & query mapping](guides/mudata_and_query.md), and [Hyperparameter tuning](guides/autotune.md). |
| [Method & reference](ambient_isotype.md) | [Ambient-isotype model & plate diagram](ambient_isotype.md) and the [API reference](api.md). |

```{toctree}
:caption: Getting started
:hidden: true
:maxdepth: 1

installation.md
quickstart.md
scope.md
```

```{toctree}
:caption: Tutorials & guides
:hidden: true
:maxdepth: 1

user_guide.md
guides/pbmc_showcase.md
guides/rna_and_batch_correction.md
guides/outputs.md
guides/cohort_and_de.md
guides/drvi_programs.md
guides/mudata_and_query.md
guides/autotune.md
```

```{toctree}
:caption: Method & reference
:hidden: true
:maxdepth: 1

ambient_isotype.md
api.md
```

```{toctree}
:caption: Project
:hidden: true
:maxdepth: 1

changelog.md
citation.md
references.md
```
