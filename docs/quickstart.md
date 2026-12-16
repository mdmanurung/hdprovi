# Quickstart

HDProVI models CITE-seq RNA and protein counts together in a two-level sample-aware latent space combining the totalVI likelihood {cite:p}`Gayoso_2021` with the MrVI hierarchy {cite:p}`Boyeau_2025`:

- **`u`** is the cell state. Use it for UMAPs, clustering, and cross-donor integration.
- **`z = z_base(u) + eps(u, sample)`** adds a sample-specific residual. Use it for donor-level comparisons and counterfactual decoding.

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

The encoder reads RNA counts, protein counts, and the sample label to produce `u`. An attention block over `u` and a learned sample embedding gives the residual `eps`. The totalVI decoder reads `z`, batch, and library size. The default protein model is `ambient_isotype`.
```

## Choose your protein noise model

All RNA and protein inputs must be raw, non-negative, integer-like counts.

| What you have | Constructor arguments |
| --- | --- |
| Empty droplets and isotype controls | `ambient_profile=..., isotype_names=...` (default `ambient_isotype`) |
| Empty droplets, no isotype controls | `protein_noise_model="ambient", ambient_profile=...` |
| Neither | `protein_noise_model="totalvi"` |

## Fit your first model

```python
from hdprovi import HDProVI
from hdprovi.preprocessing import estimate_adt_ambient

# 1. Estimate the ambient profile from unfiltered droplets (`raw`) and called cells (`filtered`)
ambient = estimate_adt_ambient(
    raw.X,
    raw_barcodes=raw.obs_names.to_numpy(),
    cell_barcodes=filtered.obs_names.to_numpy(),
    feature_names=raw.var_names.tolist(),
    adt_features=adt_names,
)

# 2. Register AnnData (raw RNA counts in a layer, protein counts in obsm)
HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)

# 3. Fit the default ambient_isotype model
model = HDProVI(adata, sample_key="donor", ambient_profile=ambient, isotype_names=isotype_names)
model.train()

# 4. Extract latents and denoised native protein counts
u = model.get_latent_representation()  # cell state (default)
z = model.get_latent_representation(give_z=True)  # donor-aware
native = model.get_protein_noise_decomposition(n_samples=10)["native"]
```

If you have neither empty droplets nor isotype controls, pass `protein_noise_model="totalvi"` to `HDProVI(...)`.

`z` separates donors more strongly than totalVI even under a null donor effect, as upstream MrVI does. Use `u` for cell maps and pair `z` with the [cohort analysis guide](guides/cohort_analysis.md) before interpreting donor separation.

## Runnable example scripts

- **Single-sample 10x PBMC quickstart**: `docs/examples/first_fit.py`
- **Complete multi-donor v2.0 workflow**: `docs/examples/v2_multidonor_workflow.py`

## Next steps

- Working with multiple donors, hashed lanes, `MuData`, or partial panels? See [Multi-donor MuData & ambient profiling](guides/multidonor_mudata.md).
- Inspecting protein collapse and pre/post decontamination? See [Denoising, gating & diagnostics](guides/denoising_diagnostics.md).
- Comparing donor groups or embedding sample clouds? See [Cohort statistics & sample clouds](guides/cohort_analysis.md).
- Running counterfactual DE, pseudobulk export, or multi-seed checks? See [Counterfactuals, DE & multi-seed](guides/counterfactual_de.md).
- Mapping new donors onto a trained reference? See [Query mapping, OOD & checkpoints](guides/query_mapping.md).
