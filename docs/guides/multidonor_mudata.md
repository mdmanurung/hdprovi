# Multi-donor MuData & ambient profiling

## When to use

Use this workflow when your cohort has multiple donors or capture lanes, hashed multi-donor lanes, partial antibody panels across donors, or a mix of CITE-seq and RNA-only donors.

## Per-sample or hashed-lane ambient profiles

Wrap each capture lane's raw droplet matrix in a {class}`~hdprovi.preprocessing.LaneAmbientInput` and call {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample`. HDProVI enforces strict lane/sample matching without silently broadcasting one lane's soup to another.

```python
from hdprovi import LaneAmbientInput, estimate_adt_ambient_per_sample

lanes = {
    "lane_1": LaneAmbientInput(
        raw_counts=raw_1.X,
        raw_barcodes=raw_1.obs_names.to_numpy(),
        cell_barcodes=cells_1.obs_names.to_numpy(),
        feature_names=raw_1.var_names.tolist(),
        adt_features=adt_names,
    ),
    "lane_2": LaneAmbientInput(
        raw_counts=raw_2.X,
        raw_barcodes=raw_2.obs_names.to_numpy(),
        cell_barcodes=cells_2.obs_names.to_numpy(),
        feature_names=raw_2.var_names.tolist(),
        adt_features=adt_names,
    ),
}

# index_key="sample" for one lane per donor, or index_key="lane" for hashed multi-donor lanes.
# method="scar" (default) scores whole-transcriptome droplets; use method="umi_window" for ADT-only matrices.
ambient = estimate_adt_ambient_per_sample(
    lanes,
    adt_features=adt_names,
    index_key="lane",
    method="scar",
    shrinkage="empirical_bayes",
)
```

You can also pass a batch-keyed dictionary (`ambient_profile={"batch_A": prof_A, "batch_B": prof_B}`) when each batch has its own pooled {class}`~hdprovi.preprocessing.AmbientProfile`.

## Register MuData with partial-panel & RNA-only donors

{meth}`~hdprovi.HDProVI.setup_mudata` registers `MuData` natively. Pass `measured_proteins_by_sample` (a mapping from donor ID to measured antibody names, with `[]` for RNA-only donors) so HDProVI masks unmeasured proteins out of both the encoder and likelihood and falls back per donor from `ambient_isotype` → `ambient` → `rna_only`.

```python
from hdprovi import HDProVI

HDProVI.setup_mudata(
    mdata,
    rna_layer="counts",
    protein_layer="counts",
    sample_key="donor",
    batch_key="batch",
    modalities={"rna_layer": "rna", "protein_layer": "prot"},
)

model = HDProVI(
    mdata,
    sample_key="donor",
    ambient_profile=ambient,
    isotype_names=isotype_names,
    measured_proteins_by_sample=measured_by_donor,
)

# Inspect the resolved noise mode per donor (ambient_isotype, ambient, or rna_only)
print(model.sample_noise_modes_)
model.train()
```

## Reading masked vs. imputed protein counts

By default (`mask_unmeasured=True`), unmeasured donor-protein entries are returned as `NaN` in {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition`, {meth}`~hdprovi.HDProVI.get_normalized_expression`, and {meth}`~hdprovi.HDProVI.gate_proteins`. Pass `mask_unmeasured=False` when you intentionally want model-imputed native protein counts for partial-panel or RNA-only donors:

```python
decomp_masked = model.get_protein_noise_decomposition(mdata, n_samples=10, mask_unmeasured=True)
decomp_imputed = model.get_protein_noise_decomposition(mdata, n_samples=10, mask_unmeasured=False)
```

See `docs/examples/v2_multidonor_workflow.py` for a complete runnable script combining `MuData`, partial panels, RNA-only donors, diagnostics, cohort tests, and query mapping.
