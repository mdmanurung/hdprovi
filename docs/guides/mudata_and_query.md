# MuData, partial panels & query mapping

Use these workflows when your study combines multiple capture lanes, `MuData` containers, partial antibody panels, RNA-only donors, or surgical mapping of new query donors onto a trained reference.

## 1. Per-lane or hashed-lane ambient profiles

Wrap each capture lane's raw droplet matrix in {class}`~hdprovi.LaneAmbientInput` and call {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample`. HDProVI enforces strict lane/sample matching without silently broadcasting one lane's soup to another:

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
# method="scar" (default) uses whole-transcriptome droplets; use method="umi_window" for ADT-only matrices.
# If some lanes lack raw droplet files, compute_lane_rna_profiles(adata, "lane") enables
# missing_lane_fallback="rna_weighted" (or "pooled").
ambient = estimate_adt_ambient_per_sample(
    lanes,
    adt_features=adt_names,
    index_key="lane",
    method="scar",
    shrinkage="empirical_bayes",
)
```

## 2. Native `MuData`, partial panels & RNA-only donors

{meth}`~hdprovi.HDProVI.setup_mudata` registers `MuData` natively. Pass `measured_proteins_by_sample` (a mapping from donor ID to measured antibody names, with `[]` for RNA-only donors) so unmeasured proteins are masked out of both the encoder and likelihood and each donor falls back cleanly from `ambient_isotype` → `ambient` → `rna_only`:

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
print(model.sample_noise_modes_)
model.train()

# impute_unmeasured=False (default) returns NaN for unmeasured donor-protein entries;
# pass impute_unmeasured=True to inspect model-imputed native protein counts.
decomp_masked = model.get_protein_noise_decomposition(mdata, n_draws=10, impute_unmeasured=False)
decomp_imputed = model.get_protein_noise_decomposition(mdata, n_draws=10, impute_unmeasured=True)
```

## 3. Surgical query mapping & OOD diagnostics

Use surgical query-to-reference mapping (`ArchesMixin`) to project new donors — full CITE-seq, partial antibody panel, or RNA-only — onto a trained HDProVI reference without altering reference weights or reference sample embeddings. `load_query_data()` verifies strict 1-to-1 transfer of every reference encoder/decoder weight (including Layer-2 `EncoderXU_TotalVI` residual blocks and optional `rna_ambient_profile.json` sidecars), and a reference {class}`~hdprovi.WholeTranscriptomeDecoder` can be applied directly to mapped queries via `wt_decoder.predict(query_full, model=q_model)`. Because references train with **15% modality dropout** on `qu`, RNA-only and CITE-seq queries land on the same `u` manifold with similar OOD distances (in the run below, `8.2%` vs. `11.5%` `is_ood`; the gap between modalities moved between query refits of one reference):

```python
# Use prepare_query_mudata(q_mdata, ref_model, rna_mod="rna", prot_mod="prot") for MuData
prepared = HDProVI.prepare_query_anndata(query_adata, ref_model)
q_model = HDProVI.load_query_data(
    prepared,
    ref_model,
    ambient_profile=query_ambient,  # omit for RNA-only queries
)
q_model.train(max_epochs=25)
ood = q_model.get_query_ood_diagnostics(prepared)
```

```{figure} ../_static/user_guide/query_ood.png
:alt: Held-out Mulè PBMC query donors projected onto reference u PCA colored by support_tier on the left, and distance_ratio boxplots comparing CITE-seq vs RNA-only queries on the right.
:width: 100%

Surgical query mapping of held-out Mulè PBMC donors (`d201`, `d256`) onto an 18-donor reference trained with built-in 15% modality dropout. Left: query cells projected into the reference cell-state space `u`, colored by `support_tier` (`in_support`, `moderate_shift`, `severe_ood`). Right: `distance_ratio` (`knn_distance_to_ref / ref_threshold`) distributions for the exact same held-out cells mapped as full CITE-seq (`91.8%` `in_support`, `7.0%` `moderate_shift`, `1.1%` `severe_ood`; `8.2%` total `is_ood`) vs. RNA-only (`88.5%` `in_support`, `10.2%` `moderate_shift`, `1.3%` `severe_ood`; `11.5%` total `is_ood`), closely aligned against the `1.0` (`in_support`) and `1.5` (`severe_ood`) cutoffs.
```

## 4. Save and load checkpoints

{meth}`~hdprovi.HDProVI.save` writes v3.0 sidecar metadata (`hdprovi_meta.json`, `ambient_profile.json`, optional `rna_ambient_profile.json`, `sample_protein_mask.npz`, and `ref_u_posterior.npy`), so query mapping and OOD diagnostics give identical results from an in-memory reference or from a saved folder. Standard v2.x and v3.0 checkpoints load directly via {meth}`~hdprovi.HDProVI.load`, and post-fit {class}`~hdprovi.WholeTranscriptomeDecoder` checkpoints save/load independently via `.save()`/`.load()`:

```python
model.save("my_hdprovi_model", overwrite=True, save_anndata=True)
reloaded = HDProVI.load("my_hdprovi_model")
```

## Practical caveats

- **Comparing `is_ood` across modalities**: `is_ood` marks query cells farther from the reference in `u` than 95% of reference cells are from each other, while `distance_ratio` (`knn_distance_to_ref / ref_threshold`) and `support_tier` (`"in_support"`, `"moderate_shift"`, `"severe_ood"`) distinguish mild cross-study protocol shift from true out-of-distribution cells. Even with built-in 15% modality dropout shrinking the CITE-seq vs. RNA-only `u` gap (by `35-49%` across two query refits of one reference seed), inspect OOD distances within each modality separately.
- **Unseen batch, panel, or label values**: Unseen query categories are mapped cleanly to a reference fallback with a warning while preserving the original query values in `obs[col + "_query"]`.
