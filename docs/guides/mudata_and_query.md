# MuData, partial panels & query mapping

In this guide, we show how to extend HDProVI beyond a single uniform `AnnData` cohort. We cover lane-specific ambient estimation, native `MuData` containers, partial antibody panels, RNA-only donors, downstream scverse workflows, surgical reference-to-query mapping, and `scvi.hub` checkpoints.

## Building per-lane or hashed-lane ambient profiles

In multi-lane studies, ambient antibody background in empty droplets varies across capture lanes. Rather than pooling all lanes together, we wrap each lane's raw droplet matrix in {class}`~hdprovi.LaneAmbientInput` and call {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample`. HDProVI enforces strict sample or lane matching and does not silently broadcast one lane's ambient profile onto another.

Three options control lane-level ambient estimation:

- **`index_key`:** Use `"sample"` when each donor was captured in a dedicated lane, or `"lane"` when multiple donors were hashed into shared lanes.
- **`method` and fallbacks:** `"scar"` (default) estimates background from whole-transcriptome empty droplets; pass `"umi_window"` for ADT-only droplet matrices. If some lanes lack raw droplet files, compute lane-level RNA ambient proxies with {func}`~hdprovi.preprocessing.compute_lane_rna_profiles` and set `missing_lane_fallback="rna_weighted"` (or `"pooled"`).
- **`shrinkage`:** `"empirical_bayes"` shrinks noisy per-lane estimates toward the pooled profile when individual lanes contain few empty droplets.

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

ambient = estimate_adt_ambient_per_sample(
    lanes,
    adt_features=adt_names,
    index_key="lane",
    method="scar",
    shrinkage="empirical_bayes",
)
```

## Working with native `MuData`, partial panels, and RNA-only donors

When RNA and protein counts are stored in a `MuData` object, or when donors in an atlas have overlapping antibody panels or RNA-only profiles, register the container with {meth}`~hdprovi.HDProVI.setup_mudata` and pass `measured_proteins_by_sample`. This dictionary maps each donor ID to its measured antibody names, using `[]` for RNA-only donors.

HDProVI excludes unmeasured proteins from both the encoder and the likelihood and automatically steps down each sample's noise model from `ambient_isotype` → `ambient` → `rna_only`:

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
```

After training, we can inspect masked or imputed protein decompositions, or write HDProVI outputs directly into standard `MuData` modality slots using {meth}`~hdprovi.HDProVI.populate_adata`:

```python
# impute_unmeasured=False (default) returns NaN for unmeasured donor-protein pairs;
# pass impute_unmeasured=True to inspect model-imputed native protein counts.
decomp_masked = model.get_protein_noise_decomposition(mdata, n_draws=10, impute_unmeasured=False)
decomp_imputed = model.get_protein_noise_decomposition(mdata, n_draws=10, impute_unmeasured=True)

# Writes X_hdprovi_u / X_hdprovi_z to mdata.obsm, AND populates modality-local
# mdata["prot"].layers["hdprovi_native"], layers["hdprovi_positive_prob"],
# var["hdprovi_is_isotype"], and obs["hdprovi_ambient_burden"] / ["hdprovi_nonspecific_h"].
model.populate_adata(mdata)
```

## Integrating with the scverse ecosystem

Because {meth}`~hdprovi.HDProVI.populate_adata` writes denoised protein counts to `mdata["prot"].layers["hdprovi_native"]` and positivity probabilities to `mdata["prot"].layers["hdprovi_positive_prob"]`, downstream scverse tools can operate directly on the same `MuData` container:

- **Protein-verified cell–cell communication (`LIANA+` + `bionty`):** Standardize antibody symbols to HGNC or UniProt names via `bionty.Protein`, filter putative receptors using `hdprovi_positive_prob`, and pass `mdata["prot"].layers["hdprovi_native"]` alongside RNA ligand–receptor scores in `liana`.
- **Tri-modal TCR/BCR + CITE-seq (`scirpy`):** Store immune repertoires in a third modality (`MuData({"rna": rna, "prot": prot, "airr": airr})`), register `rna` and `prot` with `HDProVI.setup_mudata()`, and compute UMAP embeddings and Leiden clusters from `mdata.obsm["X_hdprovi_u"]` to overlay clonotypes and group `ir.tl.alpha_diversity()`.
- **GPU graph acceleration (`rapids-singlecell`):** For atlases with >100k cells, run `rsc.pp.neighbors(adata, use_rep="X_hdprovi_u")` and `rsc.tl.umap(adata)` on an `AnnData` object, or on `mdata["rna"]` after copying `mdata["rna"].obsm["X_hdprovi_u"] = mdata.obsm["X_hdprovi_u"]`.
- **Spatial CITE-seq (`SpatialData` / `squidpy`):** Fit HDProVI to `sdata.tables["table"]` with slide or capture region as `sample_key`, cluster cells on `X_hdprovi_u`, and run `sq.gr.spatial_neighbors()` followed by `sq.gr.nhood_enrichment()` on the resulting clusters.
- **RNA-only reference queries (`cellxgene-census`):** Retrieve an RNA-only query `AnnData` from `cellxgene-census` and project it onto a trained CITE-seq HDProVI reference using the surgical query workflow below.

## Mapping new query donors and checking OOD support

We use surgical query mapping (`ArchesMixin`) to project new full CITE-seq, partial-panel, or RNA-only donors onto a trained HDProVI reference without modifying reference weights or reference sample embeddings.

During transfer, {meth}`~hdprovi.HDProVI.load_query_data` enforces exact 1-to-1 loading of every reference encoder and decoder weight, including Layer-2 `EncoderXU_TotalVI` residual blocks and optional `rna_ambient_profile.json` sidecars. You can also apply a reference {class}`~hdprovi.WholeTranscriptomeDecoder` directly to mapped queries via `wt_decoder.predict(query_full, model=q_model)`.

After training the lightweight query adapter, {meth}`~hdprovi.HDProVI.get_query_ood_diagnostics` computes three out-of-distribution (OOD) metrics per cell:

- **`is_ood`:** Boolean flag marking query cells farther from the reference in `u` than 95% of reference cells are from one another (`distance_ratio > 1.0`).
- **`distance_ratio`:** Normalized distance (`knn_distance_to_ref / ref_threshold`) relative to the reference 95th-percentile kNN cutoff.
- **`support_tier`:** Classifies cells as `"in_support"` (`<= 1.0`), `"moderate_shift"` (`(1.0, 1.5]`), or `"severe_ood"` (`> 1.5`), distinguishing mild cross-study protocol shifts from genuinely unseen populations.

We align query features and categories to the reference, instantiate and train the query model, and compute OOD diagnostics:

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

Below, we project two held-out Mulè PBMC donors (`d201`, `d256`) onto an 18-donor reference, first with full CITE-seq data and then as RNA-only queries. The left panel overlays query cells on the reference `u` PCA colored by `support_tier`; the right panel compares `distance_ratio` across modalities relative to the `1.0` (`in_support`) and `1.5` (`severe_ood`) cutoffs:

```{figure} ../_static/user_guide/query_ood.png
:alt: Held-out Mulè PBMC query donors projected onto reference u PCA colored by support_tier on the left, and distance_ratio boxplots comparing CITE-seq vs RNA-only queries on the right.
:width: 100%

Surgical query mapping of held-out Mulè PBMC donors (`d201`, `d256`) onto an 18-donor HDProVI reference trained with 15% modality dropout. Left: query cells on reference `u` PCA colored by `support_tier`. Right: `distance_ratio` distributions for full CITE-seq versus RNA-only queries.
```

### What we observe

Because HDProVI trains `qu` with **15% modality dropout**, full CITE-seq and RNA-only queries map onto the same `u` manifold with closely matched OOD distributions:

- **Full CITE-seq query:** `91.8%` `in_support`, `7.0%` `moderate_shift`, and `1.1%` `severe_ood` (`8.2%` total `is_ood`).
- **RNA-only query (same cells):** `88.5%` `in_support`, `10.2%` `moderate_shift`, and `1.3%` `severe_ood` (`11.5%` total `is_ood`).

```{note}
Keep two guidelines in mind when evaluating query diagnostics:

- **Compare OOD distances within each modality:** Even with modality dropout, assess OOD distributions separately for CITE-seq and RNA-only queries. When paired CITE-seq and RNA-only queries are available, run {func}`~hdprovi.evaluate_modality_alignment` to quantify FOSCTTM and `||u_CITE - u_RNA||_2` directly.
- **Unseen batch, panel, or label categories:** Unseen query categories are mapped to a reference fallback with a warning, and the original labels are preserved in `obs[col + "_query"]`.
```

## Saving, reloading, and loading from `scvi.hub`

{meth}`~hdprovi.HDProVI.save` writes checkpoint sidecar files (`hdprovi_meta.json`, `ambient_profile.json`, optional `rna_ambient_profile.json`, `sample_protein_mask.npz`, and `ref_u_posterior.npy`) alongside `model.pt`. These sidecars are also embedded inside `model.pt`, ensuring that query mapping and OOD diagnostics reproduce identically whether loaded locally or from Hugging Face Hub via `scvi.hub`.

You can save and reload local checkpoints directly, including earlier checkpoint versions. Save and load a {class}`~hdprovi.WholeTranscriptomeDecoder` independently through its own `.save()` and `.load()` methods:

```python
model.save("my_hdprovi_model", overwrite=True, save_anndata=True)
reloaded = HDProVI.load("my_hdprovi_model")
```

To download a published HDProVI model from Hugging Face Hub via `scvi.hub`, use {meth}`~hdprovi.HDProVI.from_hub`:

```python
hub_model = HDProVI.from_hub("org/my-hdprovi-reference", adata=adata)
```

## Next steps

- **[Reading the outputs](outputs.md):** Inspect returned keys for `evaluate_modality_alignment()`, `latent_active_units()`, and all diagnostic flags.
- **[Hyperparameter tuning](autotune.md):** Run Ray Tune sweeps on `AnnData` or `MuData` while forwarding ambient profiles and partial-panel masks.
- **[Cohort statistics & DE](cohort_and_de.md):** Run donor-level inference on multi-donor cohorts.
