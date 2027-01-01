# MuData, partial panels & query mapping

Extend HDProVI to multi-lane cohorts, native `MuData` containers, partial antibody panels, RNA-only donors, scverse workflows, surgical query mapping, and `scvi.hub` checkpoints.

## Per-lane ambient profiles

Wrap each lane's raw droplets in {class}`~hdprovi.LaneAmbientInput` and call {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample`. HDProVI enforces strict sample or lane matching and never silently broadcasts one lane's profile onto another.

- **`index_key`:** `"sample"` for one donor per lane, or `"lane"` for hashed multi-donor lanes.
- **`method` and `missing_lane_fallback`:** `"scar"` (default, whole-transcriptome empty droplets) or `"umi_window"` (ADT-only droplets). If some lanes lack raw droplets, compute RNA proxies with {func}`~hdprovi.preprocessing.compute_lane_rna_profiles` and set `missing_lane_fallback="rna_weighted"` (or `"pooled"`).
- **`shrinkage`:** `"empirical_bayes"` shrinks noisy estimates from low-droplet lanes toward the pooled profile.

```python
from hdprovi import LaneAmbientInput, estimate_adt_ambient_per_sample

lanes = {
    "lane_1": LaneAmbientInput(
        raw_counts=raw_1.X, raw_barcodes=raw_1.obs_names.to_numpy(),
        cell_barcodes=cells_1.obs_names.to_numpy(), feature_names=raw_1.var_names.tolist(),
        adt_features=adt_names,
    ),
    "lane_2": LaneAmbientInput(
        raw_counts=raw_2.X, raw_barcodes=raw_2.obs_names.to_numpy(),
        cell_barcodes=cells_2.obs_names.to_numpy(), feature_names=raw_2.var_names.tolist(),
        adt_features=adt_names,
    ),
}
ambient = estimate_adt_ambient_per_sample(
    lanes, adt_features=adt_names, index_key="lane", method="scar", shrinkage="empirical_bayes",
)
```

## Native `MuData`, partial panels, and RNA-only donors

Register RNA and protein modalities with {meth}`~hdprovi.HDProVI.setup_mudata` and pass `measured_proteins_by_sample` (mapping each donor ID to its measured antibodies, or `[]` for RNA-only donors). HDProVI excludes unmeasured proteins from the encoder and likelihood and steps each sample down from `ambient_isotype` → `ambient` → `rna_only`:

```python
from hdprovi import HDProVI

HDProVI.setup_mudata(
    mdata, rna_layer="counts", protein_layer="counts",
    sample_key="donor", batch_key="batch",
    modalities={"rna_layer": "rna", "protein_layer": "prot"},
)
model = HDProVI(
    mdata, sample_key="donor", ambient_profile=ambient,
    isotype_names=isotype_names, measured_proteins_by_sample=measured_by_donor,
)
print(model.sample_noise_modes_)
model.train()

# impute_unmeasured=False (default) returns NaN for unmeasured donor-protein pairs
decomp_masked = model.get_protein_noise_decomposition(mdata, n_draws=10, impute_unmeasured=False)
decomp_imputed = model.get_protein_noise_decomposition(mdata, n_draws=10, impute_unmeasured=True)

# Writes X_hdprovi_u / X_hdprovi_z to mdata.obsm, plus mdata["prot"] layers
# ("hdprovi_native", "hdprovi_positive_prob"), var["hdprovi_is_isotype"], and obs burdens
model.populate_adata(mdata)
```

## scverse interoperability

After {meth}`~hdprovi.HDProVI.populate_adata`, downstream scverse tools operate directly on `mdata`:

- **`LIANA+` / `bionty`:** Standardize antibody symbols via `bionty.Protein`, filter receptors on `hdprovi_positive_prob`, and pair `mdata["prot"].layers["hdprovi_native"]` with `liana`.
- **`scirpy`:** Add an `"airr"` modality (`MuData({"rna": rna, "prot": prot, "airr": airr})`), run `setup_mudata()`, and cluster on `mdata.obsm["X_hdprovi_u"]` for `ir.tl.alpha_diversity()`.
- **`rapids-singlecell`:** Run `rsc.pp.neighbors(adata, use_rep="X_hdprovi_u")` and `rsc.tl.umap(adata)` on `AnnData`, or on `mdata["rna"]` after copying `mdata.obsm["X_hdprovi_u"]`.
- **`SpatialData` / `squidpy`:** Fit HDProVI on `sdata.tables["table"]` with slide or region as `sample_key`, cluster on `X_hdprovi_u`, and run `sq.gr.spatial_neighbors()` + `sq.gr.nhood_enrichment()`.
- **`cellxgene-census`:** Fetch an RNA-only query `AnnData` and map it onto a trained CITE-seq reference below.

## Surgical query mapping and OOD diagnostics

Project new CITE-seq, partial-panel, or RNA-only donors onto a frozen reference (`ArchesMixin`) with `prepare_query_anndata` (or `prepare_query_mudata`), {meth}`~hdprovi.HDProVI.load_query_data`, and {meth}`~hdprovi.HDProVI.get_query_ood_diagnostics`. A reference {class}`~hdprovi.WholeTranscriptomeDecoder` also transfers via `wt_decoder.predict(query_full, model=q_model)`.

```python
# Use HDProVI.prepare_query_mudata(q_mdata, ref_model, rna_mod="rna", prot_mod="prot") for MuData
prepared = HDProVI.prepare_query_anndata(query_adata, ref_model)
q_model = HDProVI.load_query_data(prepared, ref_model, ambient_profile=query_ambient)  # omit for RNA-only
q_model.train(max_epochs=25)
ood = q_model.get_query_ood_diagnostics(prepared)
```

`ood` reports three per-cell metrics relative to the reference 95th-percentile kNN distance in `u`:

- **`is_ood`:** `True` when `distance_ratio > 1.0`.
- **`distance_ratio`:** Normalized distance (`knn_distance_to_ref / ref_threshold`).
- **`support_tier`:** `"in_support"` (`<= 1.0`), `"moderate_shift"` (`(1.0, 1.5]`), or `"severe_ood"` (`> 1.5`).

```{note}
- **Compare OOD within each modality:** Evaluate CITE-seq and RNA-only OOD distributions separately; on paired queries, run {func}`~hdprovi.evaluate_modality_alignment` to quantify FOSCTTM and `||u_CITE - u_RNA||_2`.
- **Unseen categories:** Unseen batch, panel, or label categories map to a reference fallback with a warning, preserving original labels in `obs[col + "_query"]`.
```

## Saving, reloading, and `scvi.hub`

{meth}`~hdprovi.HDProVI.save` embeds metadata, ambient profiles, protein masks, and reference `u` posteriors inside `model.pt` alongside sidecar files so local (`HDProVI.load`) and Hugging Face Hub ({meth}`~hdprovi.HDProVI.from_hub`) reloads reproduce query mapping identically. Save and load {class}`~hdprovi.WholeTranscriptomeDecoder` independently via `.save()` and `.load()`.

```python
model.save("my_hdprovi_model", overwrite=True, save_anndata=True)
reloaded = HDProVI.load("my_hdprovi_model")
hub_model = HDProVI.from_hub("org/my-hdprovi-reference", adata=adata)
```

## Next steps

- **[Reading the outputs](outputs.md):** Returned keys for `evaluate_modality_alignment()`, `latent_active_units()`, and diagnostic flags.
- **[Hyperparameter tuning](autotune.md):** Ray Tune sweeps on `AnnData` or `MuData`.
- **[Cohort statistics & DE](cohort_and_de.md):** Donor-level cohort inference.
