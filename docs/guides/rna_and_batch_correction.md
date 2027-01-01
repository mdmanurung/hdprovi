# RNA denoising, whole-transcriptome decoding & batch correction

Extend a 4,000-HVG {class}`~hdprovi.HDProVI` fit to remove ambient RNA, decode all expressed genes post-fit, compute sparsity-preserving batch-corrected counts, and audit gene-level dispersion without altering the core latent space `u`.

## Ambient RNA estimation and denoising

When unfiltered droplet matrices are available, estimate ambient RNA across the **full raw transcriptome** with {func}`~hdprovi.preprocessing.estimate_rna_ambient` (single lane) or {func}`~hdprovi.preprocessing.estimate_rna_ambient_per_sample` (multiple lanes) so ambient mass scales accurately when projected onto the 4,000 training HVGs. Pass `rna_ambient_profile` into {class}`~hdprovi.HDProVI`, train, and inspect denoised readouts via {meth}`~hdprovi.HDProVI.get_rna_posterior`:

```python
from hdprovi import HDProVI, estimate_rna_ambient_per_sample

rna_lanes = {
    lane: {
        "raw_counts": raw.X,
        "raw_barcodes": raw.obs_names.to_numpy(),
        "cell_barcodes": cells.obs_names.to_numpy(),
        "gene_names": raw.var_names.tolist(),
        "gene_ids": raw.var["gene_ids"].tolist(),  # optional Ensembl IDs
    }
    for lane, (raw, cells) in [("batch_0", (raw_b0, cells_b0)), ("batch_1", (raw_b1, cells_b1))]
}
rna_ambient = estimate_rna_ambient_per_sample(
    rna_lanes, index_key="batch", min_empty_counts=10, min_empty_droplets=50
)

HDProVI.setup_anndata(
    adata_hvg, layer="counts", protein_expression_obsm_key="protein",
    sample_key="donor", batch_key="batch",
)
model = HDProVI(
    adata_hvg, sample_key="donor", ambient_profile=adt_ambient,
    isotype_names=isotype_names, rna_ambient_profile=rna_ambient,
)
model.train()

rna_post = model.get_rna_posterior(adata_hvg, gene_list=["CD3D", "MS4A1", "LYZ", "HBB"])
counts_denoised, ambient_fraction = rna_post["counts_denoised"], rna_post["ambient_fraction"]
```

Key {meth}`~hdprovi.HDProVI.get_rna_posterior` readouts are `counts_denoised` (observed counts gated by `native_share >= 0.5`), `ambient_clean` (soft expected native counts), `native_share`, `ambient_burden`, `ambient_fraction`, and Gamma-Poisson rate summaries (`mean`, `lower`, `upper`, `log_mean`, `log_sd`, `prior_conflict`). On PBMCs, verify that `counts_denoised` suppresses contaminants such as `HBB` while preserving lineage markers (`CD3D`, `MS4A1`, `LYZ`).

## Whole-transcriptome decoding post-fit

To denoise expressed genes outside the 4,000 HVGs without retraining `HDProVI`, fit a {class}`~hdprovi.WholeTranscriptomeDecoder` on the frozen donor-aware latent space `z` with {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder`. Calling `.predict()` streams `O(nnz)` sparse outputs with exact zero preservation (`nnz <= nnz(X)`) and optional sparse normalization, and `.save()` persists the decoder independently:

```python
wt_decoder = model.fit_whole_transcriptome_decoder(
    adata_full,  # full-transcriptome AnnData or MuData (never mutated)
    layer="counts",
    rna_ambient_profile=rna_ambient,  # optional whole-transcriptome ambient profile
    min_cells=10, epochs=80,
)
wt_pred = wt_decoder.predict(
    adata_full, layer="counts", compute_batch_corrected=True,
    normalization="scran_logcounts",  # or "counts" (default), "pf_log1p_pf", "log1p_cp10k"
)
rna_denoised_csr = wt_pred["counts_denoised"]  # scipy.sparse.csr_matrix, nnz <= nnz(X)
rna_bc_csr = wt_pred["bc_ratio"]               # sparsity-preserving batch-corrected CSR
wt_decoder.save("my_wt_decoder", overwrite=True)
```

```{tip}
By default, `wt_decoder.predict()` uses `outputs="sparse", return_sparse=True` to keep whole-transcriptome outputs compact in RAM. For dense decoder expectations on a curated gene panel, pass `outputs="all"` (or `outputs=["posterior", "bc_decoder"]`) with `genes=[...]`.
```

## Sparsity-preserving batch correction

Call {meth}`~hdprovi.HDProVI.get_batch_corrected_counts` to align RNA and protein expression across batches for visualization and exploration. Leaving `ref_batch=None` (default) aligns to a geometric-mean reference across batches (for proteins, only batches measuring each antibody contribute); pass a named `ref_batch` to align to one batch. Choose `mode="ratio"` (default; rescales non-zero counts, preserving exact zeros and returning a sparse `csr_matrix` for RNA and a `DataFrame` for proteins) or `mode="decoder"` (dense counterfactual decoder expectations for small marker panels):

```python
bc = model.get_batch_corrected_counts(adata_hvg, mode="ratio", ref_batch=None)
rna_bc_sparse, adt_bc = bc["rna"], bc["protein"]

bc_scran = model.get_batch_corrected_counts(
    adata_hvg, mode="ratio", normalization="scran_logcounts"  # or "pf_log1p_pf", "log1p_cp10k"
)
bc_dense = model.get_batch_corrected_counts(adata_hvg, mode="decoder", ref_batch=None)
```

Under `mode="ratio"` and sparse {meth}`~hdprovi.WholeTranscriptomeDecoder.predict` outputs, three zero-preserving RNA normalizations are available (also callable standalone via {func}`~hdprovi.compute_scran_size_factors` and {func}`~hdprovi.normalize_sparse_counts`):

- **`"scran_logcounts"`:** Pooling-deconvolution `log1p(X / sf)`; recommended default for comparing expression magnitudes across heterogeneous lineages.
- **`"pf_log1p_pf"`:** Proportional fitting $\rightarrow$ `log1p` $\rightarrow$ proportional fitting; fast `O(nnz)` normalization suited to embedding and kNN exploration.
- **`"log1p_cp10k"`:** Standard library-size-scaled `log1p(1e4 * X / lib)` baseline.

```{note}
Apply `scran_logcounts` or `pf_log1p_pf` **post-hoc only**; never pass scran size factors to `HDProVI.setup_anndata(size_factor_key=...)`. Replacing observed cell library sizes with compositional size factors degrades Negative Binomial total-count reconstruction and latent separation.
```

```{warning}
Use batch-corrected counts for UMAPs, heatmaps, clustering, and visual RNA–ADT checks—**not** for formal DE or de novo gene–gene coexpression. For formal donor-level DE (`edgeR` QL, `PyDESeq2`, `dreamlet`), test raw integer RNA counts (`~ batch + condition`) and raw ADT counts (`obsm["protein_raw"]`, `~ batch + mean_log_ambient_burden + condition`) exported via {meth}`~hdprovi.HDProVI.export_pseudobulk`, reserving `layers["rna_ambient_clean"]` for effect sizes and ambient diagnostics. Because dense decoder expectations share a low-dimensional bottleneck `z`, compute gene–gene coexpression on raw counts or within-cell-type pseudobulk summaries instead.
```

## Cell-level RNA dispersion diagnostics

Call {meth}`~hdprovi.HDProVI.get_rna_dispersion_diagnostics` to inspect learned cell-level Negative Binomial inverse dispersion (`theta_cell`), rank overdispersion (`bimodality_score`), and flag highly heterogeneous or bursty transcripts (`high_heterogeneity_flag`):

```python
disp = model.get_rna_dispersion_diagnostics(adata_hvg, min_mean=0.05)
high_het_genes = disp.index[disp["high_heterogeneity_flag"]].tolist()
```

```{warning}
- **Clonal spikes:** Extreme single-clone spikes (e.g., plasma-cell immunoglobulins) can be heavily shrunk; set `HDProVI(..., rna_dispersion_floor=...)` to lower-bound `theta_cell` and inspect `get_rna_posterior()["prior_conflict"]` alongside raw counts.
- **Not donor-level biological dispersion:** `theta_cell` measures within-state cell-to-cell variance only; always let `edgeR` QL, `PyDESeq2`, or `dreamlet` estimate biological dispersion from donor replicates.
```

## Next steps

- **[Cohort statistics & DE](cohort_and_de.md):** Pass `adata_full` and `wt_decoder` into {meth}`~hdprovi.HDProVI.export_pseudobulk`.
- **[MuData, partial panels & query mapping](mudata_and_query.md):** Apply a saved {class}`~hdprovi.WholeTranscriptomeDecoder` to mapped query donors.
- **[Reading the outputs](outputs.md):** Review units, shapes, and flags across RNA and protein outputs.
