# RNA denoising, whole-transcriptome decoding & batch correction

In this guide, we extend a standard HVG-based HDProVI fit to handle four RNA-focused tasks: ambient RNA removal, post-fit whole-transcriptome denoising of non-HVG genes, sparsity-preserving batch correction for both modalities, and gene-level dispersion QC.

We recommend always training the core {class}`~hdprovi.HDProVI` model on **4,000 highly variable genes (HVGs)**. Training directly on 15,000–22,000 expressed genes degrades multi-batch `u` mixing and cell-type purity while multiplying GPU memory usage. The opt-in modules below keep the 4,000-HVG latent space intact while still cleaning ambient RNA and decoding the entire transcriptome.

## Estimating whole-transcriptome ambient RNA

When raw unfiltered droplet matrices are available for each batch or capture lane, we estimate the ambient RNA profile across the **full raw transcriptome** (~30k+ genes) using {func}`~hdprovi.preprocessing.estimate_rna_ambient` (single lane) or {func}`~hdprovi.preprocessing.estimate_rna_ambient_per_sample` (multi-lane). Estimating across all genes preserves exact soup mass scaling when HDProVI projects the profile onto your 4,000 training HVGs.

We start by assembling a per-lane dictionary of raw droplet counts, barcodes, and gene names (optionally including Ensembl `gene_ids` for cross-release matching) and estimating the ambient profile:

```python
from hdprovi import HDProVI, estimate_rna_ambient_per_sample

rna_lanes = {
    "batch_0": {
        "raw_counts": raw_b0.X,
        "raw_barcodes": raw_b0.obs_names.to_numpy(),
        "cell_barcodes": cells_b0.obs_names.to_numpy(),
        "gene_names": raw_b0.var_names.tolist(),
        "gene_ids": raw_b0.var["gene_ids"].tolist(),
    },
    "batch_1": {
        "raw_counts": raw_b1.X,
        "raw_barcodes": raw_b1.obs_names.to_numpy(),
        "cell_barcodes": cells_b1.obs_names.to_numpy(),
        "gene_names": raw_b1.var_names.tolist(),
        "gene_ids": raw_b1.var["gene_ids"].tolist(),
    },
}

rna_ambient = estimate_rna_ambient_per_sample(
    rna_lanes,
    index_key="batch",  # or "sample" / "lane"
    min_empty_counts=10,
    min_empty_droplets=50,
)
```

Next, we register `adata_hvg` with {meth}`~hdprovi.HDProVI.setup_anndata` and pass `rna_ambient_profile=rna_ambient` to {class}`~hdprovi.HDProVI` alongside our ADT `ambient_profile` and `isotype_names` to activate the RT-efficiency-coupled ambient RNA mixture:

```python
HDProVI.setup_anndata(
    adata_hvg,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)
model = HDProVI(
    adata_hvg,
    sample_key="donor",
    ambient_profile=adt_ambient,
    isotype_names=isotype_names,
    rna_ambient_profile=rna_ambient,
)
model.train()
```

With training complete, we call {meth}`~hdprovi.HDProVI.get_rna_posterior` to retrieve both native Gamma-Poisson rate intervals (`mean`, `lower`, `upper`, `log_mean`, `log_sd`, `prior_conflict`) and ambient-clean readouts:

- **`counts_denoised`:** Observed RNA counts gated by `native_share >= 0.5`.
- **`ambient_clean`:** Soft expected native RNA counts after subtracting the ambient component.
- **`native_share`, `ambient_burden`, `ambient_fraction`:** Per-gene native share and per-cell soup summaries.

```python
rna_post = model.get_rna_posterior(adata_hvg, gene_list=["CD3D", "MS4A1", "LYZ", "HBB"])
counts_denoised = rna_post["counts_denoised"]
ambient_fraction = rna_post["ambient_fraction"]
```

As a quick sanity check on PBMCs, inspect `counts_denoised` on a classic ambient contaminant such as `HBB` (which should collapse near zero in lymphoid and myeloid cells) while verifying that lineage markers (`CD3D` in T cells, `MS4A1` in B cells, `LYZ` in monocytes) remain intact.

## Decoding all expressed genes post-fit

Suppose we also want denoised counts for expressed genes outside the 4,000 training HVGs (for example, transcription factors, cytokines, or niche pathway genes). Rather than retraining `HDProVI` on the entire transcriptome, we fit a lightweight {class}`~hdprovi.WholeTranscriptomeDecoder` on the frozen donor-aware latent space `z`.

Internally, {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` trains with an exact zero-skip Negative Binomial loss, shuffled contiguous CSR minibatches, and 10% validation early stopping—denoising all expressed genes quickly without disturbing `u` or ADT denoising:

```python
wt_decoder = model.fit_whole_transcriptome_decoder(
    adata_full,  # full-transcriptome AnnData or MuData (never mutated)
    layer="counts",
    rna_ambient_profile=rna_ambient,  # optional whole-transcriptome ambient profile
    min_cells=10,
    epochs=80,
)
```

Next, we run `.predict()` to stream sparse count-scale outputs in `O(nnz)` memory with exact zero preservation (`nnz <= nnz(X)`), optionally applying exact zero-preserving sparse normalization (`normalization="scran_logcounts"`, `"pf_log1p_pf"`, or `"log1p_cp10k"`), and save the decoder independently of the parent model:

```python
wt_pred = wt_decoder.predict(
    adata_full,
    layer="counts",
    compute_batch_corrected=True,
    normalization="scran_logcounts",  # or "counts" (default), "pf_log1p_pf", "log1p_cp10k"
)
rna_denoised_csr = wt_pred["counts_denoised"]  # scipy.sparse.csr_matrix, nnz <= nnz(X)
rna_bc_csr = wt_pred["bc_ratio"]               # sparsity-preserving batch-corrected CSR

wt_decoder.save("my_wt_decoder", overwrite=True)
```

```{tip}
By default, `wt_decoder.predict()` sets `outputs="sparse", return_sparse=True` so whole-transcriptome matrices stay compact in RAM. When you specifically want dense dropout-imputed decoder expectations for a curated gene panel, pass `outputs="all"` (or `outputs=["posterior", "bc_decoder"]`) together with `genes=[...]`.
```

## Computing sparsity-preserving batch-corrected counts

To harmonize RNA and protein expression across batches for visualization or cross-batch exploration, we call {meth}`~hdprovi.HDProVI.get_batch_corrected_counts`. By default (`ref_batch=None`), HDProVI corrects each modality toward the simplex-renormalized geometric-mean batch reference (preserving total library-size sums), or toward a named reference batch when `ref_batch` is given. For proteins, `"ratio"` factors use conditional foreground native intensity computed strictly over batches that measured each antibody so RNA-only batches never shift stained batches.

Two correction modes are available:

- **`mode="ratio"` (default):** Rescales non-zero observed counts by learned batch ratios, preserving exact zeros and within-cell variance (returns a sparse `csr_matrix` for RNA and a `DataFrame` for proteins).
- **`mode="decoder"`:** Returns smooth, dense counterfactual decoder expectations—best suited for visualizing small marker subsets.

```python
# Sparsity- and variance-preserving correction on count scale (default)
bc = model.get_batch_corrected_counts(adata_hvg, mode="ratio", ref_batch=None)
rna_bc_sparse = bc["rna"]  # scipy.sparse.csr_matrix, exact zeros preserved
adt_bc = bc["protein"]     # cells x proteins DataFrame (decontaminated count scale)

# Exact zero-preserving scran-style log-normalized batch-corrected RNA
bc_scran = model.get_batch_corrected_counts(
    adata_hvg,
    mode="ratio",
    normalization="scran_logcounts",  # or "pf_log1p_pf", "log1p_cp10k"
)

# Dense counterfactual decoder expectations for targeted visualization
bc_dense = model.get_batch_corrected_counts(adata_hvg, mode="decoder", ref_batch=None)
```

### Choosing a sparsity-preserving RNA normalization

Under `mode="ratio"` (and on sparse count readouts from {meth}`~hdprovi.WholeTranscriptomeDecoder.predict`), HDProVI also provides three exact zero-preserving (`O(nnz)`) RNA normalizations—also available directly via {func}`~hdprovi.compute_scran_size_factors` and {func}`~hdprovi.normalize_sparse_counts`:

- **`"scran_logcounts"` (`log1p(X / sf)`):** Pure-Python Lun, Bach & Marioni (2016) pooling-deconvolution size factors. Strongly reduces PC1 library-size confounding (over 3-fold on human PBMCs compared with `log1p_cp10k`) while preserving unbiased expression magnitudes across cell types with asymmetric transcriptional bursts. Best default when comparing gene expression magnitudes across heterogeneous lineages.
- **`"pf_log1p_pf"`:** Proportional fitting $\rightarrow$ `log1p` $\rightarrow$ proportional fitting (Booeshaghi et al. 2022 / `scclr`). Instant `O(nnz)` runtime with strong kNN separation and depth suppression, but double row-sum rescaling can distort null housekeeping fold-changes when one population undergoes a large expression burst—best reserved for fast embedding/kNN exploration.
- **`"log1p_cp10k"`:** Standard library-size-scaled `log1p(1e4 * X / lib)` baseline.

```{note}
Apply `scran_logcounts` or `pf_log1p_pf` strictly **post-hoc** on count-scale readouts—do **not** pass scran size factors into `HDProVI.setup_anndata(size_factor_key=...)` during model training. Because HDProVI's Negative Binomial decoder uses simplex `softmax` gene scales, replacing observed cell library sizes with compositional size factors penalizes total-count reconstruction and degrades training ELBO and latent cell-type separation.
```

```{warning}
Use batch-corrected counts for cross-batch UMAPs, heatmaps, clustering, and RNA–ADT visual checks—**not** for formal hypothesis testing or de novo gene–gene coexpression discovery.

- **Formal donor-level DE (`edgeR` QL, `PyDESeq2`, `dreamlet`):** Test raw integer RNA counts (`.X` / `layers["counts"]`) with `~ batch + condition` via {meth}`~hdprovi.HDProVI.export_pseudobulk` (use `layers["rna_ambient_clean"]` for ambient-clean effect sizes and soup diagnostics rather than feeding float counts into NB GLMs; test raw ADT `obsm["protein_raw"]` with `~ batch + mean_log_ambient_burden + condition`).
- **Gene–gene coexpression:** Dense VAE decoder expectations share a low-dimensional bottleneck (`z`), which can induce spurious correlations between independent genes; compute coexpression on raw counts or within-cell-type pseudobulk/metacell summaries instead.
```

## Auditing cell-level RNA dispersion

Finally, {meth}`~hdprovi.HDProVI.get_rna_dispersion_diagnostics` inspects each gene's learned cell-level Negative Binomial inverse dispersion to surface bimodal, bursty, or sub-state-variable transcripts. It returns a per-gene `DataFrame` with six columns:

- **`theta_cell` & `overdispersion`:** Learned inverse dispersion $\theta_g$ and its reciprocal $1/\theta_g$ (smaller `theta_cell` indicates stronger cell-to-cell variance beyond Poisson noise).
- **`mean_count` & `shrinkage_weight`:** Mean observed count and the typical Gamma-Poisson shrinkage factor toward the decoder prior.
- **`bimodality_score` & `high_heterogeneity_flag`:** Rank score and boolean flag highlighting highly overdispersed genes worth checking alongside raw counts.

```python
disp = model.get_rna_dispersion_diagnostics(adata_hvg, min_mean=0.05)
high_het_genes = disp.index[disp["high_heterogeneity_flag"]].tolist()
```

Inspect `high_het_genes` to identify genes with strong sub-state heterogeneity or rare clonal spikes (such as plasma-cell immunoglobulin heavy/light chains) where raw counts should be viewed alongside shrunk posterior rates.

```{warning}
Keep two statistical limits in mind when interpreting `theta_cell`:

- **Clonal expression spikes:** In tissues containing extreme single-clone spikes (such as plasma-cell immunoglobulin transcripts), Gamma-Poisson shrinkage can pull counts sharply downward. Opt in to `HDProVI(..., rna_dispersion_floor=...)` to place a smooth lower bound on `theta_cell`, and always check `get_rna_posterior()["prior_conflict"]` alongside raw counts.
- **Not a substitute for donor-level dispersion:** `theta_cell` captures residual within-state cell variance and excludes donor-to-donor biological variance. Always let `edgeR` QL, `PyDESeq2`, or `dreamlet` estimate biological dispersion from donor replicates.
```

## Next steps

- **[Cohort statistics & DE](cohort_and_de.md):** Pass `adata_full` and `wt_decoder` into {meth}`~hdprovi.HDProVI.export_pseudobulk` for whole-transcriptome donor-level DE.
- **[MuData, partial panels & query mapping](mudata_and_query.md):** Apply a trained {class}`~hdprovi.WholeTranscriptomeDecoder` directly to mapped query donors.
- **[Reading the outputs](outputs.md):** Review units, shapes, and flags across all RNA and protein outputs.
