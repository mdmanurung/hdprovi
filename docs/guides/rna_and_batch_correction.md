# RNA denoising, whole-transcriptome decoding & batch correction

Train {class}`~hdprovi.HDProVI` on 4,000 highly variable genes (HVGs) to keep `u` batch mixing, cell-type purity, ADT quality, and GPU memory optimal. When you also need ambient RNA removal, denoised non-HVG genes, sparsity-preserving batch-corrected counts, or cell-level RNA dispersion QC, use the opt-in RNA workflow below.

## 1. Whole-transcriptome ambient RNA estimation

Estimate an ambient RNA profile across the **full raw transcriptome** (~30k+ genes) using {func}`~hdprovi.preprocessing.estimate_rna_ambient` (single lane) or {func}`~hdprovi.preprocessing.estimate_rna_ambient_per_sample` (multi-batch / multi-lane). Estimating on the full transcriptome preserves exact soup mass scaling when {class}`~hdprovi.HDProVI` automatically projects the profile onto your 4,000 HVGs:

```python
from hdprovi import HDProVI, estimate_rna_ambient_per_sample

rna_lanes = {
    "batch_0": {
        "raw_counts": raw_b0.X,
        "raw_barcodes": raw_b0.obs_names.to_numpy(),
        "cell_barcodes": cells_b0.obs_names.to_numpy(),
        "gene_names": raw_b0.var_names.tolist(),
        "gene_ids": raw_b0.var["gene_ids"].tolist(),  # optional Ensembl IDs for cross-release matching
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

Pass `rna_ambient_profile=rna_ambient` to {class}`~hdprovi.HDProVI` alongside your ADT `ambient_profile` and `isotype_names` to enable the opt-in RT-efficiency-coupled ambient RNA mixture:

```python
model = HDProVI(
    adata_hvg,
    sample_key="donor",
    ambient_profile=adt_ambient,
    isotype_names=isotype_names,
    rna_ambient_profile=rna_ambient,
)
model.train()
```

{meth}`~hdprovi.HDProVI.get_rna_posterior` then returns both native Gamma-Poisson rate intervals (`mean`, `lower`, `upper`, `log_mean`, `log_sd`, `prior_conflict`) and ambient-clean count readouts (`counts_denoised` gated at `native_share >= 0.5`, soft `ambient_clean`, `native_share`, `ambient_burden`, and `ambient_fraction`):

```python
rna_post = model.get_rna_posterior(adata_hvg, gene_list=["CD3D", "MS4A1", "LYZ", "HBB"])
counts_denoised = rna_post["counts_denoised"]
ambient_fraction = rna_post["ambient_fraction"]
```

## 2. Post-fit whole-transcriptome RNA decoding (sparse CSR)

To denoise **all expressed genes** (including non-HVGs) without retraining `HDProVI` on 20,000+ genes, fit a lightweight {class}`~hdprovi.WholeTranscriptomeDecoder` on the frozen `z` latent space via {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` (trained with an exact zero-skip NB NLL, shuffled contiguous CSR minibatches, and 10% validation early stopping for ~2–4.5× faster convergence without overfitting):

```python
wt_decoder = model.fit_whole_transcriptome_decoder(
    adata_full,  # full-transcriptome AnnData or MuData (never mutated)
    layer="counts",
    rna_ambient_profile=rna_ambient,  # optional whole-transcriptome profile
    min_cells=10,
    epochs=80,
)

# Default outputs="sparse", return_sparse=True streams in O(nnz) RAM with exact zero preservation
wt_pred = wt_decoder.predict(
    adata_full,
    layer="counts",
    compute_batch_corrected=True,
)
rna_denoised_csr = wt_pred["counts_denoised"]  # scipy.sparse.csr_matrix, nnz <= nnz(X)
rna_bc_csr = wt_pred["bc_ratio"]               # sparsity-preserving batch-corrected CSR

# Save and reload independently of the parent model
wt_decoder.save("my_wt_decoder", overwrite=True)
```

Pass `outputs="all"` (or an explicit list such as `outputs=["posterior", "bc_decoder"]`) with `genes=[...]` when you specifically want dense dropout-imputed decoder expectations for a target gene panel.

## 3. Sparsity-preserving batch-corrected RNA & protein counts

{meth}`~hdprovi.HDProVI.get_batch_corrected_counts` corrects both modalities against the simplex-renormalized geometric-mean batch reference (default `ref_batch=None`, preserving library-size sums) or a named reference batch; protein `"ratio"` factors use conditional foreground native intensity computed strictly over batches that measure each protein so RNA-only batches never shift stained batches:

```python
# Default mode="ratio": variance- and sparsity-preserving (returns CSR RNA + DataFrame protein)
bc = model.get_batch_corrected_counts(adata_hvg, mode="ratio", ref_batch=None)
rna_bc_sparse = bc["rna"]    # scipy.sparse.csr_matrix, exact zeros preserved
adt_bc = bc["protein"]       # cells x proteins DataFrame

# Smooth dense counterfactual decoder expectations (for visualization of small gene subsets)
bc_dense = model.get_batch_corrected_counts(adata_hvg, mode="decoder", ref_batch=None)
```

Use batch-corrected counts for cross-batch UMAPs, heatmaps, clustering, and RNA–ADT correlation. For **frequentist donor-level pseudobulk DE** (`edgeR` QL, `PyDESeq2`, `dreamlet`), test **raw integer RNA counts** (`.X` / `layers["counts"]`) with `~ batch + condition` via {meth}`~hdprovi.HDProVI.export_pseudobulk` (use `layers["rna_ambient_clean"]` for ambient-clean effect sizes and soup diagnostics rather than feeding float counts into NB GLMs; test raw ADT `obsm["protein_raw"]` with `~ batch + mean_log_ambient_burden + condition`).

## 4. RNA dispersion heterogeneity diagnostics

{meth}`~hdprovi.HDProVI.get_rna_dispersion_diagnostics` summarizes each gene's learned cell-level Negative Binomial inverse dispersion `theta_cell` to surface bimodal, bursty, or sub-state-variable genes and quantify Gamma-Poisson posterior shrinkage:

```python
disp = model.get_rna_dispersion_diagnostics(adata_hvg, min_mean=0.05)
high_het_genes = disp.index[disp["high_heterogeneity_flag"]].tolist()
```

- **Clonal-spike protection**: On tissues with extreme single-clone RNA spikes (such as plasma-cell immunoglobulin genes), opt in to `HDProVI(..., rna_dispersion_floor=...)` to place a smooth lower bound on `theta_cell`, and always check `get_rna_posterior()["prior_conflict"]`.
- **Do not substitute `theta_cell` into pseudobulk DE**: `theta_cell` measures residual within-state cell variance and excludes donor-to-donor biological variance; let `edgeR` QL or `PyDESeq2` estimate donor-level dispersion from sample replicates.
