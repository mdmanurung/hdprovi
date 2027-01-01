# Multi-donor denoising & QC (PBMC walkthrough)

This walkthrough covers HDProVI's multi-donor CITE-seq workflow—model fitting, protein denoising, compound gating, executable diagnostics, and decontamination summaries—using the public human PBMC cohort of Mulè et al. {cite:p}`Mule_2022` as an example dataset.

## Model setup and training

Estimate an empty-droplet `ambient_profile` with {func}`~hdprovi.preprocessing.estimate_adt_ambient` (or {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample` when profiles differ across lanes), register raw RNA and protein counts via {meth}`~hdprovi.HDProVI.setup_anndata`, and train {class}`~hdprovi.HDProVI` with `protein_noise_model="ambient_isotype"` (default 150 epochs, 100-epoch KL warm-up, and 15% encoder modality dropout):

```python
from hdprovi import HDProVI

isotypes = ["MouseIgG1kappaisotype_PROT", "MouseIgG2akappaisotype_PROT",
            "Mouse IgG2bkIsotype_PROT", "RatIgG2bkIsotype_PROT"]
HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="sample", batch_key="batch")
model = HDProVI(
    adata, sample_key="sample", protein_noise_model="ambient_isotype",
    ambient_profile=ambient_profile, isotype_names=isotypes,
)
model.train()
```

```{tip}
Pass `unstained_key=...` to `setup_anndata()` to anchor known unstained control cells to zero native signal during training, and pass `max_adt_umi=...` to {func}`~hdprovi.preprocessing.estimate_adt_ambient` to exclude upper-tail antibody aggregates from empty droplets.
```

## Denoising, UMAP, and compound gating

Extract cell-state latents `u` ({meth}`~hdprovi.HDProVI.get_latent_representation`), count-scale denoised `native_posterior` and `positive_probability` ({meth}`~hdprovi.HDProVI.get_protein_noise_decomposition`), and discrete calls ({meth}`~hdprovi.HDProVI.gate_proteins`)—or call {meth}`~hdprovi.HDProVI.populate_adata` to store all four on `adata` in one step—then compare raw and denoised counts on the Scanpy UMAP of `u`:

```python
import numpy as np
import scanpy as sc

u = model.get_latent_representation(adata)
decomp = model.get_protein_noise_decomposition(adata, n_draws=10)
native_post = decomp["native_posterior"]  # sharpest count-scale denoised readout
pos_prob = decomp["positive_probability"]
calls = model.gate_proteins(adata, threshold=0.5, min_native_counts=3.0, n_draws=10)
adata.obsm["X_hdprovi_u"] = u
sc.pp.neighbors(adata, use_rep="X_hdprovi_u", n_neighbors=15)
sc.tl.umap(adata)
markers = ["CD57_PROT", "CD163_PROT", "CD19_PROT", "CD16_PROT"]
for prot in markers:
    adata.obs[f"{prot}_raw"] = np.log1p(adata.obsm["protein"][prot].to_numpy())
    adata.obs[f"{prot}_denoised"] = np.log1p(native_post[prot].to_numpy())
sc.pl.umap(adata, color=[f"{p}_raw" for p in markers] + [f"{p}_denoised" for p in markers], ncols=4)
```

```{figure} ../_static/user_guide/pbmc_umap_before_after.png
:alt: Two-row PBMC UMAP comparing raw log1p ADT counts (top) against HDProVI denoised log1p native_posterior counts (bottom) for four surface markers.
:width: 100%

Raw `log1p(ADT)` counts (top) versus denoised `log1p(native_posterior)` counts (bottom) on the same PBMC UMAP using a shared color scale per marker.
```

To suppress trace off-lineage positives on high-background panels, pair the probability threshold with biological effect-size guards in {meth}`~hdprovi.HDProVI.gate_proteins`:

```python
calls = model.gate_proteins(adata, threshold=0.5, min_native_counts=3.0, min_fold_over_background=2.0, n_draws=5)
gated_counts = native_post * calls.fillna(False).to_numpy(dtype=float)
```

```{tip}
On high-background panels, tighten binary calls with `gate_proteins(..., min_native_counts=1.0, min_fold_over_background=2.0)`. On shallow panels with dim biological markers, start with the pure Bayes threshold (`min_native_counts=0.0`, `min_fold_over_background=None`) to avoid discarding dim positives.
```

## Executable model diagnostics

Run {meth}`~hdprovi.HDProVI.run_diagnostics` to audit protein signal health (preserving rare-population markers), ambient and isotype calibration, RNA–protein concordance, latent disentanglement, and donor posterior predictive checks (PPC), then render the summary with {func}`~hdprovi.plot_diagnostic_report`:

```python
from hdprovi import plot_diagnostic_report

marker_pairs = {
    "CD3_PROT": "CD3D", "CD19_PROT": "MS4A1", "CD14_PROT": "CD14",
    "CD8_PROT": "CD8A", "CD4_PROT": "CD4", "CD16_PROT": "FCGR3A", "CD56_PROT": "NCAM1",
}
report = model.run_diagnostics(adata, cell_type_key="celltypist", marker_pairs=marker_pairs, n_draws=5)
print(report.to_markdown())
fig = plot_diagnostic_report(report, save_path="diagnostics.png")
```

```{figure} ../_static/user_guide/diagnostics.png
:alt: Diagnostic summary showing per-antibody native-signal share on the left and a donor-level posterior predictive check scatter on the right.
:width: 100%

Diagnostic report displaying per-antibody native-signal share with pass/warn/fail flags (left) and donor-level posterior predictive check comparing fitted and observed donor means (right).
```

```{note}
Always inspect `report.switched_off_proteins` against raw ADT counts before concluding that a flagged protein is biologically absent. Plotting helpers import `matplotlib` lazily; install `hdprovi[plots]` if needed ([installation](../installation.md)).
```

## Pre- vs. post-decontamination summaries

Summarize removed counts per antibody, cell, and sample with {meth}`~hdprovi.HDProVI.get_decontamination_diff`, add per-cell summary columns to `adata.obs` via {meth}`~hdprovi.HDProVI.add_decontamination_diff`, and plot with {func}`~hdprovi.plot_decontamination_diff`:

```python
from hdprovi import plot_decontamination_diff

diff = model.get_decontamination_diff(adata, group_key=None, n_draws=5)
model.add_decontamination_diff(adata, inplace=True)  # adds hdprovi_* columns to adata.obs
fig = plot_decontamination_diff(
    diff["feature_diff"], diff["cell_diff"],
    sample_ids=adata.obs["sample"].astype(str).to_numpy(), num_features=12, save_path="decontamination_diff.png",
)
```

```{figure} ../_static/user_guide/decontamination_diff.png
:alt: Decontamination summary showing denoised versus raw antibody count sums on the left and per-sample percent ADT removed boxplots on the right.
:width: 100%

Decontamination summary comparing `log1p` denoised native sums against raw ADT sums per antibody (left) and per-cell percent ADT counts removed across samples (right).
```

```{warning}
Background removal is stronger on unstained control cells included during training than on held-out unstained cells, where residual counts remain higher for abundant ubiquitous markers. Register known unstained controls via `unstained_key`, or calibrate held-out uncertainty intervals with {func}`~hdprovi.calibrate_protein_intervals`.
```

## Next steps

- **[RNA denoising & batch correction](rna_and_batch_correction.md):** Add ambient RNA removal, sparse whole-transcriptome decoding, and sparsity-preserving batch correction.
- **[Cohort statistics & DE](cohort_and_de.md):** Run donor-level differential abundance, sample-cloud MDS/PERMANOVA, `PyDESeq2` pseudobulk DE, and multi-seed stability checks.
- **[Reading the outputs](outputs.md):** Look up every output scale, array shape, and diagnostic flag code.
