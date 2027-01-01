# PBMC cohort showcase

In this tutorial, we walk through HDProVI's multi-donor denoising and quality-control workflow on the public **Mulè et al. (2022) / Kotliarov et al. (2020) human PBMC CITE-seq cohort** {cite:p}`Mule_2022`.

Surface-protein (ADT) counts in multi-donor CITE-seq data combine true cell-surface signal with free ambient antibodies and cell-level nonspecific binding. Without physical anchoring to empty droplets and isotype controls, joint multimodal VAEs can leave diffuse background on off-target lineages, leave nonzero signal in unstained controls, or smooth protein foreground across transcriptional boundaries, creating synthetic double-positive populations such as `CD4+CD8+` T cells.

Here we fit HDProVI's default `ambient_isotype` model to the full Mulè cohort and evaluate how it handles each of these failure modes:

- **Dataset size:** 53,974 PBMCs from 20 healthy donors (`d200`–`d279`) and 1 unstained control (`unstained`), profiled in 2 batches.
- **Features:** 4,000 highly variable genes and 87 surface proteins (83 biological antibodies and 4 isotype controls).
- **Clinical metadata:** `sex`, `age_group` (`young` vs. `old`), and influenza vaccine `responder` status.

## Model setup and training

Before fitting the model, we list the panel's isotype control antibodies and estimate the empty-droplet `ambient_profile` with {func}`~hdprovi.preprocessing.estimate_adt_ambient` (or {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample` when ambient profiles vary across capture lanes).

First, we register the raw RNA and protein counts with {meth}`~hdprovi.HDProVI.setup_anndata`:

```python
from hdprovi import HDProVI

isotypes = [
    "MouseIgG1kappaisotype_PROT",
    "MouseIgG2akappaisotype_PROT",
    "Mouse IgG2bkIsotype_PROT",
    "RatIgG2bkIsotype_PROT",
]

HDProVI.setup_anndata(
    adata,
    protein_expression_obsm_key="protein",
    sample_key="sample",
    batch_key="batch",
)
```

Next, we instantiate {class}`~hdprovi.HDProVI` with `protein_noise_model="ambient_isotype"` and train for the default 150 epochs, applying KL warm-up over the first 100 epochs. During training, HDProVI automatically applies **15% modality dropout** to the cell-state encoder `qu` to improve both CITE-seq denoising and RNA-only query alignment, and delays early stopping until KL warm-up completes:

```python
model = HDProVI(
    adata,
    sample_key="sample",
    protein_noise_model="ambient_isotype",
    ambient_profile=ambient_profile,
    isotype_names=isotypes,
)
model.train()
```

```{tip}
Two optional settings are useful on high-background cohorts:

- **Known unstained cells:** Pass `unstained_key=...` to `setup_anndata()` to explicitly anchor their native protein signal to zero during training.
- **Antibody aggregates in empty droplets:** Pass `max_adt_umi=...` to {func}`~hdprovi.preprocessing.estimate_adt_ambient` to remove upper-tail aggregate droplets before estimating the ambient profile.
```

## Extracting cell-state latents and denoised protein counts

Once the model is trained, we extract three main quantities for downstream analysis:

- **Cell-state representation (`u`):** Returned by {meth}`~hdprovi.HDProVI.get_latent_representation`, reducing donor-specific shifts for UMAP embedding and clustering.
- **Noise decomposition (`get_protein_noise_decomposition`):** Partitions each biological protein's expected count into `ambient`, `nonspecific`, prior-weighted `native`, and count-conditioned **`native_posterior`**. We recommend `native_posterior` for visualization and ranking; it gives the conjugate Gamma-Poisson foreground expectation weighted by the robust Bayes positivity probability $P(\text{fg} \mid y, z, c, h)$.
- **Discrete positivity calls (`gate_proteins`):** Thresholds `positive_probability` into nullable boolean calls, with optional biological effect-size guards (`min_native_counts`, `min_fold_over_background`) to suppress trace off-lineage positives.

We can retrieve each output individually, or call {meth}`~hdprovi.HDProVI.populate_adata` to store `X_hdprovi_u`, `X_hdprovi_z`, `native_posterior`, and `positive_probability` on `adata` in one step:

```python
u = model.get_latent_representation(adata)
decomp = model.get_protein_noise_decomposition(adata, n_draws=10)
native_post = decomp["native_posterior"]  # sharpest count-scale denoised readout
pos_prob = decomp["positive_probability"]
calls = model.gate_proteins(adata, threshold=0.5, min_native_counts=3.0, n_draws=10)
```

Below, we visualize the UMAP embedding of `u` across all 53,974 PBMCs alongside median raw and `native_posterior` ADT counts in lineage-negative cells and the unstained control:

```{figure} ../_static/user_guide/pbmc_umap_markers.png
:alt: UMAP of HDProVI cell-state latent u on 53,974 Mulè et al. PBMCs colored by lineage on the left, and raw vs. denoised native_posterior median counts in off-target and unstained cells on the right.
:width: 100%

Left: UMAP of the cell-state latent `u` across the 20-donor Mulè PBMC cohort. Right: median ADT counts in lineage-negative cells and the unstained control before and after HDProVI `native_posterior` denoising.
```

### What we observe

The cell-state space `u` separates major immune lineages across donors, and `native_posterior` reduces median off-target background counts to near zero:

- **Off-target suppression:** `CD8_PROT` in non-CD8 T cells drops from `31.0 → 0.0`, `CD16_PROT` in non-NK/non-monocyte cells from `10.0 → 0.0`, `CD3_PROT` in non-T cells from `7.0 → 0.3`, `CD14_PROT` in non-monocytes from `6.0 → 0.1`, `CD19_PROT` in non-B cells from `3.0 → 0.0`, and the unstained control from `3.0 → 0.0`.
- **On-target retention:** True lineage signal remains intact on target populations even as off-target background drops sharply.

## Visualizing before vs. after decontamination on UMAP

Next, we embed `u` with Scanpy and compare raw `log1p(ADT)` counts against denoised `log1p(native_posterior)` counts on the same UMAP coordinates, using a shared color scale per marker:

```python
import numpy as np
import scanpy as sc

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
:alt: Two-row UMAP comparison of raw log1p ADT counts (top) vs. HDProVI denoised log1p native_posterior counts (bottom) for CD57, CD163, CD19, and CD16 on the Mulè PBMC cohort.
:width: 100%

Raw `log1p(ADT)` counts (top) versus HDProVI `log1p(native_posterior)` counts (bottom) on the Mulè PBMC UMAP using a shared color scale per marker.
```

### What we observe

Across all four markers, diffuse ambient background clears from unrelated lineages whereas expression remains localized to target populations:

- **`CD57_PROT`:** `67%` of counts removed (overall median `10 → 0.00`), preserving signal on Temra CD8 T and NK cells.
- **`CD163_PROT`:** `42%` of counts removed (median `4 → 0.00`), retaining signal on monocytes.
- **`CD19_PROT`:** `14%` of counts removed (median `4 → 0.00`), preserving bright B-cell staining.
- **`CD16_PROT`:** `24%` of counts removed (median `11 → 0.00`), keeping CD16+ NK cells and non-classical monocytes distinct.

## Checking for false marker coexpression

Unanchored multimodal VAEs can also produce synthetic marker coexpression. Because `totalVI` retains background within its foreground estimate and decodes prior probabilities smoothly over a single latent space `z`, lineages with sparse 3'-mRNA markers (such as *CD4* vs. *CD8* T cells) or cells prone to nonspecific Fc binding (`CD19`/`CD14`) can form continuous double-positive bridges.

To guard against trace double positives on high-background panels, we combine `native_posterior` with compound effect-size gating in {meth}`~hdprovi.HDProVI.gate_proteins`:

```python
calls = model.gate_proteins(
    adata,
    threshold=0.5,
    min_native_counts=3.0,
    min_fold_over_background=2.0,
    n_draws=5,
)
gated_counts = native_post * calls.fillna(False).to_numpy(dtype=float)
```

In the 4×4 biaxial grid below, columns compare four methods (`Raw ADT`, `totalVI 1.5.3`, `HDProVI native_posterior`, and `HDProVI compound-gated`) across four marker-pair rows: three mutually exclusive pairs (`CD4/CD8`, `CD3/CD19`, `CD19/CD14`) and one obligate B-cell positive control (`CD19/CD20`). Top and right marginals display `√density` distributions (with all stained cells shaded and per-lineage curves overlaid), dotted lines mark the `3`-count cutoff, and corner labels report the percentage of cells with `≥ 3` counts for both markers:

```{figure} ../_static/user_guide/pbmc_coexpression.png
:alt: 4x4 biaxial scatter grid with top and right sqrt-density marginal plots comparing Raw ADT, totalVI 1.5.3, HDProVI native_posterior, and HDProVI compound-gated across CD4/CD8, CD3/CD19, CD19/CD14, and CD19/CD20 on stained Mulè PBMCs.
:width: 100%

Biaxial `log1p` marker-pair comparison (rows = marker pairs, columns = methods) with top and right `√density` marginals on stained Mulè PBMCs (`≥ 3` counts threshold shown as dotted lines).
```

### What we observe

Comparing methods across columns shows how background anchoring alters biaxial marker distributions:

- **`CD4/CD8` T cells:** `totalVI (scvi-tools 1.5.3)` produces a continuous `CD4+CD8+` interpolation bridge (`68.5%` overall; `73.9%` within T cells). `HDProVI native_posterior` collapses off-target marginal tails onto `0`, reducing `CD4+CD8+` cells to `1.8%` (`2.0%` within T cells), and compound gating further reduces this rate to `1.0%` (`1.3%` within T cells).
- **Cross-lineage pairs:** `CD19+CD14+` cells drop from `12.2%` in `totalVI` to `0.1%` under both HDProVI methods, and `CD3+CD19+` cells drop to `0.3%` with `native_posterior` and `0.2%` with compound gating.
- **Obligate positive control (`CD19/CD20`):** Genuine B-cell coexpression remains intact at `11.1%` (`native_posterior`) and `11.0%` (compound-gated), versus `11.7%` in `totalVI` and `22.0%` in `Raw ADT`, where raw ambient background inflates off-target co-positivity.

Note that a fixed 3-count cutoff favors background-subtracting methods, and marker pairs with strong nonspecific Fc binding (such as `CD3+CD14+` on monocytes) can remain elevated across denoising methods. Always inspect raw counts alongside `positive_probability` and tune gating thresholds to your panel.

```{tip}
On high-background cohorts, tighten binary calls with `gate_proteins(..., min_native_counts=1.0, min_fold_over_background=2.0)`. On shallow panels with dim biological markers, start with the pure Bayes threshold (`min_native_counts=0.0`, `min_fold_over_background=None`) to avoid discarding dim positives.
```

## Running executable model diagnostics

Before interpreting denoised protein counts or donor-level comparisons, we run {meth}`~hdprovi.HDProVI.run_diagnostics` to audit five potential failure modes in a single call:

- **Protein signal health:** Flags switched-off markers while preserving rare-population markers that maintain a coherent positive tail (`p995_pos_prob >= 0.50`, `p995_nat >= 1.0`, and at least `max(3, 0.1% of measured cells)` positive cells).
- **Ambient and isotype calibration:** Checks for isotype leakage, misaligned ambient profiles, or drift between fitted and observed means.
- **RNA–protein marker concordance:** Verifies that denoising preserves or improves agreement between paired transcripts and surface proteins.
- **Latent disentanglement:** Checks for residual donor leakage in `u` and collapse of donor residuals `eps`.
- **Donor posterior predictive check (PPC):** Compares simulated and observed donor-level protein averages.

We supply a dictionary of canonical protein–gene pairs and render the summary figure with {func}`~hdprovi.plot_diagnostic_report`:

```python
from hdprovi import plot_diagnostic_report

marker_pairs = {
    "CD3_PROT": "CD3D",
    "CD19_PROT": "MS4A1",
    "CD14_PROT": "CD14",
    "CD8_PROT": "CD8A",
    "CD4_PROT": "CD4",
    "CD16_PROT": "FCGR3A",
    "CD56_PROT": "NCAM1",
}
report = model.run_diagnostics(
    adata,
    cell_type_key="celltypist",
    marker_pairs=marker_pairs,
    n_draws=5,
)
print(report.to_markdown())
fig = plot_diagnostic_report(report, save_path="diagnostics.png")
```

```{figure} ../_static/user_guide/diagnostics.png
:alt: Diagnostic report on the Mulè PBMC cohort showing rare-marker-aware protein signal health on the left and donor posterior predictive check scatter on the right.
:width: 100%

Diagnostic summary on the Mulè PBMC cohort. Left: native signal share across flagged and canonical antibodies. Right: donor-level posterior predictive check across all 21 samples × 83 biological antibodies.
```

### What we observe

On the left, `69/83` proteins pass (`OK`), including the rare pDC marker `CD303` (~0.5% of PBMCs), whereas `12` receive `WARN` and `2` (`CD223`, `CD138`) are flagged as switched off (`FAIL`). Rare-population markers with a low global native signal share (`CD80`, `CD137`, `CD294`, `TCRgd`) satisfy the rare-tail criteria and remain `WARN` rather than `FAIL`, so downstream `differential_expression()` retains them.

On the right, fitted and observed donor means agree closely across all 21 samples. The panel title reports linear Pearson $r = 0.9955$ on raw donor means, whereas `check_donor_ppc()` internally evaluates Spearman correlation (`ppc_protein_spearman`) on `log1p` means.

```{note}
Always inspect `report.switched_off_proteins` against raw ADT counts before concluding that a flagged protein is biologically absent. Plotting helpers import `matplotlib` lazily; install `hdprovi[plots]` if needed ([installation](../installation.md)).
```

## Quantifying pre- vs. post-decontamination shifts

Finally, we summarize how many counts were removed per antibody, per cell, and per sample using {meth}`~hdprovi.HDProVI.get_decontamination_diff` and {meth}`~hdprovi.HDProVI.add_decontamination_diff`. Because this cohort includes an `unstained` control sample, we also obtain a direct negative-control benchmark alongside the 20 stained donors:

```python
from hdprovi import plot_decontamination_diff

diff = model.get_decontamination_diff(adata, group_key=None, n_draws=5)
model.add_decontamination_diff(adata, inplace=True)  # adds hdprovi_* summary columns to adata.obs

fig = plot_decontamination_diff(
    diff["feature_diff"],
    diff["cell_diff"],
    sample_ids=adata.obs["sample"].astype(str).to_numpy(),
    num_features=12,
    save_path="decontamination_diff.png",
)
```

```{figure} ../_static/user_guide/decontamination_diff.png
:alt: Pre vs. post decontamination feature sums scatter on the left and per-sample percent ADT removed boxplots on the right, showing stained donors around 20% and the unstained control around 95% (in-sample: this fit trained on the unstained cells).
:width: 100%

Left: `log1p` denoised native sums versus raw ADT sums across all 83 biological antibodies. Right: per-cell percent ADT counts removed across the 20 stained donors and the `unstained` control.
```

### What we observe

Across the 20 stained donors, HDProVI removes ~`15–22%` of total ADT counts per donor (~`20%` overall), whereas it removes ~`95%` of counts from the `unstained` control.

```{warning}
In this walkthrough, the `unstained` control cells were included during training, so the ~`95%` removal rate is in-sample. When unstained cells are held out from training, residual background remains higher, particularly for abundant ubiquitous proteins such as CD18 and HLA-ABC. Register known unstained controls via `unstained_key` or calibrate held-out intervals with {func}`~hdprovi.calibrate_protein_intervals`.
```

## Next steps

- **[RNA denoising & batch correction](rna_and_batch_correction.md):** Add whole-transcriptome ambient RNA removal, sparse post-fit decoding of non-HVG genes, and sparsity-preserving batch correction.
- **[Cohort statistics & DE](cohort_and_de.md):** Run donor-level differential abundance, sample-cloud MDS/PERMANOVA, `PyDESeq2` pseudobulk DE, and multi-seed stability checks on this Mulè cohort.
- **[Reading the outputs](outputs.md):** Look up every output scale and every diagnostic flag code.
