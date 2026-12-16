# PBMC cohort showcase

This walkthrough demonstrates HDProVI's core denoising and quality-control workflow on the public **Mulè et al. (2022) / Kotliarov et al. (2020) human PBMC CITE-seq cohort** {cite:p}`Mule_2022`:

- **53,974 PBMCs** across **20 healthy donors** (`d200`–`d279`) plus **1 unstained control** (`unstained`), profiled across 2 batches.
- **4,000 highly variable genes** and **87 surface proteins** (83 biological antibodies + 4 isotype controls).
- Donor clinical metadata: `sex`, `age_group` (`young` vs. `old`), and `responder` (influenza vaccine high/low).

## 1. Fit `ambient_isotype` on the cohort

Estimate the ambient profile from empty droplets with {func}`~hdprovi.preprocessing.estimate_adt_ambient` (or {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample` for per-lane soup), register `AnnData` (or `MuData`), and train:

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
model = HDProVI(
    adata,
    sample_key="sample",
    protein_noise_model="ambient_isotype",
    ambient_profile=ambient_profile,
    isotype_names=isotypes,
)
model.train()
```

## 2. Extract cell-state latents and denoised protein counts

{meth}`~hdprovi.HDProVI.get_latent_representation` returns the shared cell-state representation `u` by default. {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` splits every biological protein's expected count into `native`, `ambient`, and `nonspecific` parts alongside the exact Bayes posterior foreground probability `positive_probability` ($P(\text{fg} \mid y, z, c, h)$), and {meth}`~hdprovi.HDProVI.gate_proteins` thresholds it into boolean calls:

```python
u = model.get_latent_representation(adata)
decomp = model.get_protein_noise_decomposition(adata, n_samples=10)
native = decomp["native"]
pos_prob = decomp["positive_probability"]
calls = model.gate_proteins(adata, threshold=0.5, n_samples=10)
```

```{figure} ../_static/user_guide/pbmc_umap_markers.png
:alt: UMAP of HDProVI cell-state latent u on 53,974 Mulè et al. PBMCs colored by lineage on the left, and raw vs. denoised native median counts in off-target and unstained cells on the right.
:width: 100%

Left: UMAP of `u` across the 20-donor Mulè PBMC cohort, cleanly resolving major immune lineages. Right: median ADT counts in lineage-negative cells and the unstained control before vs. after HDProVI denoising (`CD3_PROT` in non-T cells: `7.0 → 0.7`, `CD19_PROT` in non-B cells: `3.0 → 0.0`, `CD14_PROT` in non-monocytes: `6.0 → 0.4`, `CD8_PROT` in non-CD8 T cells: `31.0 → 4.6`) while preserving target-lineage signal (`CD3_PROT`: `95.0 → 94.1`, `CD19_PROT`: `195.0 → 190.1`, `CD8_PROT`: `758.0 → 676.5`).
```

## 3. Before vs. after decontamination on UMAP

Comparing raw `log1p(ADT)` counts against denoised `log1p(native)` counts on the same `u` UMAP (with a shared per-marker color scale) shows how diffuse ambient soup and nonspecific binding are cleared from off-target lineages while preserving true lineage signal:

```python
import numpy as np
import scanpy as sc

adata.obsm["X_hdprovi_u"] = u
sc.pp.neighbors(adata, use_rep="X_hdprovi_u", n_neighbors=15)
sc.tl.umap(adata)

for prot in ["CD57_PROT", "CD163_PROT", "CD19_PROT", "CD16_PROT"]:
    adata.obs[f"{prot}_raw"] = np.log1p(adata.obsm["protein"][prot].to_numpy())
    adata.obs[f"{prot}_native"] = np.log1p(native[prot].to_numpy())
```

```{figure} ../_static/user_guide/pbmc_umap_before_after.png
:alt: Two-row UMAP comparison of raw log1p ADT counts (top) vs. HDProVI denoised log1p native counts (bottom) for CD57, CD163, CD19, and CD16 on the Mulè PBMC cohort.
:width: 100%

Before (top) vs. after (bottom) HDProVI decontamination on the Mulè PBMC UMAP (`shared color scale per marker`). High-background antibodies such as `CD57_PROT` (58% counts removed; median `10 → 0.04`), `CD163_PROT` (40% removed; median `4 → 0.00`), `CD19_PROT` (18% removed; median `4 → 0.04`), and `CD16_PROT` (18% removed; median `11 → 0.10`) shed ambient fog across off-target clusters while keeping Temra CD8/NK, monocyte, B-cell, and CD16+ NK populations sharp.
```

## 4. Run the executable diagnostic report

{meth}`~hdprovi.HDProVI.run_diagnostics` audits protein collapse, ambient/isotype calibration, RNA–protein marker concordance, latent disentanglement, and donor posterior predictive checks in one call:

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
    n_samples=5,
)
print(report.to_markdown())
fig = plot_diagnostic_report(report, save_path="diagnostics.png")
```

```{figure} ../_static/user_guide/diagnostics.png
:alt: Diagnostic report on the Mulè PBMC cohort showing per-protein native signal share across 83 biological antibodies on the left and donor posterior predictive check scatter on the right.
:width: 100%

Output of `plot_diagnostic_report(report)` on the Mulè PBMC cohort. Left: native signal share across all 83 biological antibodies (canonical lineage markers sit near 0.7–0.95; orange/red flags mark low-signal or rare-population proteins). Right: donor-level posterior predictive check comparing predicted vs. observed protein means across all 21 samples.
```

## 5. Inspect pre- vs. post-decontamination diffs

{meth}`~hdprovi.HDProVI.get_decontamination_diff` and {meth}`~hdprovi.HDProVI.add_decontamination_diff` quantify ADT counts removed per protein, per cell, and per sample. In the Mulè cohort, the included `unstained` control provides a direct built-in sanity check:

```python
from hdprovi import plot_decontamination_diff

diff = model.get_decontamination_diff(adata, groupby="sample", n_samples=5)
model.add_decontamination_diff(adata, inplace=True)  # adds hdprovi_* columns to adata.obs

fig = plot_decontamination_diff(
    diff["feature_diff"],
    diff["cell_diff"],
    sample_ids=adata.obs["sample"].astype(str).to_numpy(),
    num_features=12,
    save_path="decontamination_diff.png",
)
```

```{figure} ../_static/user_guide/decontamination_diff.png
:alt: Pre vs. post decontamination feature sums scatter on the left and per-sample percent ADT removed boxplots on the right, showing stained donors around 15% and the unstained control around 65%.
:width: 100%

Output of `plot_decontamination_diff(...)` on the Mulè PBMC cohort. Left: `log1p` denoised native sums vs. raw ADT sums with the top 12 most-decontaminated proteins highlighted. Right: per-cell percent ADT removed across all 20 stained donors (~12–19% median) vs. the `unstained` control (~65% median).
```

## Practical caveats

- **Check switched-off proteins**: Inspect `report.switched_off_proteins` and `diff["feature_diff"]` before concluding a protein is biologically absent.
- **Rare-population markers**: The default `p95_fg_prob < 0.10` collapse rule is evaluated over all measured cells, so a marker restricted to a population under 5% of cells — such as `CD303_PROT` on pDCs (~0.5% of Mulè PBMCs, where 99.7% of pDCs still have foreground probability $\ge 0.5$) — can be flagged even when its positive cells are cleanly separated. Adjust {class}`~hdprovi.diagnostics.DiagnosticThresholds` if needed.
- **Plotting dependency**: Plotting helpers import `matplotlib` lazily; install `matplotlib` or the `plots` extra ([installation](../installation.md)).
