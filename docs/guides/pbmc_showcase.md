# PBMC cohort showcase

This walkthrough demonstrates HDProVI's core denoising and quality-control workflow on the public **Mulè et al. (2022) / Kotliarov et al. (2020) human PBMC CITE-seq cohort** {cite:p}`Mule_2022`:

- **53,974 PBMCs** across **20 healthy donors** (`d200`–`d279`) plus **1 unstained control** (`unstained`), profiled across 2 batches.
- **4,000 highly variable genes** and **87 surface proteins** (83 biological antibodies + 4 isotype controls).
- Donor clinical metadata: `sex`, `age_group` (`young` vs. `old`), and `responder` (influenza vaccine high/low).

## 1. Fit `ambient_isotype`

Estimate the ambient profile from empty droplets with {func}`~hdprovi.preprocessing.estimate_adt_ambient` (or {func}`~hdprovi.preprocessing.estimate_adt_ambient_per_sample` for per-lane soup), register `AnnData` (or `MuData`, optionally passing `unstained_key=...` if known unstained control cells are present), and train. HDProVI automatically enables **modality dropout** (`0.15`) on the cell-state encoder `qu` (improving both CITE-seq denoising and RNA-only query alignment) and **KL-warm-up-gated early stopping**:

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
model.train()  # 150 epochs, KL warm-up over the first 100
```

## 2. Extract cell-state latents and posterior denoised protein counts

{meth}`~hdprovi.HDProVI.get_latent_representation` returns the shared cell-state representation `u` by default, or call {meth}`~hdprovi.HDProVI.populate_adata` to write `X_hdprovi_u`, `X_hdprovi_z`, `native_posterior`, and `positive_probability` onto `adata` in one step. {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` splits every biological protein's expected count into `native` (prior-weighted), **`native_posterior`** (conjugate Gamma-Poisson foreground posterior conditioned on observed count $y_{cp}$ and weighted by robust Bayes positivity $P(\text{fg} \mid y, z, c, h)$, recommended for downstream visualization and ranking), `ambient`, and `nonspecific` parts alongside `positive_probability`. {meth}`~hdprovi.HDProVI.gate_proteins` thresholds `positive_probability` into nullable boolean calls and supports optional biological effect-size guards (`min_native_counts`, `min_fold_over_background`) to suppress trace-excess off-lineage calls:

```python
u = model.get_latent_representation(adata)
decomp = model.get_protein_noise_decomposition(adata, n_draws=10)
native_post = decomp["native_posterior"]  # sharpest count-scale denoised readout
pos_prob = decomp["positive_probability"]
calls = model.gate_proteins(adata, threshold=0.5, min_native_counts=3.0, n_draws=10)
```

```{figure} ../_static/user_guide/pbmc_umap_markers.png
:alt: UMAP of HDProVI cell-state latent u on 53,974 Mulè et al. PBMCs colored by lineage on the left, and raw vs. denoised native_posterior median counts in off-target and unstained cells on the right.
:width: 100%

Left: UMAP of `u` across the 20-donor Mulè PBMC cohort, cleanly resolving major immune lineages. Right: median ADT counts in lineage-negative cells and the unstained control before vs. after HDProVI `native_posterior` denoising (`CD8_PROT` in non-CD8 T: `31.0 → 0.0`, `CD16_PROT` in non-NK/Mono: `10.0 → 0.0`, `CD3_PROT` in non-T: `7.0 → 0.3`, `CD14_PROT` in non-monocytes: `6.0 → 0.1`, `CD19_PROT` in non-B: `3.0 → 0.0`, unstained control: `3.0 → 0.0`) while preserving on-target lineage expression (`positive_score = 0.902` across 5 seeds in `experiments/figures/output/tables/number_ledger.md`).
```

## 3. Before vs. after decontamination on UMAP

Comparing raw `log1p(ADT)` counts against denoised `log1p(native_posterior)` counts on the same `u` UMAP (with a shared per-marker color scale) shows how diffuse ambient soup and nonspecific binding are cleared from off-target lineages while preserving true lineage signal:

```python
import numpy as np
import scanpy as sc

adata.obsm["X_hdprovi_u"] = u
sc.pp.neighbors(adata, use_rep="X_hdprovi_u", n_neighbors=15)
sc.tl.umap(adata)

for prot in ["CD57_PROT", "CD163_PROT", "CD19_PROT", "CD16_PROT"]:
    adata.obs[f"{prot}_raw"] = np.log1p(adata.obsm["protein"][prot].to_numpy())
    adata.obs[f"{prot}_denoised"] = np.log1p(native_post[prot].to_numpy())
```

```{figure} ../_static/user_guide/pbmc_umap_before_after.png
:alt: Two-row UMAP comparison of raw log1p ADT counts (top) vs. HDProVI denoised log1p native_posterior counts (bottom) for CD57, CD163, CD19, and CD16 on the Mulè PBMC cohort.
:width: 100%

Before (top) vs. after (bottom) HDProVI decontamination on the Mulè PBMC UMAP (`shared color scale per marker`). High-background antibodies such as `CD57_PROT` (`67%` counts removed; median `10 → 0.00`), `CD163_PROT` (`42%` removed; median `4 → 0.00`), `CD19_PROT` (`14%` removed; median `4 → 0.00`), and `CD16_PROT` (`24%` removed; median `11 → 0.00`) shed ambient fog across off-target clusters while keeping Temra CD8/NK, monocyte, B-cell, and CD16+ NK populations sharp.
```

## 4. Avoiding false marker coexpression (e.g., CD4/CD8 double positives)

Because `totalVI` retains background in its foreground prediction and decodes prior probabilities smoothly over a single shared latent `z`, it can induce synthetic double-positive populations across 3'-mRNA-sparse lineage boundaries (such as `CD4+CD8+` T cells) or Fc-sticky cells (`CD19+CD14+`). Pairing `native_posterior` with compound effect-size gating (`min_native_counts=3.0`, `min_fold_over_background=2.0`) reduces these artifacts at a fixed count cutoff while preserving genuine obligate coexpression (`CD19+CD20+` B cells):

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

```{figure} ../_static/user_guide/pbmc_coexpression.png
:alt: 4x4 biaxial scatter grid comparing Raw ADT, totalVI 1.5.2, HDProVI native_posterior, and HDProVI compound-gated across CD4/CD8, CD3/CD19, CD19/CD14, and CD19/CD20 on stained Mulè PBMCs.
:width: 100%

Biaxial `log1p` marker-pair comparison on stained Mulè PBMCs (`%` annotated at `≥ 3` counts on both markers). `totalVI (scvi-tools 1.5.2)` induces a continuous `CD4+CD8+` latent-interpolation bridge (`68.5%` overall, `73.9%` within T cells) and `12.2%` `CD19+CD14+` cross-lineage double positives, whereas `HDProVI native_posterior` and compound gating cut `CD4+CD8+` to `1.6%` (`1.7%` T-cell DP) and `1.0%` (`1.2%` T-cell DP), `CD19+CD14+` to `0.1%`, and `CD3+CD19+` to `0.3%`/`0.2%`, while preserving true `CD19+CD20+` B-cell coexpression (`11.1%` vs. `11.7%`).
```

This comparison uses a fixed cutoff of 3 counts, which favours methods that subtract background. The picture is mixed on other measures (mean of 5 seeds, stained Mulè cells; HDProVI and totalVI trained on the same cells, without the 773 unstained ones):

- At equal sensitivity (95% of true positives kept), totalVI has fewer false `CD4+CD8+` cells than HDProVI: `0.167` against `0.314` false discovery proportion.
- `CD3+CD14+` cells at 3 counts or more remain common in every method: `43.5%` for HDProVI, `45.5%` for scAR and `77.5%` for totalVI.
- Real pairs lose some cells: `CD3+CD4+` falls to `0.895` (totalVI `0.986`) and `CD3+CD8+` to `0.838` (`0.988`).
- Within a lineage, Spearman rank agreement with the raw counts under v4.1 `gamma_poisson` `native_posterior` is `0.997` for HDProVI (`0.997 ± 0.0004` across 5 Mulè seeds; `0.993` median across 6 benchmark cohorts in [Why each default](../defaults.md)), compared with `0.936` for scAR, `0.894` for dsb and `0.745` for totalVI.

Figure: `experiments/figures/output/png/fig2.png` (panels b and d) and `experiments/figures/output/png/ed_fig7.png`. Table: `experiments/figures/output/tables/number_ledger.md`.

## 5. Run the executable diagnostic report

{meth}`~hdprovi.HDProVI.run_diagnostics` audits protein collapse (with rare-population protection requiring `p995_pos_prob >= rare_marker_fg_p995` [`0.50`], `p995_nat >= 1.0`, and at least `min_rare_cells` positive cells), ambient/isotype calibration, RNA–protein marker concordance, latent disentanglement, and donor posterior predictive checks in one call:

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

Diagnostic summary on the Mulè PBMC cohort. Left: native signal share across flagged and canonical antibodies — `69/83` proteins pass (`OK`), including the rare pDC marker `CD303` (~0.5% of PBMCs), with `12` `WARN` and `2` switched-off (`FAIL`) proteins (`CD223`, `CD138`). Rare-population markers with a low overall native share such as `CD80`, `CD137`, `CD294` and `TCRgd` retain a coherent positive tail (`p995_pos_prob >= 0.50`, `p995_nat >= 1.0`, and at least `max(3, 0.1% of measured cells)` positive cells with `positive_probability >= 0.5`), so they are `WARN`, not `FAIL`, and `differential_expression` keeps them. Right: donor-level posterior predictive check across all 21 samples × 83 antibodies (the panel title shows linear Pearson $r = 0.9955$ on raw donor means, while `check_donor_ppc()` itself evaluates Spearman rank correlation `ppc_protein_spearman` on `log1p` means).
```

## 6. Inspect pre- vs. post-decontamination diffs

{meth}`~hdprovi.HDProVI.get_decontamination_diff` and {meth}`~hdprovi.HDProVI.add_decontamination_diff` quantify ADT counts removed per protein, per cell, and per sample. In the Mulè cohort, the included `unstained` control provides a direct built-in sanity check:

```python
from hdprovi import plot_decontamination_diff

diff = model.get_decontamination_diff(adata, group_key=None, n_draws=5)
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
:alt: Pre vs. post decontamination feature sums scatter on the left and per-sample percent ADT removed boxplots on the right, showing stained donors around 20% and the unstained control around 95% (in-sample: this fit trained on the unstained cells).
:width: 100%

Pre- vs. post-decontamination summary on the Mulè PBMC cohort. Left: `log1p` denoised native sums vs. raw ADT sums across all 83 biological antibodies. Right: per-cell percent ADT removed across all 20 stained donors (per-donor medians ~`15–22%`, ~`20%` overall) vs. the `unstained` control (median ~`95%`). This fit trained on the unstained cells, so ~`95%` is in-sample (`81.7%` mean across 5 in-sample seeds in `experiments/figures/output/tables/ed_fig8_metrics.tsv`); when unstained cells are kept out of training, v4.1 `gamma_poisson` `native_posterior` removes `74.0%` of their counts across 5 seeds (`73.3–74.5%`, `experiments/figures/output/tables/fig2_summary.tsv`; `72.6%` in the 3-seed sweep in [Why each default](../defaults.md)), leaving residual background mainly on abundant ubiquitous markers (such as CD18 and HLA-ABC). Register known unstained controls with `unstained_key` or calibrate held-out intervals with {func}`~hdprovi.calibrate_protein_intervals`.
```

## Practical caveats

- **Check switched-off proteins & empty-droplet QC**: Inspect `report.switched_off_proteins` and `diff["feature_diff"]` before concluding a protein is biologically absent. Rare-population markers that pass `p995_pos_prob >= 0.50` (`DiagnosticThresholds.rare_marker_fg_p995`), `p995_nat >= 1.0`, and the minimum positive cell count (`max(3, 0.1% of measured cells)` for cohorts with `>= 100` cells) are protected by default. When estimating ambient profiles from raw droplets, `estimate_adt_ambient(..., max_adt_umi=...)` can filter upper-tail antibody aggregates.
- **High-background gating**: On cohorts with high Fc/nonspecific background, tighten binary calls with `gate_proteins(..., min_native_counts=1.0, min_fold_over_background=2.0)`.
- **Plotting dependency**: Plotting helpers import `matplotlib` lazily; install `matplotlib` or the `plots` extra ([installation](../installation.md)).
