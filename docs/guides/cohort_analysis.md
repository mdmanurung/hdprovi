# Cohort statistics & sample clouds

## When to use

Use these tools on multi-donor cohorts to audit experimental design, test cell-type abundance shifts, embed whole donor cell clouds, run design-aware PERMANOVA/PERMDISP, decompose composition vs. cell-state shifts, and verify that donor separation exceeds the within-sample null floor.

## Audit study design & test differential abundance

Start with {func}`~hdprovi.check_design` to verify effective donor counts and detect batch aliasing, then run donor-aware {meth}`~hdprovi.HDProVI.differential_abundance_test` and {meth}`~hdprovi.HDProVI.attribute_sample_shifts`:

```python
import matplotlib.pyplot as plt
import numpy as np
from hdprovi import check_design

design = check_design(
    mdata.obs, sample_key="sample", covariate_keys=["condition"], donor_key="donor", batch_key="batch"
)
da = model.differential_abundance_test(
    sample_cov_key="condition",
    groupby="cell_type",
    knn_k=15,
    min_samples_per_group=4,
    n_permutations=199,
)
shifts = model.attribute_sample_shifts(
    mdata,
    group1="treated",
    group2="control",
    group_key="condition",
    cell_type_key="cell_type",
    marker_pairs={"P_0": "G_0", "P_3": "G_5", "P_4": "G_10"},
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
da_plot = da.sort_values("statistic")
ax1.barh(da_plot.index.astype(str), da_plot["statistic"])
ax1.axvline(0.0, color="0.4", ls="--")
ax1.set_xlabel("Differential abundance score")
ax1.set_title("Donor-aware differential abundance")

sh = shifts["summary"]
x = np.arange(len(sh))
ax2.bar(x - 0.18, sh["rna_shift_l2"], width=0.35, label="RNA shift")
ax2.bar(x + 0.18, sh["protein_native_shift_l2"], width=0.35, label="Native protein shift")
ax2.set_xticks(x)
ax2.set_xticklabels(sh["cell_type"])
ax2.legend(frameon=False)
ax2.set_title("Ambient-clean shift attribution by cell type")
fig.tight_layout()
```

```{figure} ../_static/user_guide/da_and_shifts.png
:alt: Differential abundance scores with permutation p-values on the left and ambient-clean RNA vs. native protein shift magnitudes by cell type on the right.
:width: 100%

Left: donor-level differential abundance test scores and permutation p-values per cell type (`T_cell` and `B_cell` shift significantly at $p=0.029$). Right: ambient-clean RNA and native protein shift magnitudes per cell type from `attribute_sample_shifts()`.
```

## Embed and test sample clouds

{meth}`~hdprovi.HDProVI.get_sample_divergence` measures pairwise divergence between donors' cell clouds in `z` (default) or `u` (`latent="u"`). {meth}`~hdprovi.HDProVI.get_sample_embedding` embeds that matrix via classical MDS with optional Procrustes bootstrap stability (`stability_n_boot`), {meth}`~hdprovi.HDProVI.sample_group_test` runs design-aware PERMANOVA and PERMDISP, {meth}`~hdprovi.HDProVI.decompose_sample_divergence` separates composition from within-type cell-state shifts, and {meth}`~hdprovi.HDProVI.audit_sample_effects` estimates the half-sample null floor:

```python
# Adjust min_cells and k to your cohort's sample sizes (samples below min_cells are dropped)
div = model.get_sample_divergence(mdata, dens="KNN", k=12, latent="z")
emb = model.get_sample_embedding(divergence=div, stability_n_boot=15)
perm = model.sample_group_test(
    "condition", divergence=div, adata=mdata, batch_key="batch", min_samples_per_group=4
)
decomp_div = model.decompose_sample_divergence("cell_type", adata=mdata, method="knn", k=10)
audit = model.audit_sample_effects(adata=mdata, k=12, n_splits=3)

# Plot MDS sample embedding with variance_share axis labels and PERMANOVA summary
sample_meta = mdata.obs.drop_duplicates("sample").set_index("sample")
share = emb.attrs["variance_share"]
fig, ax = plt.subplots(figsize=(5.5, 4.2))
for cond, grp in emb.groupby(sample_meta.loc[emb.index, "condition"]):
    ax.scatter(grp["MDS1"], grp["MDS2"], s=90, label=str(cond))
    for sid, row in grp.iterrows():
        ax.annotate(str(sid), (row["MDS1"], row["MDS2"]), xytext=(6, 4), textcoords="offset points")
ax.set_xlabel(f"MDS1 ({100 * share[0]:.1f}% var)")
ax.set_ylabel(f"MDS2 ({100 * share[1]:.1f}% var)")
ax.set_title(f"PERMANOVA R²={perm['permanova']['R2']:.2f}, p={perm['permanova']['pvalue']:.3f}")
ax.legend(frameon=False)
```

```{figure} ../_static/user_guide/sample_embedding.png
:alt: Classical MDS sample embedding colored by condition with variance_share axis labels on the left, and null-floor audit plus kNN composition vs. state shift decomposition on the right.
:width: 100%

Left: classical MDS embedding of `get_sample_divergence(dens="KNN")` colored by condition, with `variance_share` on each axis, PERMANOVA $R^2$ / $p$, and Procrustes bootstrap correlation. Right: half-sample null-floor audit (`within_sample_floor_median` vs. `between_sample_median`, SNR) alongside `decompose_sample_divergence(..., method="knn")` composition vs. within-type cell-state shifts.
```

## How to read & caveats

- **Axis shares**: Always label MDS axes with `emb.attrs["variance_share"]` (share of all positive eigenvalues). Two axes often carry well under half of total variance, and `negative_share` can be positive because divergence is not a Euclidean metric.
- **Cells per sample**: k-NN divergence grows when a sample has few cells; use `min_cells` to exclude tiny samples and `max_cells_per_sample` to put every sample on an equal footing. `get_sample_embedding(divergence=..., stability_n_boot=...)` automatically resamples the exact cells stored in `divergence.attrs["cell_indices"]`.
- **Gaussian ridge sensitivity**: In `decompose_sample_divergence()`, the default `method="gaussian"` estimator depends strongly on `ridge` (default `1e-4`); prefer `method="knn"` or inspect sensitivity across `ridge` values.
- **Which latent**: `z` carries each sample's residual and can separate donors even under a null effect. Always pair `get_sample_divergence(latent="z")` with `audit_sample_effects()` or compare against `latent="u"`.
