# Counterfactuals, DE & multi-seed stability

## When to use

Use these workflows to decode ambient-clean counterfactual RNA and native protein expression across donors, estimate sample-covariate effects, run exploratory donor-bootstrapped DE, export donor-by-cell-type pseudobulk tables for formal count-based DE, and quantify multi-seed posterior uncertainty.

## Donor-bootstrapped DE & pseudobulk export

For formal replicate-aware hypothesis testing (PyDESeq2, edgeR, dreamlet), export donor-by-cell-type pseudobulk objects directly via {meth}`~hdprovi.HDProVI.export_pseudobulk`:

```python
pb = model.export_pseudobulk(mdata, groupby="cell_type", min_cells=10)
# Each entry is an AnnData (donors x genes) with raw counts in .X/.layers["counts"]
# and .obsm["protein_raw"], .obsm["protein_native"], .obsm["protein_gated"].
# Pass as_mudata=True to export MuData objects instead.
```

For quick exploratory donor-level contrasts directly from ambient-clean counterfactual decoding, pass explicit `group1` and `group2` to {meth}`~hdprovi.HDProVI.differential_expression` (pass `n_permutations` for empirical donor-label permutation p-values):

```python
import matplotlib.pyplot as plt

de = model.differential_expression(
    mdata,
    group1="treated",
    group2="control",
    group_key="condition",
    cell_subset_key="cell_type",
    cell_subset="T_cell",
    n_bootstrap=200,
    n_permutations=30,
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
for ax, key, title in ((ax1, "rna", "T-cell RNA DE"), (ax2, "protein", "T-cell Native Protein DE")):
    df = de[key].dropna(subset=["lfc_mean", "prob_de"])
    ax.scatter(df["lfc_mean"], df["prob_de"], alpha=0.75)
    ax.axvline(0.5, color="0.5", ls=":")
    ax.axvline(-0.5, color="0.5", ls=":")
    ax.set_xlabel("Counterfactual log2 fold-change (lfc_mean)")
    ax.set_ylabel("Bootstrap P(|LFC| > delta)")
    ax.set_title(title)
fig.tight_layout()
```

```{figure} ../_static/user_guide/de_volcano.png
:alt: Donor-bootstrapped RNA DE on the left and native protein DE on the right, separating planted T-cell markers from the ambient confounder P_2.
:width: 100%

Donor-bootstrapped counterfactual DE in T cells. Planted biological markers (`G_0`–`G_4` in RNA; `P_0` at ~+1.9 log2FC in native protein) show the largest positive shifts, while background genes and proteins remain below the fold-change threshold; a residual shift on `P_2` (blue) illustrates why ambient diagnostics should always be inspected alongside DE.
```

You can also inspect continuous or multi-level covariate effects with {meth}`~hdprovi.HDProVI.get_sample_covariate_effects`:

```python
cov_effects = model.get_sample_covariate_effects(
    mdata, sample_cov_keys=["condition"], include_features=True, groupby="cell_type"
)
```

## Multi-seed uncertainty & stability

To separate within-seed Monte Carlo variance from between-seed training variability across multiple fits (`scvi.settings.seed = 0, 1, ...`), combine counterfactual draws with {func}`~hdprovi.combine_hdprovi_seed_results` and summarize stability with {func}`~hdprovi.summarize_protein_seed_stability` and {func}`~hdprovi.latent_stability`:

```python
from hdprovi import combine_hdprovi_seed_results, latent_stability, summarize_protein_seed_stability
from hdprovi.diagnostics import check_seed_stability

cf_by_seed = {
    seed: m.sample_counterfactual_expression(
        mdata, indices=range(60), target_samples=["D_0", "D_4"], n_samples=8, random_state=seed
    )
    for seed, m in models_by_seed.items()
}
combined = combine_hdprovi_seed_results(cf_by_seed)
prot_stab = summarize_protein_seed_stability(
    {seed: m.get_protein_noise_decomposition(mdata, n_samples=5) for seed, m in models_by_seed.items()}
)
lat_stab = latent_stability({seed: m.get_latent_representation(mdata) for seed, m in models_by_seed.items()})
seed_report = check_seed_stability({seed: m.get_latent_representation(mdata) for seed, m in models_by_seed.items()})
```

```{figure} ../_static/user_guide/seed_stability.png
:alt: Within-seed vs. between-seed posterior SD per protein on the left and cross-seed Spearman correlation per protein on the right.
:width: 100%

Left: posterior native protein SD split into within-seed MC variance vs. between-seed variance from `combine_hdprovi_seed_results()`. Right: per-protein cross-seed Spearman correlation from `summarize_protein_seed_stability()` alongside `latent_stability()` kNN overlap.
```

## How to read & caveats

- **Calibration of `differential_expression()`**: Default `expected_fdr` is not calibrated error control on real cohorts (64% of shuffled 10-vs-10 null splits on a 20-donor PBMC cohort called ≥1 RNA feature at `delta=0.5`, `fdr_target=0.05`; protein calls occurred in 0–2% of splits). Pass `n_permutations` for empirical donor-label permutation p-values, or pair with `export_pseudobulk()` + PyDESeq2/edgeR/dreamlet.
- **Ungrouped DE is disabled**: Calling `model.differential_expression(adata)` without `group1`/`group2` raises `RuntimeError` to prevent cell-level pseudoreplication.
- **Matched estimands across seeds**: `combine_hdprovi_seed_results()` verifies that every seed used identical `library_size`, `batch_idx`, `ambient_clean`, `impute_unmeasured`, and `protein_noise_model` settings.
