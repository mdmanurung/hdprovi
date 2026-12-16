# Cohort statistics, counterfactual DE & stability

This guide covers donor-level downstream analysis on the public **Mulè et al. (2022) human PBMC CITE-seq cohort** (20 healthy donors: 10 `young` vs. 10 `old`, 10 `M` vs. 10 `F`; excluding the `unstained` control via `sample_subset`), fitted with HDProVI's default KL-warm-up-gated training and modality dropout.

## 1. Study design audit & donor-aware differential abundance

Always start with {func}`~hdprovi.check_design` to verify effective donor counts and batch confounding, then run donor-aware {meth}`~hdprovi.HDProVI.differential_abundance_test` across cell types:

```python
from hdprovi import check_design

donor_ids = sorted(s for s in adata.obs["sample"].astype(str).unique() if s != "unstained")

design = check_design(
    adata.obs.loc[adata.obs["sample"].isin(donor_ids)],
    sample_key="sample",
    covariate_keys=["age_group", "sex"],
    batch_key="batch",
)

da = model.differential_abundance_test(
    adata=adata,
    sample_cov_key="age_group",
    groupby="celltypist",
    sample_subset=donor_ids,
    knn_k=30,
    min_samples_per_group=5,
    n_permutations=199,
)
```

## 2. Sample-cloud MDS, PERMANOVA & null-floor audit

{meth}`~hdprovi.HDProVI.get_sample_divergence` computes pairwise divergence between donors' cell clouds in `z` (default) or `u` (`latent="u"`). Pair it with {meth}`~hdprovi.HDProVI.get_sample_embedding` (classical MDS with Procrustes bootstrap stability), {meth}`~hdprovi.HDProVI.sample_group_test` (PERMANOVA / PERMDISP), {meth}`~hdprovi.HDProVI.decompose_sample_divergence` (composition vs. within-type cell-state shifts), and {meth}`~hdprovi.HDProVI.audit_sample_effects` (half-sample null floor):

```python
div = model.get_sample_divergence(adata, dens="KNN", k=15, latent="z", max_cells_per_sample=250)
div_donors = div.loc[donor_ids, donor_ids].copy()
div_donors.attrs = dict(div.attrs)

emb = model.get_sample_embedding(divergence=div_donors, stability_n_boot=10)
perm = model.sample_group_test("age_group", divergence=div_donors, adata=adata, min_samples_per_group=5)
audit = model.audit_sample_effects(adata=adata, k=15, n_splits=2)
decomp_div = model.decompose_sample_divergence("celltypist", adata=adata, method="knn", k=10)
```

```{figure} ../_static/user_guide/cohort_age_and_clouds.png
:alt: Donor-aware differential abundance across age groups on the left, and classical MDS sample embedding with PERMANOVA and null-floor audit SNR on the right.
:width: 100%

Left: donor-aware differential abundance across age groups in the 20 Mulè PBMC donors, recovering classic human immunosenescence (depletion of MAIT and Tcm/Naive cytotoxic T cells in older donors). Right: classical MDS of donor cell clouds in `z` colored by `age_group` (PERMANOVA $R^2=0.13$, $p=0.003$; half-sample null-floor audit SNR $= 12.9\times$; Procrustes bootstrap $r=0.99$).
```

You can also attribute group-level shifts to RNA vs. native protein per cell type with {meth}`~hdprovi.HDProVI.attribute_sample_shifts`.

## 3. Pseudobulk export & calibrated donor-bootstrapped DE

For formal replicate-aware hypothesis testing (PyDESeq2, edgeR, dreamlet), export donor-by-cell-type pseudobulk tables with {meth}`~hdprovi.HDProVI.export_pseudobulk`:

```python
pb = model.export_pseudobulk(adata, groupby="celltypist", min_cells=10)
# Each AnnData (donors x genes) stores raw RNA counts in .X / .layers["counts"]
# and protein matrices in .obsm["protein_raw"], .obsm["protein_native"], .obsm["protein_gated"].
```

For fast donor-level contrasts directly from ambient-clean counterfactual decoding, pass explicit `group1` and `group2` to {meth}`~hdprovi.HDProVI.differential_expression` (default `pseudocount=0.5` on `library_size=1e4` keeps shuffled null false-positive splits near `6%`, and you can also pass `min_group_mean` or `n_permutations` for empirical donor-label p-values):

```python
de_sex = model.differential_expression(
    adata,
    group1="M",
    group2="F",
    group_key="sex",
    cell_subset_key="celltypist",
    cell_subset="Tcm/Naive helper T cells",
    n_bootstrap=200,
    n_permutations=30,  # optional empirical donor-label permutation p-values
)
```

## 4. Multi-seed uncertainty & stability

To separate Monte Carlo variance from training-seed variability across independent fits, combine counterfactual draws with {func}`~hdprovi.combine_hdprovi_seed_results` and summarize stability with {func}`~hdprovi.summarize_protein_seed_stability` (supporting `component="native_posterior"` or `"native"`), {func}`~hdprovi.latent_stability`, and {func}`~hdprovi.diagnostics.check_seed_stability`:

```python
from hdprovi import combine_hdprovi_seed_results, latent_stability, summarize_protein_seed_stability

prot_stab = summarize_protein_seed_stability(
    {seed: m.get_protein_noise_decomposition(adata, n_samples=5) for seed, m in models_by_seed.items()},
    component="native_posterior",
)
lat_stab = latent_stability(
    {seed: m.get_latent_representation(adata) for seed, m in models_by_seed.items()}
)
```

```{figure} ../_static/user_guide/sex_de_and_stability.png
:alt: Calibrated donor-bootstrapped RNA DE in CD4 T cells comparing Male vs Female donors on the left, and two-seed native_posterior Spearman correlation histogram on the right.
:width: 100%

Left: calibrated donor-bootstrapped counterfactual RNA DE (`pseudocount=0.5`) in CD4 T cells (Male vs. Female positive control), calling only 12 genes out of 4,000 HVGs while cleanly separating `XIST` ($\text{log}_2\text{FC} = -3.37$) and Y-chromosome genes `RPS4Y1` ($+4.83$), `DDX3Y` ($+1.90$), and `UTY` ($+1.55$) at bootstrap $P(|\text{LFC}| > 0.5) = 1.0$. Right: cross-seed Spearman correlation of `native_posterior` expression across two independent GPU fits on Mulè PBMCs (median $r = 0.951$ across all 83 biological proteins; latent `u` kNN overlap $= 0.38$).
```

## Practical caveats

- **Calibration of `differential_expression()`**: Raising default RNA `pseudocount` to `0.5` brings shuffled 10-vs-10 null splits on Mulè PBMCs down from `58%` to `6%` (`0.08` false genes/split) while keeping `4/4` sex positive-control hits. For formal frequentist error control, pass `n_permutations > 0` or pair with `export_pseudobulk()` + PyDESeq2 / edgeR / dreamlet. Ungrouped DE without `group1`/`group2` is disabled.
- **MDS axis shares & sample sizes**: Label MDS axes with `emb.attrs["variance_share"]` and equalize cells per sample with `max_cells_per_sample`. Always pair `get_sample_divergence(latent="z")` with `audit_sample_effects()` or compare against `latent="u"`.
- **Shift decomposition estimator**: In `decompose_sample_divergence()`, prefer `method="knn"` over `method="gaussian"` (which is sensitive to `ridge`).
- **Matched estimands across seeds**: `combine_hdprovi_seed_results()` verifies that every seed used identical `library_size`, `batch_idx`, `ambient_clean`, `impute_unmeasured`, and `protein_noise_model`.
