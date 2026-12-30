# Cohort statistics, counterfactual DE & stability

This guide covers donor-level downstream analysis on the public **Mulè et al. (2022) human PBMC CITE-seq cohort** (20 healthy donors: 10 `young` vs. 10 `old`, 9 `M` vs. 11 `F`; excluding the `unstained` control via `sample_subset`), fitted with HDProVI's default KL-warm-up-gated training and modality dropout.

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
    group_key="age_group",
    cell_type_key="celltypist",
    sample_subset=donor_ids,
    k=30,
    min_samples_per_group=5,
    n_permutations=199,
)
```

## 2. Sample-cloud MDS, PERMANOVA & null-floor audit

{meth}`~hdprovi.HDProVI.get_sample_divergence` computes pairwise divergence between donors' cell clouds in `z` (default) or `u` (`latent="u"`). Pair it with {meth}`~hdprovi.HDProVI.get_sample_embedding` (classical MDS with Procrustes bootstrap stability), {meth}`~hdprovi.HDProVI.sample_group_test` (PERMANOVA / PERMDISP, automatically using heteroscedastic `Wd_star` whenever group sizes are unbalanced and exact `F` when balanced), {meth}`~hdprovi.HDProVI.decompose_sample_divergence` (size-matched composition vs. within-type cell-state shifts), and {meth}`~hdprovi.HDProVI.audit_sample_effects` (half-sample null floor, skipping samples below `2 * (k + 1)` cells rather than shrinking `k`):

```python
div = model.get_sample_divergence(adata, k=15, latent="z", max_cells_per_sample=250)
div_donors = div.loc[donor_ids, donor_ids].copy()
div_donors.attrs = dict(div.attrs)

emb = model.get_sample_embedding(divergence=div_donors, n_bootstrap=10)
perm = model.sample_group_test("age_group", divergence=div_donors, adata=adata, min_samples_per_group=5)
audit = model.audit_sample_effects(adata=adata, k=15, n_splits=2)
decomp_div = model.decompose_sample_divergence("celltypist", adata=adata, k=10)
```

```{figure} ../_static/user_guide/cohort_age_and_clouds.png
:alt: Donor-aware differential abundance across age groups on the left, and classical MDS sample embedding with PERMANOVA and null-floor audit SNR on the right.
:width: 100%

Left: donor-aware differential abundance across age groups in the 20 Mulè PBMC donors, with fewer MAIT and Tcm/Naive cytotoxic T cells in older donors, as expected with age. The printed p-values are not adjusted for the number of cell types; use `padj` for calls. Sex is unbalanced between the age groups (3 of 10 young and 6 of 10 old donors are male) and was not adjusted for. Right: classical MDS of donor cell clouds in `z` colored by `age_group` (PERMANOVA $R^2=0.13$, $p=0.004$; Procrustes bootstrap $r=0.97$). Do not quote the audit ratio in the panel title: it was `12.7` in this fit and `224.4` in another fit of the same data.
```

You can also attribute group-level shifts to RNA vs. native protein per cell type with {meth}`~hdprovi.HDProVI.attribute_sample_shifts`.

## 3. Pseudobulk export, counterfactual DE & covariate transfer

For formal replicate-aware hypothesis testing (PyDESeq2, edgeR, dreamlet), export donor-by-cell-type pseudobulk tables with {meth}`~hdprovi.HDProVI.export_pseudobulk` (passing `adata_full` and `wt_decoder` when you want all expressed genes exported alongside `rna_ambient_clean` / `rna_counts_denoised`):

```python
pb = model.export_pseudobulk(adata, cell_type_key="celltypist", min_cells=10)
# Each AnnData (donors x genes) stores raw RNA counts in .X / .layers["counts"],
# n_protein_cells in .obs, optional rna_ambient layers when rna_ambient=True,
# and protein matrices in .obsm["protein_raw"], .obsm["protein_native"],
# .obsm["protein_native_mean"], .obsm["protein_background"], and .obsm["protein_gated"].
```

Test raw integer RNA counts in `.X` / `.layers["counts"]` directly with edgeR, PyDESeq2, or dreamlet (do not feed float `.layers["rna_ambient_clean"]` sums into negative-binomial count GLMs; use `rna_ambient_clean` for effect sizes and ambient diagnostics). For formal **protein** count-GLM p-values, fit the GLM to `.obsm["protein_raw"]` with `batch` and `.obs["mean_log_ambient_burden"]` as donor-level covariates, and use `.obsm["protein_native"]` / `.obsm["protein_background"]` for ambient-clean effect sizes and soup filtering (see the caveat below).

For **exploratory** donor-level counterfactual screening directly from ambient-clean decoding, pass explicit `group1` and `group2` to {meth}`~hdprovi.HDProVI.differential_expression` (supporting `donor_key` multi-capture collapse, common-support `admissibility` intersection across contrasted donors, `wt_decoder` whole-transcriptome contrasts, and batch-averaged geometric-mean decoding when `transform_batch=None`, excluding unstained/RNA-only batches from protein batch averaging). Prefer the McCarthy & Smyth (2009) `limma::treat` composite-null Empirical-Bayes moderated t-test columns (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`, testing $H_0: |\text{LFC}| \le \delta$ and reducing to Smyth 2004 when `delta=0`) over the legacy Dirichlet donor-bootstrap columns (`lfc_mean`, `prob_de`, `expected_fdr`, `is_de_fdr`). Because counterfactual profiles come from a shared VAE decoder, true donor shifts in a subset of features can spill onto correlated null genes (**partial-null shared-decoder pleiotropy**); treat `is_de_eb` as exploratory screening and confirm formal DE claims with raw pseudobulk count GLMs from {meth}`~hdprovi.HDProVI.export_pseudobulk`:

```python
de_sex = model.differential_expression(
    adata,
    group1="M",
    group2="F",
    group_key="sex",
    cell_type_key="celltypist",
    cell_type="Tcm/Naive helper T cells",
    n_bootstrap=200,
    n_permutations=500,  # vectorized delta-consistent donor permutations
)
sig_rna = de_sex["rna"].query("is_de_eb")
```

To predict counterfactual responses for unseen covariate combinations or estimate per-cell individual treatment effects between two groups, use {meth}`~hdprovi.HDProVI.predict_covariate_counterfactual` (scale-invariant standardized ridge with automatic OOD leverage warnings) and {meth}`~hdprovi.HDProVI.ot_counterfactual_pairing` (unbalanced Sinkhorn OT with `low_support` masking):

```python
import pandas as pd

cf_pred = model.predict_covariate_counterfactual(
    adata,
    sample_cov_keys=["sex", "age_group"],
    target_covariates=pd.DataFrame(
        {"sex": ["F", "M"], "age_group": ["young", "young"]},
        index=["F_young", "M_young"],
    ),
    sample_subset=donor_ids,
)
ot_ite = model.ot_counterfactual_pairing(adata, group1="M", group2="F", group_key="sex")
```

## 4. Multi-seed uncertainty & stability

To separate Monte Carlo variance from training-seed variability across independent fits, combine counterfactual draws with {func}`~hdprovi.combine_hdprovi_seed_results` and summarize stability with {func}`~hdprovi.summarize_protein_seed_stability` (supporting `component="native_posterior"` or `"native"`), {func}`~hdprovi.latent_stability`, and {func}`~hdprovi.diagnostics.check_seed_stability`:

```python
from hdprovi import combine_hdprovi_seed_results, latent_stability, summarize_protein_seed_stability

prot_stab = summarize_protein_seed_stability(
    {seed: m.get_protein_noise_decomposition(adata, n_draws=5) for seed, m in models_by_seed.items()},
    component="native_posterior",
)
lat_stab = latent_stability(
    {seed: m.get_latent_representation(adata) for seed, m in models_by_seed.items()}
)
```

```{figure} ../_static/user_guide/sex_de_and_stability.png
:alt: Calibrated donor-bootstrapped RNA DE in CD4 T cells comparing Male vs Female donors on the left, and two-seed native_posterior Spearman correlation histogram on the right.
:width: 100%

Left: counterfactual RNA DE in CD4 T cells (Male vs. Female positive control), cleanly separating `XIST` ($\text{log}_2\text{FC} \approx -3.4$) and Y-chromosome genes `RPS4Y1`, `DDX3Y`, and `UTY` at bootstrap $P(|\text{LFC}| > 0.5) = 1.0$ (with `10` total genes called across 4,000 HVGs in `experiments/figures/output/tables/number_ledger.md`). Right: cross-seed Spearman correlation of `native_posterior` expression across two independent GPU fits on Mulè PBMCs (median $r = 0.948$ across all 83 biological proteins; latent `u` kNN overlap $= 0.42$).
```

## Practical caveats

- **Exploratory scope of `differential_expression()` and formal count-GLM DE**: `differential_expression()` reports McCarthy & Smyth (2009) `limma::treat` composite-null Empirical-Bayes moderated t-test statistics (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`) alongside legacy donor-bootstrap summaries (`lfc_mean`, `prob_de`, `expected_fdr`, `is_de_fdr`). Under a global null, `is_de_eb` controls false discoveries tightly (`0%` RNA and `0–1%` protein FWER across 100 shuffled 10-vs-10 Mulè splits, vs. `11–12%` for legacy `is_de_fdr`; `experiments/figures/output/tables/fig4_de_null_100.tsv`). However, when a real donor effect is present on a subset of genes, decoding through a shared latent space can induce **partial-null shared-decoder pleiotropy** on correlated null genes (in the planted-program simulation `experiments/figures/output/tables/ed5_de_power_fdr.tsv`, `N=4` donors/group yields `0.50` FDP for EB-t and `0.44` for `is_de_fdr` before dropping to `0.00` for EB-t at `N >= 6`, whereas pseudobulk `edgeR` and `PyDESeq2` stay at `0.00` FDP across `N=4..8`). Use `is_de_eb` for exploratory screening, and for formal DE claims run PyDESeq2, edgeR QL, or dreamlet on raw integer RNA counts (`.X` / `.layers["counts"]`) and raw protein counts (`.obsm["protein_raw"]` with `batch` and `.obs["mean_log_ambient_burden"]` covariates, since unadjusted edgeR QL on rounded `native_posterior` rejected in `28%` vs. `4%` on `protein_raw`). `n_permutations` adds vectorized `delta`-consistent donor-level p-values; ungrouped DE without `group1`/`group2` is disabled, and mixed partially-paired designs raise `ValueError`.
- **MDS axis shares & sample sizes**: Label MDS axes with `emb.attrs["variance_share"]` and equalize cells per sample with `max_cells_per_sample`. Always pair `get_sample_divergence(latent="z")` with `audit_sample_effects()` or compare against `latent="u"`.
- **kNN parity with R GloScope**: `get_sample_divergence()` uses the k-nearest-neighbour estimator, which matches R GloScope 1.4.0 and 2.0.1 to `1e-13` (`tests/test_gloscope.py`).
- **Shift decomposition estimator**: `decompose_sample_divergence()` uses the size-matched (`random_state=0`) kNN conditional KL estimator (requiring at least `k + 1` cells per cell type and sample) so results do not depend on a covariance ridge or unequal cell-type sizes.
- **Multiplexed pools & tiny spillover captures**: When biological donors are multiplexed across multiple batches or lanes (as in `GSE194315`), register per-capture IDs (`donor + "__" + batch`) as `sample_key` so batch-indexed `AmbientProfile` maps 1-to-1, and pass `donor_key` (or register it once in `setup_anndata`) so `sample_group_test()`, `differential_abundance_test()`, and `differential_expression()` collapse repeated captures to biological donors rather than treating captures as independent replicates. On full-panel assays that contain tiny (`< 20`-cell) demultiplexing spillover captures, pass `override_missing_proteins=True` (or drop spillover captures before fitting) so rare zero-count proteins are not auto-masked as partial-panel `NaN`s.
- **Matched estimands across seeds**: `combine_hdprovi_seed_results()` verifies that every seed used identical `library_size`, `transform_batch`, `ambient_clean`, `impute_unmeasured`, and `protein_noise_model`.
