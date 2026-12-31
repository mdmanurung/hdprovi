# Cohort statistics, counterfactual DE & stability

In this tutorial, we move from single-cell denoising to **donor-level inference** on the public **Mulè et al. (2022) human PBMC CITE-seq cohort** {cite:p}`Mule_2022`.

Because cells from the same donor are not independent replicates, cell-level tests inflate false positives in multi-donor studies. HDProVI's donor-aware latent space `z = z_base(u) + eps(u, sample)` supports a structured cohort workflow across the 20 healthy Mulè donors (`10 young` vs. `10 old`, `9 M` vs. `11 F`; excluding the `unstained` control via `sample_subset`):

1. Audit effective donor replicate counts and batch confounding.
2. Test cell-type differential abundance and donor cell-cloud shifts with null-floor checks.
3. Export pseudobulk counts for formal DE (`PyDESeq2`, `edgeR` QL, `dreamlet`) and scverse downstream tools, alongside exploratory counterfactual DE and unseen-covariate prediction.
4. Measure multi-seed uncertainty and stability across independent fits.

## Auditing study design and testing differential abundance

We start by checking effective donor counts and batch–covariate confounding with {func}`~hdprovi.check_design`. Excluding the `unstained` control gives our 20 biological donors:

```python
from hdprovi import check_design

donor_ids = sorted(s for s in adata.obs["sample"].astype(str).unique() if s != "unstained")

design = check_design(
    adata.obs.loc[adata.obs["sample"].isin(donor_ids)],
    sample_key="sample",
    covariate_keys=["age_group", "sex"],
    batch_key="batch",
)
```

Next, we run donor-aware differential abundance across cell types with {meth}`~hdprovi.HDProVI.differential_abundance_test`, aggregating neighborhood density enrichment in `u` at the donor level:

```python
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

```{note}
Two study-design edge cases require explicit configuration:

- **Multiple captures per donor (`donor_key`):** When biological donors span multiple lanes or batches (for example, multiplexed pools as in `GSE194315`), register per-capture IDs (`donor + "__" + batch`) as `sample_key` so batch-indexed `AmbientProfile` maps 1-to-1, and pass `donor_key` (or register it once in `setup_anndata()`) so cohort tests collapse repeated captures to biological donors.
- **Tiny spillover captures:** On full-panel cohorts containing `< 20`-cell demultiplexing spillover captures, pass `override_missing_proteins=True` or filter spillover captures before fitting so rare zero-count antibodies are not auto-masked as `NaN`.
```

## Visualizing donor clouds with MDS, PERMANOVA, and null-floor audits

To compare whole donor profiles beyond cell-type proportions, we compute pairwise donor cell-cloud distances and test group separation using four complementary diagnostics:

- **Pairwise divergence ({meth}`~hdprovi.HDProVI.get_sample_divergence`):** Computes kNN divergence between donors' cell clouds in `z` (default) or `u` (`latent="u"`), matching R `GloScope` 1.4.0 and 2.0.1 to `1e-13` (`tests/test_gloscope.py`).
- **Classical MDS ({meth}`~hdprovi.HDProVI.get_sample_embedding`):** Embeds the divergence matrix with Procrustes bootstrap stability (`emb.attrs["variance_share"]` records variance explained per axis).
- **Group test ({meth}`~hdprovi.HDProVI.sample_group_test`):** Runs PERMANOVA and PERMDISP, automatically selecting heteroscedastic `Wd_star` when group sizes are unbalanced and exact `F` when balanced.
- **Null-floor audit & shift decomposition ({meth}`~hdprovi.HDProVI.audit_sample_effects`, {meth}`~hdprovi.HDProVI.decompose_sample_divergence`):** Compares between-donor divergence against a half-sample split null floor (skipping samples below `2 * (k + 1)` cells rather than shrinking `k`) and decomposes shifts into composition versus size-matched (`random_state=0`, kNN conditional KL) within-type cell-state shifts.

We equalize cell counts per donor via `max_cells_per_sample=250` before computing divergence, then run the embedding, group test, audit, and shift decomposition:

```python
div = model.get_sample_divergence(adata, k=15, latent="z", max_cells_per_sample=250)
div_donors = div.loc[donor_ids, donor_ids].copy()
div_donors.attrs = dict(div.attrs)

emb = model.get_sample_embedding(divergence=div_donors, n_bootstrap=10)
perm = model.sample_group_test(
    "age_group",
    divergence=div_donors,
    adata=adata,
    min_samples_per_group=5,
)
audit = model.audit_sample_effects(adata=adata, k=15, n_splits=2)
decomp_div = model.decompose_sample_divergence("celltypist", adata=adata, k=10)
```

```{figure} ../_static/user_guide/cohort_age_and_clouds.png
:alt: Donor-aware differential abundance across age groups on the left, and classical MDS sample embedding with PERMANOVA and null-floor audit SNR on the right.
:width: 100%

Left: donor-aware differential abundance (`old - young`, so negative scores indicate depletion in older donors; note the rendered image's axis text was flipped and is fixed in `experiments/figures/pbmc_showcase_refit.py`). Right: classical MDS of donor cell clouds in `z` colored by `age_group` with PERMANOVA and Procrustes bootstrap stability.
```

### What we observe

On the left, older donors show depleted MAIT and Tcm/Naive cytotoxic T cells, consistent with age-related immune remodeling. Remember that the printed panel p-values are unadjusted—use `padj` for formal calls, and note that sex is unbalanced across age groups (`3/10` young vs. `6/10` old donors are male) and was not adjusted for in this univariable screen.

On the right, classical MDS in `z` separates `young` and `old` donors (PERMANOVA $R^2 = 0.13$, $p = 0.004$; Procrustes bootstrap $r = 0.97$). Treat the raw audit SNR ratio cautiously as a single point estimate—it was `12.7` in this fit and `224.4` in a separate fit of the same dataset; always inspect the null floor qualitatively and compare against `latent="u"`.

```{tip}
To attribute group-level shifts to RNA versus native protein within each cell type, call {meth}`~hdprovi.HDProVI.attribute_sample_shifts`. Always label MDS axes using `emb.attrs["variance_share"]` and equalize sample sizes with `max_cells_per_sample`.
```

## Exporting pseudobulk counts for formal DE and scverse tools

For **formal replicate-aware hypothesis testing** (`PyDESeq2`, `edgeR` QL, `dreamlet`), export donor-by-cell-type pseudobulk containers with {meth}`~hdprovi.HDProVI.export_pseudobulk` (passing `adata_full` and `wt_decoder` when you want all expressed genes exported alongside `rna_ambient_clean` and `rna_counts_denoised`):

```python
# Per-cell-type dict of AnnData objects (donors x genes + protein obsm matrices)
pb = model.export_pseudobulk(adata, cell_type_key="celltypist", min_cells=10)

# Or export multimodal MuData containers ({"rna": ..., "protein": ...})
# with int64 protein counts and layers["measured_mask"]
pb_mdata = model.export_pseudobulk(
    adata,
    cell_type_key="celltypist",
    min_cells=10,
    as_mudata=True,
)
```

Each exported `AnnData` stores raw integer RNA counts in `.X` / `.layers["counts"]`, `n_protein_cells` and `mean_log_ambient_burden` in `.obs`, ambient-clean RNA layers (`layers["rna_ambient_clean"]` and `layers["rna_counts_denoised"]`) automatically whenever `model` (or `wt_decoder`) was fitted with `rna_ambient_profile`, and protein summaries in `.obsm["protein_raw"]`, `.obsm["protein_native"]`, `.obsm["protein_native_mean"]`, `.obsm["protein_background"]`, and `.obsm["protein_gated"]`. With `as_mudata=True`, the `protein` modality casts finite integer protein sums to `int64` (ready for `PyDESeq2` or `inmoose`) and attaches `layers["measured_mask"]` plus `var["n_measured_samples"]` so partial-panel antibodies are never mistaken for biological zeros.

### Formal donor-level DE with `PyDESeq2`

We subset `pb` to our 20 biological donors (`donor_ids`, excluding `unstained`), fit `DeseqDataSet` on raw integer counts with `~ batch + sex`, and call `.summary()` to populate `results_df`:

```python
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

pb_cd4 = pb["Tcm/Naive helper T cells"]
pb_cd4 = pb_cd4[pb_cd4.obs.index.isin(donor_ids)].copy()

dds = DeseqDataSet(
    counts=pb_cd4.to_df(layer="counts").astype(int),
    metadata=pb_cd4.obs,
    design="~ batch + sex",
)
dds.deseq2()
stat_res = DeseqStats(dds, contrast=["sex", "M", "F"])
stat_res.summary()
res_rna = stat_res.results_df
```

### Pathway and TF activity with `decoupler`

Drop `NaN` Wald statistics from filtered or outlier genes before scoring pathways (`dc.op.progeny`) or transcription factor activity (`dc.op.collectri`) with `decoupler`:

```python
import decoupler as dc

net = dc.op.progeny(organism="human")  # or dc.op.collectri(organism="human") for TFs
acts, pvals = dc.mt.ulm(res_rna[["stat"]].dropna().T, net)
```

### Neighborhood differential abundance with `pertpy` `Milo`

Populate `X_hdprovi_u` onto `adata`, load it into `Milo`, and build the kNN graph directly on the HDProVI cell-state latent space:

```python
import pertpy as pt
import scanpy as sc

model.populate_adata(adata)
milo = pt.tl.Milo()
mdata_milo = milo.load(adata)
sc.pp.neighbors(mdata_milo["rna"], use_rep="X_hdprovi_u")
milo.make_nhoods(mdata_milo["rna"])
```

```{warning}
Keep raw counts and denoised expectations strictly separated in formal count GLMs:

- **RNA formal DE:** Fit `PyDESeq2`, `edgeR` QL, or `dreamlet` to raw integer counts (`.X` / `.layers["counts"]`) with `~ batch + condition`. Use `.layers["rna_ambient_clean"]` for ambient-clean effect sizes and soup diagnostics—do not pass float ambient-clean sums into NB count GLMs.
- **Protein formal DE:** Fit count GLMs to `.obsm["protein_raw"]` with `batch` and `.obs["mean_log_ambient_burden"]` as donor-level covariates, and use `.obsm["protein_native"]` / `.obsm["protein_background"]` for ambient-clean effect sizes. Treating rounded `native_posterior` sums as raw NB counts inflated null `edgeR` QL rejections in Mulè CD4 T cells from `4%` to `28%`.
```

## Running exploratory counterfactual DE and covariate transfer

For **exploratory** donor-level counterfactual screening directly from ambient-clean decoding, pass explicit `group1` and `group2` to {meth}`~hdprovi.HDProVI.differential_expression` (ungrouped DE without `group1`/`group2` is disabled, and mixed partially-paired designs raise `ValueError`). It supports multi-capture `donor_key` collapse, common-support `admissibility` filtering across contrasted donors, `wt_decoder` whole-transcriptome contrasts, and batch-averaged geometric-mean decoding when `transform_batch=None` (excluding unstained and RNA-only batches from protein batch averaging).

Prefer the McCarthy & Smyth (2009) `limma::treat` composite-null Empirical-Bayes moderated t-test columns (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`, testing $H_0: |\text{LFC}| \le \delta$ and reducing to Smyth 2004 at `delta=0`) over the legacy Dirichlet donor-bootstrap columns (`lfc_mean`, `prob_de`, `expected_fdr`, `is_de_fdr`):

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

```{warning}
Treat `differential_expression()` as exploratory screening rather than formal hypothesis testing:

- **Global null:** `is_de_eb` controls FWER tightly (`0%` RNA and `0–1%` protein across 100 shuffled 10-vs-10 Mulè splits, vs. `11–12%` for legacy `is_de_fdr`; `experiments/figures/output/tables/fig4_de_null_100.tsv`).
- **Partial-null shared-decoder pleiotropy:** When true donor effects shift a subset of features, decoding through a shared latent space can spill onto correlated null genes (`0.50` FDP for EB-t and `0.44` for `is_de_fdr` at `N=4` donors/group in `experiments/figures/output/tables/ed5_de_power_fdr.tsv`, dropping to `0.00` for EB-t at `N >= 6`, whereas pseudobulk `edgeR` and `PyDESeq2` stay at `0.00` across `N=4..8`).
- **Formal confirmation:** Confirm reported DE hits on raw pseudobulk counts via {meth}`~hdprovi.HDProVI.export_pseudobulk`.
```

### Unseen covariate prediction and optimal-transport pairing

Two companion methods extend counterfactual decoding beyond two-group contrasts:

- **{meth}`~hdprovi.HDProVI.predict_covariate_counterfactual`:** Fits a scale-invariant standardized ridge model over sample covariates to predict unseen combinations, returning an `xarray.Dataset` with `z_cf`, `rna_rate`, `protein_native`, and per-profile OOD flags (`leverage`, `is_extrapolation`, `is_unseen_combination`).
- **{meth}`~hdprovi.HDProVI.ot_counterfactual_pairing`:** Estimates per-cell individual treatment effects (`ite_rna`, `ite_protein_native`) between two groups via unbalanced Sinkhorn OT, flagging poorly supported cells in `group1_cells["low_support"]` and masking their ITEs to `NaN`.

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

## Measuring multi-seed uncertainty and stability

Because neural variational inference introduces run-to-run variability across random initializations, we recommend refitting at least two independent seeds before finalizing biological claims. HDProVI provides three helpers for cross-seed evaluation:

- {func}`~hdprovi.combine_hdprovi_seed_results`: Combines counterfactual draw `Dataset`s across seeds while reporting within-seed and between-seed SD separately and verifying matched estimands (`library_size`, `transform_batch`, `ambient_clean`, `impute_unmeasured`, and `protein_noise_model`).
- {func}`~hdprovi.summarize_protein_seed_stability`: Computes cross-seed protein rank correlations on `native_posterior` (default) or `native`.
- {func}`~hdprovi.latent_stability` and {func}`~hdprovi.diagnostics.check_seed_stability`: Quantify latent `u` kNN neighborhood preservation across seeds.

```python
from hdprovi import latent_stability, summarize_protein_seed_stability

prot_stab = summarize_protein_seed_stability(
    {seed: m.get_protein_noise_decomposition(adata, n_draws=5) for seed, m in models_by_seed.items()},
    component="native_posterior",
)
lat_stab = latent_stability(
    {seed: m.get_latent_representation(adata) for seed, m in models_by_seed.items()}
)
```

Below, we bring together the Male-versus-Female CD4 T-cell DE positive control from the previous section (left) and the two-seed `native_posterior` stability distribution across all 83 biological proteins (right):

```{figure} ../_static/user_guide/sex_de_and_stability.png
:alt: Calibrated donor-bootstrapped RNA DE in CD4 T cells comparing Male vs Female donors on the left, and two-seed native_posterior Spearman correlation histogram on the right.
:width: 100%

Left: exploratory counterfactual RNA DE in CD4 T cells comparing Male versus Female Mulè donors. Right: cross-seed Spearman correlation of `native_posterior` across two independent GPU fits on all 83 biological proteins.
```

### What we observe

- **Sex DE positive control (left):** Cleanly isolates `XIST` ($\text{log}_2\text{FC} \approx -3.4$) alongside Y-chromosome transcripts (`RPS4Y1`, `DDX3Y`, `UTY`) at bootstrap $P(|\text{LFC}| > 0.5) = 1.0$. The plotted showcase fit calls `9` genes under legacy `is_de_fdr`; in the dedicated `F vs M` benchmark ledger (`experiments/figures/output/tables/number_ledger.md`), the recommended `is_de_eb` test calls `8` genes (100% sex-linked), while legacy `is_de_fdr`, `edgeR`, and `PyDESeq2` each call `10` genes.
- **Cross-seed stability (right):** `native_posterior` rankings remain tightly reproducible across independent GPU fits (median Spearman $r = 0.948$ across all 83 biological proteins; latent `u` kNN overlap $= 0.42$).

## Next steps

- **[MuData, partial panels & query mapping](mudata_and_query.md):** Map new query donors onto a trained reference and work natively with `MuData`.
- **[Reading the outputs](outputs.md):** Check scales, units, and diagnostic flags for every cohort helper.
- **[Scope and limits](../scope.md):** Review sample-size and design requirements for donor-level tests.
