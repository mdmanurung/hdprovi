# Cohort statistics, counterfactual DE & stability

In this tutorial, we move from single-cell denoising to **donor-level inference** on the public **Mulè et al. (2022) human PBMC CITE-seq cohort** {cite:p}`Mule_2022`.

Because cells from the same donor are not independent replicates, cell-level tests inflate false positives in multi-donor studies. Using HDProVI's donor-aware latent space `z = z_base(u) + eps(u, sample)`, we walk through a four-step cohort workflow across the 20 healthy Mulè donors (`10 young` vs. `10 old`, `9 M` vs. `11 F`, excluding the `unstained` control via `sample_subset`):

1. Audit effective donor replicate counts and batch confounding.
2. Test cell-type differential abundance and donor-level cell-cloud shifts with null-floor checks.
3. Export pseudobulk counts for formal DE (`PyDESeq2`, `edgeR` QL, `dreamlet`) and downstream scverse tools, alongside exploratory counterfactual DE and unseen-covariate prediction.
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

Next, we run donor-aware differential abundance across cell types with {meth}`~hdprovi.HDProVI.differential_abundance_test`. By default (`method="qlf_nb"`, `normalization="tmm"`), HDProVI fits a donor-by-cell-type quasi-likelihood negative binomial GLM using Robinson–Oshlack pooled TMM effective library sizes, empirical-Bayes quasi-dispersion moderation, and Kish effective degrees of freedom. This model stays calibrated under 10-fold group-correlated imbalance in cell counts and major-lineage compositional shifts. It also supports multi-covariate adjustment (`covariates=["sex", "batch"]`), paired repeated donors (`donor_key`), and continuous donor predictors (`group_key="age"`). The legacy `u`-space kNN density permutation test remains available through `method="knn_permutation"`, which warns whenever group cell counts differ by more than 1.5-fold:

```python
da = model.differential_abundance_test(
    adata=adata,
    group_key="age_group",
    cell_type_key="celltypist",
    covariates=["sex", "batch"],
    sample_subset=donor_ids,
    method="qlf_nb",
    normalization="tmm",
    min_samples_per_group=5,
)

# Continuous donor predictor (e.g., numeric age adjusted for sex and batch)
da_age = model.differential_abundance_test(
    adata=adata,
    group_key="age",
    cell_type_key="celltypist",
    covariates=["sex", "batch"],
    sample_subset=donor_ids,
)
```

```{note}
Two study-design edge cases require explicit configuration:

- **Multiple captures per donor (`donor_key`):** When biological donors span multiple lanes or batches, as in multiplexed pools like `GSE194315`, register per-capture IDs (`donor + "__" + batch`) as `sample_key` so batch-indexed `AmbientProfile` entries map 1-to-1. Then pass `donor_key` (or register it once in `setup_anndata()`) so cohort tests collapse repeated captures to biological donors.
- **Tiny spillover captures:** In full-panel cohorts that include demultiplexing spillover captures with `< 20` cells, filter those captures before fitting or pass `override_missing_proteins=True` so rare zero-count antibodies are not automatically masked as `NaN`.
```

## Visualizing donor clouds with MDS, PERMANOVA, and null-floor audits

To compare whole donor profiles beyond cell-type proportions, we compute pairwise distances between donor cell clouds and test group separation using four complementary diagnostics:

- **Pairwise divergence ({meth}`~hdprovi.HDProVI.get_sample_divergence`):** Computes kNN divergence between donors' cell clouds in `z` (default) or `u` (`latent="u"`), following the GloScope formulation.
- **Classical MDS ({meth}`~hdprovi.HDProVI.get_sample_embedding`):** Embeds the divergence matrix and estimates Procrustes bootstrap stability, storing the variance explained per axis in `emb.attrs["variance_share"]`.
- **Group test ({meth}`~hdprovi.HDProVI.sample_group_test`):** Runs PERMANOVA and PERMDISP, automatically selecting heteroscedastic `Wd_star` when group sizes are unbalanced and exact `F` when balanced.
- **Null-floor audit & shift decomposition ({meth}`~hdprovi.HDProVI.audit_sample_effects`, {meth}`~hdprovi.HDProVI.decompose_sample_divergence`):** Compares between-donor divergence against a half-sample split null floor, skipping samples with fewer than `2 * (k + 1)` cells rather than shrinking `k`. It also separates cell-type composition shifts from size-matched within-type cell-state shifts (`random_state=0`, kNN conditional KL).

We equalize cell counts per donor with `max_cells_per_sample=250` before computing divergence, then run the embedding, group test, null-floor audit, and shift decomposition:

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

Left: donor-aware differential abundance (`old - young`, so negative scores indicate depletion in older donors; note that the x-axis label in the rendered image is inverted). Right: classical MDS of donor cell clouds in `z` colored by `age_group` with PERMANOVA and Procrustes bootstrap stability.
```

### What we observe

On the left, older donors show lower abundance of MAIT and Tcm/Naive cytotoxic T cells, consistent with age-related immune remodeling. The p-values printed on the panel are unadjusted; use `padj` for formal calls. Sex is also unbalanced across age groups (`3/10` young vs. `6/10` old donors are male) and was not adjusted for in this univariable screen.

On the right, classical MDS in `z` separates `young` and `old` donors (PERMANOVA $R^2 = 0.13$, $p = 0.004$; Procrustes bootstrap $r = 0.97$). Treat the audit SNR ratio as a qualitative diagnostic rather than an exact point estimate; inspect the null-floor distribution directly and compare results against `latent="u"`.

```{tip}
To attribute group-level shifts to RNA versus native protein within each cell type, call {meth}`~hdprovi.HDProVI.attribute_sample_shifts`. Always label MDS axes using `emb.attrs["variance_share"]` and equalize sample sizes with `max_cells_per_sample`.
```

## Exporting pseudobulk counts for formal DE and scverse tools

For **formal replicate-aware hypothesis testing** (`PyDESeq2`, `edgeR` QL, `dreamlet`), export donor-by-cell-type pseudobulk containers with {meth}`~hdprovi.HDProVI.export_pseudobulk`. Pass `adata_full` and `wt_decoder` if you want all expressed genes exported alongside `rna_ambient_clean` and `rna_counts_denoised`:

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

Each exported `AnnData` stores raw integer RNA counts in `.X` and `.layers["counts"]`, together with `n_protein_cells` and `mean_log_ambient_burden` in `.obs`. Whenever `model` (or `wt_decoder`) was fitted with `rna_ambient_profile`, it also adds the ambient-clean RNA layers `layers["rna_ambient_clean"]` and `layers["rna_counts_denoised"]`. Protein summaries are stored in `.obsm["protein_raw"]`, `.obsm["protein_native"]`, `.obsm["protein_native_mean"]`, `.obsm["protein_background"]`, and `.obsm["protein_gated"]`. With `as_mudata=True`, the `protein` modality casts finite integer protein sums to `int64` for `PyDESeq2` or `inmoose`, and attaches `layers["measured_mask"]` and `var["n_measured_samples"]` so partial-panel antibodies are never mistaken for biological zeros.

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

Populate `X_hdprovi_u` on `adata`, load `adata` into `Milo`, and build the kNN graph directly on the HDProVI cell-state latent space:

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

- **RNA formal DE:** Fit `PyDESeq2`, `edgeR` QL, or `dreamlet` to raw integer counts (`.X` / `.layers["counts"]`) with `~ batch + condition`. Use `.layers["rna_ambient_clean"]` for ambient-clean effect sizes and ambient-RNA diagnostics; do not pass floating-point ambient-clean sums into NB count GLMs.
- **Protein formal DE:** Fit count GLMs to `.obsm["protein_raw"]` with `batch` and `.obs["mean_log_ambient_burden"]` as donor-level covariates, and use `.obsm["protein_native"]` and `.obsm["protein_background"]` for ambient-clean effect sizes. Treating rounded `native_posterior` sums as raw NB counts inflates false positives in formal count GLMs.
```

## Running exploratory counterfactual DE and covariate transfer

For **exploratory** donor-level counterfactual screening from ambient-clean decoding, call {meth}`~hdprovi.HDProVI.differential_expression` with explicit `group1` and `group2` labels or a continuous or binary `covariate_key` such as `"age"`. Ungrouped DE without `group1`/`group2` or `covariate_key` is disabled, and mixed partially paired designs raise `ValueError`. The method supports collapsing repeated captures via `donor_key`, donor-level OLS covariate adjustment (`covariates=["sex", "batch"]`), common-support `admissibility` filtering across contrasted donors, whole-transcriptome contrasts with `wt_decoder`, and batch-averaged geometric-mean decoding when `transform_batch=None` (which excludes unstained and RNA-only batches from protein batch averaging).

Default safeguards built into `differential_expression()` include:

- **Counterfactual RNA size-factor normalization (`normalize_size_factors="auto"`):** Applies group-blind DESeq2 median-of-ratios normalization across donors' counterfactual RNA means whenever `delta > 0` (`delta >= 0.2` for `decoder_mode="drvi"`), removing softmax compositional drift without degrading `delta=0` calibration.
- **Group-blind protein prior filtering (`min_protein_mean=1.0`, `min_protein_fg_prob=0.05`):** Excludes unexpressed or background-dominated antibodies before estimating the Smyth empirical-Bayes prior variance `s0_sq`, recording those flags in `excluded_low_expression` and `mean_fg_prob`.
- **Observed raw pseudobulk diagnostics:** Appends `raw_mean_g1`, `raw_mean_g2`, `raw_lfc`, `pct_nonzero_g1`, `pct_nonzero_g2`, and `n_donors_nonzero` so you can check counterfactual hits directly against observed counts.
- **Opt-in modes:** Pass `protein_mode="native_posterior"` to test efficiency-harmonized protein posteriors on observed cells, recovering within-state protein shifts absorbed by `u`. Pass `pseudocount="auto"` for a group-blind near-zero RNA pseudocount that scales automatically between 4,000 HVGs and whole-transcriptome decoding.

For feature ranking, prefer the composite-null empirical-Bayes moderated t-test columns (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`) over the legacy Dirichlet donor-bootstrap columns (`lfc_mean`, `prob_de`, `expected_fdr`, `is_de_fdr`). This McCarthy & Smyth (2009) `limma::treat` test evaluates $H_0: |\text{LFC}| \le \delta$ and reduces to Smyth (2004) at `delta=0`. Calling {meth}`~hdprovi.HDProVI.get_sample_covariate_effects` with `include_features=True` returns the same donor-level EB-t statistics and BH FDRs:

```python
de_sex = model.differential_expression(
    adata,
    group1="M",
    group2="F",
    group_key="sex",
    covariates=["age_group", "batch"],
    cell_type_key="celltypist",
    cell_type="Tcm/Naive helper T cells",
    n_bootstrap=200,
    n_permutations=500,  # vectorized delta-consistent / Freedman-Lane donor permutations
)
sig_rna = de_sex["rna"].query("is_de_eb")

# Continuous donor predictor with opt-in auto pseudocount and native_posterior protein DE
de_age = model.differential_expression(
    adata,
    covariate_key="age",
    covariates=["sex", "batch"],
    cell_type_key="celltypist",
    cell_type="Tcm/Naive helper T cells",
    pseudocount="auto",
    protein_mode="native_posterior",
)
```

### Opt-in interpretable RNA programs (`decoder_mode="drvi"`)

By default, HDProVI uses the standard MLP RNA decoder (`decoder_mode="mlp"`), which remains our recommendation for routine cohort integration and denoising. When you want **disentangled, directly interpretable RNA gene programs**, switch to the DRVI-style split-additive `logsumexp` RNA decoder (`decoder_mode="drvi"`), which leaves the physical `ambient_isotype` protein decoder unchanged, and aggregate across 3–5 seeds with {func}`~hdprovi.consensus_drvi_programs`:

```python
from hdprovi import HDProVI, consensus_drvi_programs

model_drvi = HDProVI(
    adata,
    sample_key="sample",
    ambient_profile=ambient,
    isotype_names=isotype_names,
    n_latent=30,
    decoder_mode="drvi",
)
model_drvi.train()

# Single-seed split activity, gene scores, and donor EB-t split tests
split_eff = model_drvi.get_split_effects(adata, method="both", top_n=15)
split_de = model_drvi.test_split_effects(
    adata,
    group1="old",
    group2="young",
    group_key="age_group",
    covariates=["sex", "batch"],
    cell_type_key="celltypist",
    cell_type="Tcm/Naive helper T cells",
)

# Multi-seed consensus across independently trained DRVI seeds (recommended)
cons = consensus_drvi_programs(drvi_models_by_seed, adata)
repro_programs = cons["programs"].query("tier == 'reproducible'")
```

See [Interpretable gene programs (DRVI)](drvi_programs.md) for the full single-seed DRVI and multi-seed consensus walkthrough, posterior-collapse and sample-dominance diagnostics, rare-cell program extraction and scaling beyond HVGs, and guidance on choosing among alternative gene-program workflows.

```{warning}
Treat `differential_expression()` as exploratory screening rather than formal hypothesis testing:

- **Prefer `is_de_eb` over legacy `is_de_fdr`:** The composite-null empirical-Bayes moderated t-test (`is_de_eb`) controls global-null false positives much more tightly than the legacy donor bootstrap (`is_de_fdr`).
- **Shared-decoder spillover under a partial null:** When true donor effects shift a subset of features, decoding through a shared latent space can leak signal onto correlated null genes, especially in small groups (`< 6` donors per group).
- **Formal confirmation:** Confirm reported DE hits on raw pseudobulk counts via {meth}`~hdprovi.HDProVI.export_pseudobulk`.
```

### Unseen covariate prediction and optimal-transport pairing

Two companion methods extend counterfactual decoding beyond two-group contrasts:

- **{meth}`~hdprovi.HDProVI.predict_covariate_counterfactual`:** Fits a scale-invariant standardized ridge model over sample covariates to predict unseen combinations, returning an `xarray.Dataset` with `z_cf`, `rna_rate`, `protein_native`, and per-profile out-of-distribution (OOD) flags (`leverage`, `is_extrapolation`, `is_unseen_combination`).
- **{meth}`~hdprovi.HDProVI.ot_counterfactual_pairing`:** Estimates per-cell individual treatment effects (ITEs; `ite_rna`, `ite_protein_native`) between two groups using unbalanced Sinkhorn optimal transport. Poorly supported cells are flagged in `group1_cells["low_support"]` and have their ITEs masked to `NaN`.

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

Because neural variational inference introduces run-to-run variability across random initializations, we recommend refitting at least two independent seeds before finalizing biological claims, and 3–5 seeds for DRVI gene-program discovery. HDProVI provides four helpers for cross-seed evaluation:

- {func}`~hdprovi.combine_hdprovi_seed_results`: Combines counterfactual draw `Dataset`s across seeds, reports within-seed and between-seed SD separately, and verifies that estimands match (`library_size`, `transform_batch`, `ambient_clean`, `impute_unmeasured`, and `protein_noise_model`).
- {func}`~hdprovi.summarize_protein_seed_stability`: Computes cross-seed protein rank correlations on `native_posterior` (default) or `native`.
- {func}`~hdprovi.latent_stability` and {func}`~hdprovi.diagnostics.check_seed_stability`: Quantify latent `u` kNN neighborhood preservation across seeds.
- {func}`~hdprovi.consensus_drvi_programs`: Clusters DRVI splits scored by minimum-energy knockout across seeds into `reproducible`, `partial`, and `singleton` gene programs, annotated with sample-dominance and batch diagnostics.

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

Below, we show the Male-versus-Female CD4 T-cell DE positive control from the previous section (left) alongside the two-seed `native_posterior` stability distribution across all 83 biological proteins (right):

```{figure} ../_static/user_guide/sex_de_and_stability.png
:alt: Calibrated donor-bootstrapped RNA DE in CD4 T cells comparing Male vs Female donors on the left, and two-seed native_posterior Spearman correlation histogram on the right.
:width: 100%

Left: exploratory counterfactual RNA DE in CD4 T cells comparing Male versus Female Mulè donors. Right: cross-seed Spearman correlation of `native_posterior` across two independent GPU fits on all 83 biological proteins.
```

### What we observe

- **Sex DE positive control (left):** Recovers `XIST` ($\text{log}_2\text{FC} \approx -3.4$) alongside Y-chromosome transcripts (`RPS4Y1`, `DDX3Y`, `UTY`) at bootstrap $P(|\text{LFC}| > 0.5) = 1.0$. For routine reporting, filter with `is_de_eb` rather than legacy `is_de_fdr` and confirm key hits on raw pseudobulk counts.
- **Cross-seed stability (right):** `native_posterior` rankings remain highly consistent across independent GPU fits (median Spearman $r = 0.948$ across all 83 biological proteins; latent `u` kNN overlap $= 0.42$).

## Next steps

- **[Interpretable gene programs (DRVI)](drvi_programs.md):** Discover reproducible multi-seed RNA programs with `decoder_mode="drvi"` and `consensus_drvi_programs()`.
- **[MuData, partial panels & query mapping](mudata_and_query.md):** Map new query donors onto a trained reference and work natively with `MuData`.
- **[Reading the outputs](outputs.md):** Check scales, units, and diagnostic flags for every cohort helper.
- **[Scope and limits](../scope.md):** Review sample-size and design requirements for donor-level tests.
