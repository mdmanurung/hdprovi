# Cohort statistics, counterfactual DE & stability

Because cells from the same donor are not independent replicates, cell-level tests inflate false positives in multi-donor studies. Using HDProVI's donor-aware latent space `z = z_base(u) + eps(u, sample)`, this guide covers donor-level design audits and differential abundance, cell-cloud divergence, pseudobulk export for formal DE and scverse tools, exploratory counterfactual DE, and multi-seed stability checks.

## Study design audit and differential abundance

Check effective donor counts and batch–covariate confounding with {func}`~hdprovi.check_design` (excluding non-biological controls such as `unstained`), then test cell-type differential abundance with {meth}`~hdprovi.HDProVI.differential_abundance_test`. By default (`method="qlf_nb"`, `normalization="tmm"`), HDProVI fits a donor-by-cell-type quasi-likelihood negative binomial GLM supporting covariate adjustment (`covariates`), repeated captures (`donor_key`), and continuous predictors:

```python
from hdprovi import check_design

donor_ids = sorted(s for s in adata.obs["sample"].astype(str).unique() if s != "unstained")
design = check_design(
    adata.obs.loc[adata.obs["sample"].isin(donor_ids)],
    sample_key="sample", covariate_keys=["age_group", "sex"], batch_key="batch",
)

da = model.differential_abundance_test(
    adata=adata, group_key="age_group", cell_type_key="celltypist",
    covariates=["sex", "batch"], sample_subset=donor_ids,
    method="qlf_nb", normalization="tmm", min_samples_per_group=5,
)
da_age = model.differential_abundance_test(  # continuous donor predictor
    adata=adata, group_key="age", cell_type_key="celltypist",
    covariates=["sex", "batch"], sample_subset=donor_ids,
)
```

```{note}
- **Multiple captures per donor (`donor_key`):** When donors span multiple lanes or batches, register per-capture IDs (`donor + "__" + batch`) as `sample_key` so batch-indexed `AmbientProfile` entries map 1-to-1, and pass `donor_key` (or register it in `setup_anndata()`) so cohort tests collapse captures to biological donors.
- **Tiny spillover captures:** Filter demultiplexing spillover captures with `< 20` cells before fitting, or pass `override_missing_proteins=True` so rare zero-count antibodies are not masked as `NaN`.
```

## Donor cell-cloud distances, MDS, and audits

Compare whole donor cell clouds beyond cell-type frequencies using pairwise kNN divergence ({meth}`~hdprovi.HDProVI.get_sample_divergence`, following GloScope {cite:p}`Wang_2024`, in `latent="z"` or `"u"`), classical MDS with Procrustes bootstrap stability ({meth}`~hdprovi.HDProVI.get_sample_embedding`, storing variance explained in `emb.attrs["variance_share"]`), PERMANOVA/PERMDISP ({meth}`~hdprovi.HDProVI.sample_group_test`), a half-sample split null-floor audit ({meth}`~hdprovi.HDProVI.audit_sample_effects`), and composition-versus-state shift decomposition ({meth}`~hdprovi.HDProVI.decompose_sample_divergence`):

```python
div = model.get_sample_divergence(adata, k=15, latent="z", max_cells_per_sample=250)
div_donors = div.loc[donor_ids, donor_ids].copy()
div_donors.attrs = dict(div.attrs)
emb = model.get_sample_embedding(divergence=div_donors, n_bootstrap=10)
perm = model.sample_group_test("age_group", divergence=div_donors, adata=adata, min_samples_per_group=5)
audit = model.audit_sample_effects(adata=adata, k=15, n_splits=2)
decomp_div = model.decompose_sample_divergence("celltypist", adata=adata, k=10)
```

```{tip}
Call {meth}`~hdprovi.HDProVI.attribute_sample_shifts` to separate RNA versus native protein contributions within each cell type. Equalize cell counts with `max_cells_per_sample` and label MDS axes from `emb.attrs["variance_share"]`.
```

## Pseudobulk export for formal DE and scverse tools

Export donor-by-cell-type pseudobulk containers with {meth}`~hdprovi.HDProVI.export_pseudobulk` for formal replicate-aware DE (`PyDESeq2`, `edgeR` QL, `dreamlet`); pass `adata_full` and `wt_decoder` to include all expressed genes. Each exported `AnnData` holds raw integer RNA counts in `.X` / `layers["counts"]`, `n_protein_cells` and `mean_log_ambient_burden` in `.obs`, ambient-clean RNA layers (`rna_ambient_clean`, `rna_counts_denoised`) when `rna_ambient_profile` was supplied, and protein matrices in `.obsm` (`protein_raw`, `protein_native`, `protein_native_mean`, `protein_background`, `protein_gated`). Setting `as_mudata=True` returns multimodal `MuData` containers with `int64` protein counts, `layers["measured_mask"]`, and `var["n_measured_samples"]`:

```python
import decoupler as dc
import pertpy as pt
import scanpy as sc
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

# Export per-cell-type AnnData dict (or MuData with int64 protein counts + measured_mask)
pb = model.export_pseudobulk(adata, cell_type_key="celltypist", min_cells=10)
pb_mdata = model.export_pseudobulk(adata, cell_type_key="celltypist", min_cells=10, as_mudata=True)

# 1. Donor-level RNA DE on raw integer counts (PyDESeq2)
pb_cd4 = pb["Tcm/Naive helper T cells"]
pb_cd4 = pb_cd4[pb_cd4.obs.index.isin(donor_ids)].copy()
dds = DeseqDataSet(
    counts=pb_cd4.to_df(layer="counts").astype(int), metadata=pb_cd4.obs, design="~ batch + sex"
)
dds.deseq2()
stat_res = DeseqStats(dds, contrast=["sex", "M", "F"])
stat_res.summary()
res_rna = stat_res.results_df

# 2. Pathway or TF activity (decoupler; drop NaN Wald statistics first)
net = dc.op.progeny(organism="human")  # or dc.op.collectri(organism="human")
acts, pvals = dc.mt.ulm(res_rna[["stat"]].dropna().T, net)

# 3. Neighborhood differential abundance on X_hdprovi_u (pertpy Milo)
model.populate_adata(adata)
milo = pt.tl.Milo()
mdata_milo = milo.load(adata)
sc.pp.neighbors(mdata_milo["rna"], use_rep="X_hdprovi_u")
milo.make_nhoods(mdata_milo["rna"])
```

```{warning}
Keep raw counts and denoised expectations separate in formal count GLMs:

- **RNA:** Fit `PyDESeq2`, `edgeR` QL, or `dreamlet` on raw integer counts (`.X` / `layers["counts"]`) with `~ batch + condition`; reserve `layers["rna_ambient_clean"]` for effect sizes and ambient diagnostics.
- **Protein:** Fit count GLMs on `.obsm["protein_raw"]` with `batch` and `.obs["mean_log_ambient_burden"]` as donor covariates; use `.obsm["protein_native"]` and `.obsm["protein_background"]` for ambient-clean effect sizes rather than passing rounded posteriors into NB GLMs.
```

## Exploratory counterfactual DE and covariate transfer

For **exploratory** donor-level screening, call {meth}`~hdprovi.HDProVI.differential_expression` with `group1`/`group2` or a binary/continuous `covariate_key` (ungrouped DE is disabled; mixed partially paired designs raise `ValueError`). It supports `donor_key`, `covariates`, `admissibility` filtering, `wt_decoder`, and batch-averaged decoding (`transform_batch=None`, excluding unstained and RNA-only batches for proteins), alongside `normalize_size_factors="auto"`, group-blind protein prior filtering (`min_protein_mean=1.0`, `min_protein_fg_prob=0.05`), and observed pseudobulk diagnostics (`raw_mean_g1`, `raw_mean_g2`, `raw_lfc`, `n_donors_nonzero`).

Pass `protein_mode="native_posterior"` to test efficiency-harmonized observed-cell protein posteriors and `pseudocount="auto"` for scale-adaptive RNA pseudocounts. Rank hits using empirical-Bayes moderated t-test columns (`eb_lfc`, `eb_t_stat`, `eb_pvalue`, `eb_fdr`, `is_de_eb`) rather than legacy bootstrap columns (`is_de_fdr`); {meth}`~hdprovi.HDProVI.get_sample_covariate_effects` (`include_features=True`) returns the same donor-level EB-t statistics and BH FDRs:

```python
de_sex = model.differential_expression(
    adata, group1="M", group2="F", group_key="sex", covariates=["age_group", "batch"],
    cell_type_key="celltypist", cell_type="Tcm/Naive helper T cells",
    n_bootstrap=200, n_permutations=500,
)
sig_rna = de_sex["rna"].query("is_de_eb")

de_age = model.differential_expression(
    adata, covariate_key="age", covariates=["sex", "batch"],
    cell_type_key="celltypist", cell_type="Tcm/Naive helper T cells",
    pseudocount="auto", protein_mode="native_posterior",
)
```

For disentangled, directly interpretable RNA gene programs (`decoder_mode="drvi"`) and multi-seed program consensus, see [Interpretable gene programs (DRVI)](drvi_programs.md).

```{warning}
Treat `differential_expression()` as exploratory screening, not formal hypothesis testing: prefer `is_de_eb` over legacy `is_de_fdr`, expect shared-decoder spillover onto correlated null features under partial nulls (especially with `< 6` donors per group), and confirm reported hits on raw pseudobulk counts via {meth}`~hdprovi.HDProVI.export_pseudobulk`.
```

### Unseen covariate prediction and optimal-transport pairing

Use {meth}`~hdprovi.HDProVI.predict_covariate_counterfactual` to predict unseen covariate combinations (`z_cf`, `rna_rate`, `protein_native`, and OOD flags `leverage`, `is_extrapolation`, `is_unseen_combination`) and {meth}`~hdprovi.HDProVI.ot_counterfactual_pairing` to estimate per-cell individual treatment effects (`ite_rna`, `ite_protein_native`, masking `low_support` cells to `NaN`):

```python
import pandas as pd

targets = pd.DataFrame(
    {"sex": ["F", "M"], "age_group": ["young", "young"]}, index=["F_young", "M_young"]
)
cf_pred = model.predict_covariate_counterfactual(
    adata, sample_cov_keys=["sex", "age_group"], target_covariates=targets, sample_subset=donor_ids
)
ot_ite = model.ot_counterfactual_pairing(adata, group1="M", group2="F", group_key="sex")
```

## Multi-seed uncertainty and stability

Refit at least two independent seeds before finalizing claims (3–5 seeds for DRVI programs) and assess cross-seed agreement with:

- {func}`~hdprovi.combine_hdprovi_seed_results`: Combines counterfactual draw `Dataset`s across seeds, separates within-seed and between-seed SD, and checks matching estimand settings.
- {func}`~hdprovi.summarize_protein_seed_stability`: Computes cross-seed protein rank correlations on `native_posterior` (default) or `native`.
- {func}`~hdprovi.latent_stability` and {func}`~hdprovi.diagnostics.check_seed_stability`: Measure latent `u` kNN neighborhood preservation across seeds.
- {func}`~hdprovi.consensus_drvi_programs`: Clusters DRVI splits across seeds into `reproducible`, `partial`, and `singleton` programs.

```python
from hdprovi import latent_stability, summarize_protein_seed_stability

prot_stab = summarize_protein_seed_stability(
    {s: m.get_protein_noise_decomposition(adata, n_draws=5) for s, m in models_by_seed.items()},
    component="native_posterior",
)
lat_stab = latent_stability({s: m.get_latent_representation(adata) for s, m in models_by_seed.items()})
```

## Next steps

- **[Interpretable gene programs (DRVI)](drvi_programs.md):** Discover reproducible multi-seed RNA programs with `decoder_mode="drvi"`.
- **[MuData, partial panels & query mapping](mudata_and_query.md):** Map query donors onto a trained reference and work with `MuData`.
- **[Reading the outputs](outputs.md):** Check scales, units, and diagnostic flags for cohort helpers.
- **[Scope and limits](../scope.md):** Review sample-size and design requirements for donor-level tests.
