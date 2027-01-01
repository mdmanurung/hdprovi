# Interpretable gene programs (DRVI)

Discover sparse, reproducible RNA gene programs using HDProVI's opt-in DRVI-style split-additive RNA decoder (`decoder_mode="drvi"`) {cite:p}`Moinfar_2024` with multi-seed {func}`~hdprovi.consensus_drvi_programs`. Keep the default MLP decoder (`decoder_mode="mlp"`) for routine integration, protein denoising, and counterfactual DE; enable `decoder_mode="drvi"` when you want each latent split to map to an additive RNA program while keeping the `ambient_isotype` protein decoder and `u -> z` donor hierarchy intact.

## Single-seed setup and inspection

Register raw counts with {meth}`~hdprovi.HDProVI.setup_anndata` (or {meth}`~hdprovi.HDProVI.setup_mudata`) and initialize {class}`~hdprovi.HDProVI` with `decoder_mode="drvi"` (default `drvi_kwargs`: `n_split=n_latent`, `reuse_weights="everywhere"`, `n_hidden=128`):

```python
import scvi
from hdprovi import HDProVI, plot_latent_dimension_stats

HDProVI.setup_anndata(adata, layer="counts", protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
scvi.settings.seed = 0
model_drvi = HDProVI(
    adata, sample_key="donor", ambient_profile=ambient, isotype_names=isotypes, n_latent=30, decoder_mode="drvi",
)
model_drvi.train()

dim_stats = model_drvi.get_latent_dimension_stats(adata)
fig = plot_latent_dimension_stats(dim_stats)
split_eff = model_drvi.get_split_effects(adata, method="both", top_n=15)
split_de = model_drvi.test_split_effects(
    adata, group1="old", group2="young", group_key="age_group",
    covariates=["sex", "batch"], cell_type_key="celltypist", cell_type="Tcm/Naive helper T cells",
)
```

{meth}`~hdprovi.HDProVI.run_diagnostics` automatically calls {func}`~hdprovi.diagnostics.check_drvi_posterior_collapse` in DRVI mode (`DRVI_POSTERIOR_COLLAPSE` when `> 70%` of splits vanish; `DRVI_ALL_SPLITS_VANISHED` at `100%`).

## Multi-seed consensus programs

Use multi-seed {func}`~hdprovi.consensus_drvi_programs` instead of raw single-seed `z` coordinates (fitting 5 seeds lets the default `reproducible_fraction=0.75` keep programs recovered in at least `4/5` seeds):

- **Non-zero inactive offsets:** Because `z = z_base(u) + eps(u, sample)` couples to a mixture-of-Gaussians prior on `u`, inactive splits can sit away from zero; `consensus_drvi_programs()` scores each split by count-damped knockout from its empirical off-state.
- **Seed-to-seed split variability:** Independent initializations can split, merge, or drop continuous and rare programs; cross-seed matching retains reproducible programs using exact full-dataset usage and gene-score correlations.

```python
import scvi
from hdprovi import HDProVI, consensus_drvi_programs

models = {}
for seed in range(5):
    scvi.settings.seed = seed
    m = HDProVI(
        adata, sample_key="donor", ambient_profile=ambient, isotype_names=isotypes, n_latent=30, decoder_mode="drvi",
    )
    m.train()
    models[seed] = m

cons = consensus_drvi_programs(models, adata)
repro = cons["programs"].query("tier == 'reproducible'")
print(cons["summary"])
print(repro[["n_seeds", "mean_usage", "donor_var_fraction", "batch_eta2", "max_sample_share", "top_genes"]])
adata.obsm["X_drvi_consensus"] = cons["usage"].loc[adata.obs_names, repro.index].to_numpy()
```

```{tip}
{func}`~hdprovi.consensus_drvi_programs` requires `n_split == n_latent` (default) and `split_aggregation="logsumexp"` across all models. With 3 seeds, pass `reproducible_fraction=0.6` to accept `2/3` seeds (the `0.75` default requires `3/3`).
```

## Tiers and attribution diagnostics

| Tier | Default rule (5 seeds) | Usage |
| --- | --- | --- |
| `reproducible` | $\ge \lceil 0.75 \times S \rceil$ ($\ge 4/5$) | Primary biological programs for plotting and donor-level testing. |
| `partial` | $2$ to $\lceil 0.75 \times S \rceil - 1$ ($2\text{--}3/5$) | Secondary review list (weak states, rare sub-programs, or lane artifacts). |
| `singleton` | $1$ seed only | Seed-specific noise or over-splitting; exclude from primary claims. |

| Column(s) | Measures | Interpretation |
| --- | --- | --- |
| `donor_var_fraction`, `u_r2` | Donor residual `eps` variance share vs. linear $R^2$ on shared `u` | High `u_r2` and low `donor_var_fraction` mark shared cell states; elevated `donor_var_fraction` marks donor or condition variation (`u_r2` is prevalence-bounded for `<1%` states). |
| `sample_eta2`, `max_sample_share`, `top_sample`, `n_active_samples` | Between-sample variance share and top-sample usage fraction | Separates cohort-wide programs (low `max_sample_share`) from single-donor outliers (`max_sample_share` near `1.0`, `n_active_samples == 1`). |
| `batch_eta2` | ANOVA variance share explained by `batch_key` | Near zero for batch-invariant programs; elevated values flag batch or lane effects. |
| `library_corr` | Full-dataset Spearman correlation with log library size | Large magnitude indicates a sequencing-depth or cell-size program. |
| `mean_usage_corr`, `mean_gene_corr`, `usage_between_seed_sd` | Cross-seed usage/gene agreement and active-cell SD | High correlations and low SD confirm stable cell activity and gene loadings. |
| `max_peer_usage_corr`, `max_peer_gene_corr` | Highest `log1p(usage)` or gene-score correlation with another program | Flags redundant or co-expressed consensus programs. |
| `soft_to_l1_ratio` | Ratio of soft-thresholded consensus usage to raw positive L1 knockout | Higher values indicate concentrated programs rather than diffuse leakage. |

```{warning}
A single-donor outlier (such as an infection or clonal expansion in one donor) can reproduce cleanly across seeds. Always check `max_sample_share`, `top_sample`, and `n_active_samples` before reporting a cohort-wide effect, and confirm formal gene-level DE on raw counts via {meth}`~hdprovi.HDProVI.export_pseudobulk`.
```

## Rare populations and scaling beyond 4,000 HVGs

- **Rare populations (`~0.05%–0.5%` of cells):** Increase split headroom to `n_latent=48–64` (keeping `n_split == n_latent`) and retain the default `n_epochs_kl_warmup=100` (avoid setting `n_latent` far above true rank on low-rank cohorts). Avoid uncorrected rare-cell oversampling (such as `WeightedRandomSampler`), which degrades likelihoods and shifts denoised counts. To inspect rare states in `partial`, filter on concentration and donor dominance:

```python
model = HDProVI(
    adata, sample_key="donor", ambient_profile=ambient, isotype_names=isotypes, n_latent=48, decoder_mode="drvi",
)
model.train(n_epochs_kl_warmup=100)
# After fitting 3-5 seeds and running cons = consensus_drvi_programs(models, adata):
rare_candidates = cons["programs"].query(
    "tier == 'partial' and soft_to_l1_ratio >= 0.25 and max_usage >= 20.0 and donor_var_fraction < 0.50"
)
```

- **Scaling beyond 4,000 HVGs:** Peak GPU memory scales linearly with `batch_size × n_split × n_genes`:
  1. **Augmented HVG union (~5,000–8,000 genes, recommended):** Union standard HVGs with high-resolution cluster markers or curated lineage/cytokine genes before {meth}`~hdprovi.HDProVI.setup_anndata`.
  2. **Larger expressed gene panels (10,000–20,000+ genes):** Pass all expressed genes and lower `batch_size` (`64`–`128`) in `model.train()` and `consensus_drvi_programs()` to cap activation memory.
  3. **Post-fit whole-transcriptome decoding:** Discover splits on the compact HVG panel, then fit {class}`~hdprovi.WholeTranscriptomeDecoder` via {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` for non-HVG readouts.

## Next steps

- **[Cohort statistics & DE](cohort_and_de.md):** Donor-aware differential abundance, PERMANOVA, and pseudobulk export.
- **[Reading the outputs](outputs.md):** Scales, units, and diagnostic flags across all HDProVI outputs.
- **[Scope and limits](../scope.md):** When to choose HDProVI versus complementary tools.
