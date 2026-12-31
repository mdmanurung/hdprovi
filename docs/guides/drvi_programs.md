# Interpretable gene programs (DRVI)

In this guide, we show how to discover sparse, reproducible RNA gene programs using HDProVI's opt-in DRVI-style split-additive RNA decoder (`decoder_mode="drvi"`) {cite:p}`Moinfar_2024` together with multi-seed {func}`~hdprovi.consensus_drvi_programs`.

By default, HDProVI uses a standard MLP RNA decoder (`decoder_mode="mlp"`), which remains the recommended choice for routine cohort integration, protein denoising, and counterfactual DE. Opt in to `decoder_mode="drvi"` when you want individual latent splits to map directly to additive, sparse RNA gene programs while keeping HDProVI's physical `ambient_isotype` protein decoder and two-level `u -> z` donor hierarchy intact.

## Setup and single-seed fitting

We start by registering raw RNA and protein counts with {meth}`~hdprovi.HDProVI.setup_anndata` (or {meth}`~hdprovi.HDProVI.setup_mudata`) and instantiating {class}`~hdprovi.HDProVI` with `decoder_mode="drvi"`. By default, `drvi_kwargs` sets `n_split=n_latent`, `reuse_weights="everywhere"`, and `n_hidden=128`, so every latent coordinate of `z` receives its own additive log-rate branch:

```python
import scvi
from hdprovi import HDProVI, plot_latent_dimension_stats

HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)

scvi.settings.seed = 0
model_drvi = HDProVI(
    adata,
    sample_key="donor",
    ambient_profile=ambient,
    isotype_names=isotypes,
    n_latent=30,
    decoder_mode="drvi",
)
model_drvi.train()
```

After fitting a single seed, you can inspect split activity, posterior collapse, gene-program loadings, and donor-group split shifts directly:

```python
# Per-split reconstruction effect, donor variance fraction, and vanished flags
dim_stats = model_drvi.get_latent_dimension_stats(adata)
fig = plot_latent_dimension_stats(dim_stats)

# Out-of-distribution / within-distribution gene scores per active split
split_eff = model_drvi.get_split_effects(adata, method="both", top_n=15)

# Donor-level Empirical-Bayes split test across groups or covariates
split_de = model_drvi.test_split_effects(
    adata,
    group1="old",
    group2="young",
    group_key="age_group",
    covariates=["sex", "batch"],
    cell_type_key="celltypist",
    cell_type="Tcm/Naive helper T cells",
)
```

{meth}`~hdprovi.HDProVI.run_diagnostics` automatically runs {func}`~hdprovi.diagnostics.check_drvi_posterior_collapse` on DRVI-mode models to flag excessive vanished dimensions (`DRVI_POSTERIOR_COLLAPSE` above 70% vanished, `DRVI_ALL_SPLITS_VANISHED` at 100%).

## Why single-seed DRVI needs multi-seed consensus

Unlike a flat VAE with a zero-centered standard normal prior on `z`, HDProVI couples `z = z_base(u) + eps(u, sample)` to a mixture-of-Gaussians prior on `u`. In a single DRVI fit, this introduces two practical failure modes:

- **Non-zero inactive offsets:** A split can sit at a constant non-zero offset (or live entirely on one side of zero). Measuring split activity directly from raw `z` coordinates or knocking a split to `z = 0` can invert shifted splits, inflate donor-group false positives, and produce seed-specific gene rankings.
- **Seed-to-seed fragmentation:** Independent neural initializations can split, merge, or occasionally drop continuous or rare programs, leaving single-seed active lists with redundant splits and variable precision.

{func}`~hdprovi.consensus_drvi_programs` resolves both issues in two steps:

1. **Minimum-energy count-damped knockout usage:** For each split $k$ in each seed, HDProVI estimates the empirical off-state $z_{\text{off},k}$ that minimizes the split's decoder contribution across observed covariate combinations, then computes exact leave-one-split-out positive log-effects $[{\Delta \ell_k}]_+$ damped by a count-scale pseudocount (`add_to_counts=0.5` on `reference_library_size=1e4`, suppressing noisy log-rate swings on unexpressed genes while preserving true marker fold changes) and soft-thresholded cell usage (`usage_metric="soft_threshold"`, `ko_threshold=0.1` nats) alongside usage-weighted positive gene scores.
2. **Disjoint-seed complete-linkage consensus:** Active directional splits (`+`/`-`, filtered by `min_z_range=0.5`, `min_active_cells=5`) are clustered across seeds so each cluster contains at most one split per seed and every member pair exceeds `match_threshold=0.5` on the geometric mean of non-negative $\log(1 + \text{usage})$ Pearson correlation and centered gene-score Pearson correlation. Member usages and gene scores are aggregated by median across seeds.

## Discovering reproducible programs across seeds

Next, we fit 3–5 independent seeds (`5` recommended so the default `reproducible_fraction=0.75` keeps programs recovered in at least `4/5` seeds) and pass the trained models to {func}`~hdprovi.consensus_drvi_programs`:

```python
import scvi
from hdprovi import HDProVI, consensus_drvi_programs

models = {}
for seed in range(5):
    scvi.settings.seed = seed
    m = HDProVI(
        adata,
        sample_key="donor",
        ambient_profile=ambient,
        isotype_names=isotypes,
        n_latent=30,
        decoder_mode="drvi",
    )
    m.train()
    models[seed] = m

cons = consensus_drvi_programs(models, adata)
programs = cons["programs"]
repro = programs.query("tier == 'reproducible'")
print(cons["summary"])
print(repro[["n_seeds", "mean_usage", "donor_var_fraction", "batch_eta2", "max_sample_share", "top_genes"]])

# Store consensus per-cell program usages on adata for visualization or donor testing
adata.obsm["X_drvi_consensus"] = cons["usage"].loc[adata.obs_names, repro.index].to_numpy()
```

```{tip}
{func}`~hdprovi.consensus_drvi_programs` requires `n_split == n_latent` (the default when `decoder_mode="drvi"`) and `split_aggregation="logsumexp"` across all seed models. If you fit only 3 seeds, the default `reproducible_fraction=0.75` requires recovery in all `3/3` seeds (`ceil(0.75 * 3) = 3`); pass `reproducible_fraction=0.6` to accept `2/3` seeds.
```

## Interpreting consensus tiers and diagnostics

Every row of `cons["programs"]` is assigned a reproducibility tier and annotated with hierarchical, batch, sample-dominance, and library-size diagnostics:

| Tier | Default rule (5 seeds) | How to use it |
| --- | --- | --- |
| `reproducible` | $\ge \lceil 0.75 \times S \rceil$ seeds ($\ge 4/5$) | Primary biological programs for downstream interpretation, plotting, and donor-level testing. |
| `partial` | $2$ to $\lceil 0.75 \times S \rceil - 1$ seeds ($2\text{--}3/5$) | Secondary review list; often captures weak states, subtle sub-programs, or lane-specific artifacts. |
| `singleton` | $1$ seed only | Treat as seed-specific noise or over-splitting; exclude from primary biological claims. |

Before interpreting a reproducible program biologically, inspect its built-in attribution columns:

| Column(s) | What it measures | Interpretation guide |
| --- | --- | --- |
| `donor_var_fraction`, `u_r2` | Share of split variance from donor residual `eps` vs. linear $R^2$ on shared cell-state `u` | High `u_r2` + low `donor_var_fraction` indicates a shared cell-type or state program; elevated `donor_var_fraction` points to donor- or condition-modulated variation. |
| `sample_eta2`, `max_sample_share`, `top_sample`, `n_active_samples` | Between-sample variance share and fraction of total program usage contributed by the top sample | Distinguishes cohort-wide shifts (`n_active_samples` broad, low `max_sample_share`) from single-donor outlier programs (`max_sample_share` near `1.0`, `n_active_samples == 1`). |
| `batch_eta2` | One-way ANOVA variance share explained by `batch_key` | Near zero for batch-invariant programs; elevated values flag residual batch/lane effects. |
| `library_corr` | Spearman correlation with cell log library size | Large magnitude indicates a sequencing-depth or cell-size program rather than a specific pathway. |
| `mean_usage_corr`, `mean_gene_corr`, `usage_between_seed_sd` | Pairwise member agreement and active-cell between-seed usage SD | Tight agreement confirms both cell-level activity and gene loadings are stable across seeds. |
| `soft_to_l1_ratio` | Ratio of soft-thresholded usage (`> ko_threshold`) to raw L1 knockout magnitude | Higher values indicate concentrated, high-effect gene programs rather than diffuse low-amplitude leakage. |

```{warning}
A genuine single-donor outlier program (for example, an infection or clonal expansion in one patient) can be highly reproducible across seeds while being driven entirely by one donor. Always check `max_sample_share`, `top_sample`, and `n_active_samples` before reporting a program as a cohort-level effect, and confirm formal gene-level differential expression on raw pseudobulk counts via {meth}`~hdprovi.HDProVI.export_pseudobulk`.
```

## Choosing between single-seed DRVI, consensus DRVI, and MOFA-FLEX

HDProVI's DRVI consensus workflow and linear multimodal factor frameworks such as **MOFA-FLEX** {cite:p}`Qoku_2025` address overlapping but distinct goals:

| Workflow | Best suited for | Strengths | Trade-offs |
| --- | --- | --- | --- |
| `HDProVI(decoder_mode="mlp")` *(default)* | Routine CITE-seq denoising, batch correction, query mapping, counterfactual DE | Fastest training; strongest default integration and counterfactual fidelity | Latent coordinates are entangled (no per-dimension gene programs) |
| Single-seed `HDProVI(decoder_mode="drvi")` | Fast exploratory prototyping of split effects on one fit | 1× training cost; quick `get_split_effects()` / `test_split_effects()` screening | Seed-dependent recall, redundant splits, and inflated condition hits from raw `z` |
| Multi-seed `consensus_drvi_programs()` | De novo, nonlinear count-space RNA gene-program discovery in multi-donor CITE-seq | Highest precision and gene-set recovery with zero prior gene sets; removes redundant splits; flags single-donor and batch artifacts; pairs directly with `ambient_isotype` ADT denoising | Requires fitting 3–5 seeds (~3–5× single-fit wall time) |
| `MOFA-FLEX` {cite:p}`Qoku_2025` | Prior-informed pathway factor analysis or Gaussian-process smooth factors (spatial/temporal) | Explicit gene-set priors, structured GP covariates, and multi-view linear factor weights | Linear likelihood on normalized data; without strong priors, lower sensitivity to nonlinear, condition-specific, and rare single-donor programs |

### What to expect in practice

In multi-donor CITE-seq simulations with planted lineage, continuous pathway (interferon-like), condition-shifted, single-donor outlier, and lane-artifact programs:

- **Consensus vs. single-seed DRVI:** Switching from raw single-seed `z` coordinates to minimum-energy knockout removes bad-seed gene-ranking collapse and cuts spurious donor-condition hits sharply; adding 5-seed `consensus_drvi_programs()` eliminates redundant splits entirely, lifts precision on reproducible programs to `1.00`, and recovers every planted biological program (including continuous and single-donor programs) with perfect gene-set AUPRC.
- **Consensus DRVI vs. MOFA-FLEX:** Without any prior gene sets, `consensus_drvi_programs()` achieves substantially higher cell-activity correlation, gene-set AUPRC, program precision, and cross-modality ADT coherence than both uninformed and prior-informed MOFA-FLEX, and recovers single-donor programs (`max_sample_share ≈ 1.0`) that linear population-level factors miss.

## Next steps

- **[Cohort statistics & DE](cohort_and_de.md):** Run donor-aware differential abundance, sample-cloud PERMANOVA, pseudobulk export, and multi-seed stability checks.
- **[Reading the outputs](outputs.md):** Review scales, units, and diagnostic flags across all HDProVI outputs.
- **[Scope and limits](../scope.md):** Check when to choose HDProVI versus complementary tools such as `MOFA-FLEX`, `edgeR`, or `PyDESeq2`.
