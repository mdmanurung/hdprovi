# Interpretable gene programs (DRVI)

In this guide, we show how to discover sparse, reproducible RNA gene programs using HDProVI's opt-in DRVI-style split-additive RNA decoder (`decoder_mode="drvi"`) {cite:p}`Moinfar_2024` together with multi-seed {func}`~hdprovi.consensus_drvi_programs`.

By default, HDProVI uses a standard MLP RNA decoder (`decoder_mode="mlp"`), which remains our recommendation for routine cohort integration, protein denoising, and counterfactual DE. Use `decoder_mode="drvi"` when you want individual latent splits to map directly to sparse, additive RNA gene programs while keeping HDProVI's physical `ambient_isotype` protein decoder and two-level `u -> z` donor hierarchy intact.

## Setup and single-seed fitting

We start by registering raw RNA and protein counts with {meth}`~hdprovi.HDProVI.setup_anndata` (or {meth}`~hdprovi.HDProVI.setup_mudata`) and initializing {class}`~hdprovi.HDProVI` with `decoder_mode="drvi"`. By default, `drvi_kwargs` sets `n_split=n_latent`, `reuse_weights="everywhere"`, and `n_hidden=128`, so every latent coordinate of `z` receives its own additive log-rate branch:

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

After fitting a single seed, you can inspect split activity, posterior collapse, gene-program loadings, and donor-group shifts across splits directly:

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

{meth}`~hdprovi.HDProVI.run_diagnostics` automatically calls {func}`~hdprovi.diagnostics.check_drvi_posterior_collapse` on DRVI-mode models to flag collapsed fits (`DRVI_POSTERIOR_COLLAPSE` when more than 70% of splits vanish, and `DRVI_ALL_SPLITS_VANISHED` at 100%).

## Why single-seed DRVI needs multi-seed consensus

Unlike a flat VAE with a zero-centered standard normal prior on `z`, HDProVI couples `z = z_base(u) + eps(u, sample)` to a mixture-of-Gaussians prior on `u`. In a single DRVI fit, this introduces two practical failure modes:

- **Non-zero inactive offsets:** A split can sit at a constant non-zero offset or remain entirely on one side of zero. Measuring split activity directly from raw `z` coordinates or knocking a split to `z = 0` can invert shifted splits, inflate donor-group false positives, and produce seed-specific gene rankings.
- **Seed-to-seed fragmentation:** Independent neural initializations can split, merge, or occasionally drop continuous or rare programs, leaving single-seed results with redundant splits and inconsistent precision.

{func}`~hdprovi.consensus_drvi_programs` resolves both issues in two steps:

1. **Minimum-energy, count-damped knockout usage:** For each split $k$ in each seed, HDProVI estimates the empirical off-state $z_{\text{off},k}$ that minimizes the split's decoder contribution across observed covariate combinations. It then computes exact leave-one-split-out positive log-effects $[{\Delta \ell_k}]_+$ damped by a count-scale pseudocount (`add_to_counts=0.5` on `reference_library_size=1e4`, holding the intact cell's total rate fixed to avoid compositional spillover), which suppresses noisy log-rate swings on unexpressed genes while preserving true marker fold changes. From these effects, it computes soft-thresholded cell usage (`usage_metric="soft_threshold"`, `ko_threshold=0.1` nats) alongside usage-weighted positive gene scores.
2. **Disjoint-seed complete-linkage consensus:** Active directional splits (`+`/`-`, filtered by `min_z_range=0.5` and `min_active_cells=5`) are clustered across seeds so that each cluster contains at most one split per seed and every member pair exceeds `match_threshold=0.5`. Pairwise similarity is the geometric mean of two non-negative Pearson correlations: exact full-dataset $\log(1 + \text{usage})$ correlation (computed via two-pass chunked BLAS, alongside exact full-dataset `u_r2` and `library_corr`, so ultra-rare populations are never dropped by cell subsampling) and centered gene-score correlation. Member usages and gene scores are then aggregated by taking the median across seeds.

## Discovering reproducible programs across seeds

Next, we fit 3–5 independent seeds and pass the trained models to {func}`~hdprovi.consensus_drvi_programs`. We recommend `5` seeds so the default `reproducible_fraction=0.75` keeps programs recovered in at least `4/5` seeds:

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

Every row of `cons["programs"]` receives a reproducibility tier along with hierarchical, batch, sample-dominance, and library-size diagnostics:

| Tier | Default rule (5 seeds) | How to use it |
| --- | --- | --- |
| `reproducible` | $\ge \lceil 0.75 \times S \rceil$ seeds ($\ge 4/5$) | Primary biological programs for downstream interpretation, plotting, and donor-level testing. |
| `partial` | $2$ to $\lceil 0.75 \times S \rceil - 1$ seeds ($2\text{--}3/5$) | Secondary review list; often captures weak states, subtle sub-programs, or lane-specific artifacts. |
| `singleton` | $1$ seed only | Treat as seed-specific noise or over-splitting; exclude from primary biological claims. |

Before interpreting a reproducible program biologically, inspect its built-in attribution columns:

| Column(s) | What it measures | Interpretation guide |
| --- | --- | --- |
| `donor_var_fraction`, `u_r2` | Undirected split-axis variance share from donor residual `eps` vs. global linear $R^2$ on shared cell-state `u` | High `u_r2` with low `donor_var_fraction` indicates a shared cell-type or cell-state program; elevated `donor_var_fraction` points to donor- or condition-associated variation. Because global linear $R^2$ is mathematically bounded by prevalence $p$ for very rare states (`<1%`), low `u_r2` with low `donor_var_fraction` does not imply donor confounding. |
| `sample_eta2`, `max_sample_share`, `top_sample`, `n_active_samples` | Between-sample variance share and fraction of total program usage contributed by the top sample | Distinguishes cohort-wide programs (high `n_active_samples`, low `max_sample_share`) from single-donor outlier programs (`max_sample_share` near `1.0`, `n_active_samples == 1`). |
| `batch_eta2` | One-way ANOVA variance share explained by `batch_key` | Near zero for batch-invariant programs; elevated values flag residual batch or lane effects. |
| `library_corr` | Full-dataset Spearman correlation with per-cell log library size | Large magnitude indicates a sequencing-depth or cell-size program rather than a specific pathway. |
| `mean_usage_corr`, `mean_gene_corr`, `usage_between_seed_sd` | Pairwise member agreement and between-seed usage SD across active cells | High correlations and low SD confirm that both cell-level activity and gene loadings are stable across seeds. |
| `max_peer_usage_corr`, `max_peer_gene_corr` | Highest `log1p(usage)` or gene-score Pearson correlation with any other consensus program | Flags redundant or co-expressed consensus programs when a broad lineage splits across multiple latent axes. |
| `soft_to_l1_ratio` | Ratio of total consensus usage (`> ko_threshold` under default `"soft_threshold"`) to raw positive L1 knockout magnitude | Higher values indicate concentrated, high-effect gene programs rather than diffuse low-amplitude leakage. |

```{warning}
A genuine single-donor outlier program (for example, an infection or clonal expansion in one patient) can reproduce reliably across seeds even when a single donor accounts for the entire signal. Always check `max_sample_share`, `top_sample`, and `n_active_samples` before reporting a program as a cohort-level effect, and confirm formal gene-level differential expression on raw pseudobulk counts via {meth}`~hdprovi.HDProVI.export_pseudobulk`.
```

## Extracting programs from rare cells and scaling beyond HVGs

When analyzing heterogeneous cohorts with rare populations (for example, `0.05%–0.5%` of cells, or `25–100` cells in a large atlas), three practices improve rare-cell sensitivity without distorting generative calibration:

- **Increase split capacity and keep the default KL warm-up:** Set `n_latent=48` (empirically tested on 30k-cell rare-lineage ablations; up to `64` on very heterogeneous atlases) while keeping `n_split == n_latent`, and retain the default `n_epochs_kl_warmup=100` rather than shortening warm-up. Extra splits reduce competition between rare lineages and major cell types, and gradual KL warm-up lets minor splits form before regularization tightens (note that setting `n_latent` far above the true factor rank on low-rank cohorts can split major factors across `partial` clusters). Avoid uncorrected (non-importance-weighted) rare-cell oversampling (such as `WeightedRandomSampler`) during training: empirically, it degrades held-out RNA and protein likelihoods, shifts denoised expression, and increases marker leakage into abundant lineages.
- **Screen quality-filtered `partial` programs for low-frequency states:** Because {func}`~hdprovi.consensus_drvi_programs` computes exact full-dataset `usage_corr`, `u_r2`, and `library_corr`, rare cells are never dropped during cross-seed matching, and `reproducible` remains the high-precision primary set. To inspect rarer states recovered in only a subset of seeds without admitting noisy splits, filter `partial` programs by concentration and shared-manifold alignment (in our empirical ablation, `soft_to_l1_ratio >= 0.25`, `u_r2 >= 0.50`, and `max_usage >= 20.0`, though for ultra-rare `<1%` populations where global linear `u_r2` is prevalence-bounded, rely primarily on `soft_to_l1_ratio`, low `donor_var_fraction`, `max_sample_share`, and `batch_eta2`):

```python
# Higher split headroom with default 100-epoch KL warm-up for rare populations
model = HDProVI(
    adata,
    sample_key="donor",
    ambient_profile=ambient,
    isotype_names=isotypes,
    n_latent=48,
    decoder_mode="drvi",
)
model.train(n_epochs_kl_warmup=100)

# Primary reproducible programs plus quality-filtered partial candidates
cons = consensus_drvi_programs(models, adata)
repro = cons["programs"].query("tier == 'reproducible'")
rare_candidates = cons["programs"].query(
    "tier == 'partial' and soft_to_l1_ratio >= 0.25 and max_usage >= 20.0 and donor_var_fraction < 0.50"
)
```

- **Extend beyond 4,000 HVGs:** `decoder_mode="drvi"` imposes no hard gene-count cap. Because `reuse_weights="everywhere"` shares hidden layers across all splits, parameter count stays modest and peak GPU memory scales linearly with `batch_size × n_split × n_genes`. Global HVG selection can still miss genes expressed only in a 0.1% population, so choose one of three strategies based on your discovery goal:
  1. **Rare-marker-augmented HVG panel (~5,000–8,000 genes, recommended):** Take the union of standard HVGs with top markers from a quick high-resolution unsupervised clustering, or a curated panel of lineage and cytokine genes, before calling {meth}`~hdprovi.HDProVI.setup_anndata`.
  2. **Larger expressed gene panels (10,000–20,000+ genes):** Pass all expressed genes directly to `HDProVI`, and lower `batch_size` (for example, `64`–`128`) in both `model.train()` and {func}`~hdprovi.consensus_drvi_programs` to bound activation memory. Direct 15k–22k training has not yet been benchmarked for DRVI split convergence and previously reduced latent mixing on MLP HDProVI, so prefer Strategy 1 or 3 unless full-gene program discovery is essential.
  3. **Post-fit whole-transcriptome readouts:** Keep `HDProVI` on the compact feature panel for program discovery, then fit {class}`~hdprovi.WholeTranscriptomeDecoder` via {meth}`~hdprovi.HDProVI.fit_whole_transcriptome_decoder` when you need denoised counts for non-HVG genes without retraining the DRVI splits.

## Choosing a gene-program workflow

HDProVI's DRVI consensus workflow complements RNA-only matrix and VAE factorizations (`Vanilla DRVI` {cite:p}`Moinfar_2024`, `cNMF`), prior-informed factor models (`MOFA-FLEX` {cite:p}`Qoku_2025`, `SPECTRA`), and multimodal optimal-transport NMF (`Mowgli`):

| Workflow | Best suited for | Strengths | Trade-offs |
| --- | --- | --- | --- |
| `HDProVI(decoder_mode="mlp")` *(default)* | Routine CITE-seq denoising, batch correction, query mapping, counterfactual DE | Fastest HDProVI training; strongest default integration and counterfactual fidelity | Latent coordinates are entangled (no per-dimension gene programs) |
| Single-seed `HDProVI(decoder_mode="drvi")` | Fast exploratory prototyping of split effects on one fit | 1× training cost; quick `get_split_effects()` / `test_split_effects()` screening | Seed-dependent recall, redundant splits, and inflated condition hits from raw `z` |
| Multi-seed `consensus_drvi_programs()` | De novo RNA gene-program discovery in count space for multi-donor CITE-seq | Highest precision and surface-protein coherence among consensus and external workflows with zero prior gene sets; eliminates redundant splits on planted-truth benchmarks and reduces raw-`z` redundancy on real cohorts; low batch leakage; flags single-donor and donor-shifted programs; pairs directly with `ambient_isotype` ADT denoising | Requires fitting 3–5 seeds (~3–5× single-fit wall time); co-expressed real-cohort programs can still correlate (`max_peer_usage_corr`) |
| `Vanilla DRVI` {cite:p}`Moinfar_2024` / `cNMF` | RNA-only program discovery or fastest GPU NMF screening | `cNMF` is fastest for RNA-only factorization and strong on RNA clustering NMI; `Vanilla DRVI` recovers many strict RNA splits under compact `n_latent` | RNA-only (much weaker surface-protein alignment); `cNMF` is sensitive to batch effects and lacks donor-level hierarchy |
| `MOFA-FLEX` {cite:p}`Qoku_2025` / `SPECTRA` | Prior-informed pathway factor analysis or GP-smoothed spatial/temporal factors | Strong curated-pathway enrichment (`SPECTRA`) and explicit gene-set priors or spatial/temporal smoothers (`MOFA-FLEX`) | Linear or normalized likelihoods; lower cell-type specificity, lower sensitivity to rare single-donor programs, and higher batch leakage for non-negative `MOFA-FLEX` (both prior-informed and uninformed) and `SPECTRA` (`mofaflex_signed` lowers batch leakage at the cost of lower specificity) |
| `Mowgli` | Paired RNA + ADT optimal-transport NMF on moderate-sized cohorts | Explicitly couples RNA and ADT via OT distances in a non-negative NMF basis | Slower scaling and greater sensitivity to optimizer and regularization choices on large multi-donor cohorts; weaker cell-type separation on heterogeneous atlases |

### What to expect in practice

```{figure} ../_static/user_guide/drvi_consensus_benchmark.png
:alt: Two-panel benchmark comparing HDProVI DRVI consensus against single-seed DRVI, Vanilla DRVI, GPU cNMF, SPECTRA, MOFA-FLEX (informed), and Mowgli on planted-truth recovery and five real CITE-seq cohorts.
:width: 100%

**a**, Planted-truth program recovery on a 9,600-cell, 16-donor CITE-seq simulation comparing single-seed DRVI (`raw z` and knockout), multi-seed `consensus_drvi_programs()`, and external baselines across precision, biological activity correlation, gene-set AUPRC, single-donor outlier recovery (`Donor P7 r`), and surface-protein coherence. **b**, Median surface-protein coherence (max signed Spearman $r$) versus maximum batch leakage ($\eta^2$, lower is better; on the 7-donor longitudinal cohort without separate lanes, `batch` reflects donor identity) across five real multi-donor CITE-seq cohorts (large outlined markers show medians across $n = 5$ cohorts; faint markers show individual cohorts; `MOFA-FLEX` denotes `mofaflex_informed`). All six benchmark cohorts ran HDProVI with `protein_noise_model="totalvi"` because empty-droplet profiles were not uniformly available across external cohorts (`decoder_mode="drvi"` is equally compatible with `ambient_isotype`). In the full 5-cohort table, strict `repro` maximizes consensus precision and protein coherence (`9–15` programs under `n_latent=32`, mean silhouette `-0.018`), whereas `repro+partial` expands lineage coverage and leads aggregate cell-type silhouette (`median +0.094`, `mean +0.083`).
```

In multi-donor CITE-seq simulations (covering planted lineage, continuous pathway, condition-shifted, single-donor outlier, and lane-artifact programs) and five real multi-donor CITE-seq cohorts (mouse spleen/lymph node, human PBMCs, psoriatic/SpA PBMCs, NeurIPS bone marrow, and longitudinal PBMCs, evaluated with `protein_noise_model="totalvi"`), three patterns stand out:

- **Consensus vs. single-seed DRVI:** Replacing raw single-seed `z` coordinates with minimum-energy, count-damped knockout prevents gene-ranking collapse on poor seeds and cuts spurious donor-condition hits. Adding multi-seed {func}`~hdprovi.consensus_drvi_programs` eliminates redundant planted-truth splits (and reduces raw-`z` redundancy on real cohorts), raises planted-truth biological precision on reproducible programs to `1.00`, flags single-donor outliers (`max_sample_share ≈ 1.0`), and excludes the unmodeled lane artifact from strict reproducible programs (demoted to `partial`).
- **Multimodal coherence, batch control, and donor sensitivity:** Without prior gene sets, `consensus_drvi_programs()` achieves the highest cross-modality surface-protein coherence among consensus and external workflows (`repro` leading; raw single-seed `z` is higher at the cost of diffuse loadings) and the highest 5-cohort aggregate cell-type silhouette (`repro+partial`). It also keeps batch leakage `~4–6×` lower (macro-mean) than non-negative `MOFA-FLEX` and recovers subtle donor-level traits (such as biological sex in strict consensus and single-donor outlier programs) that population-level linear factors often miss.
- **Honest trade-offs:** On RNA-only data, `cNMF` remains a strong choice when speed is the priority, and `Vanilla DRVI` remains strong when you want dense RNA-only split counts within a tight `n_latent=32` budget. When your primary goal is testing predefined pathway gene sets or fitting smooth spatial or temporal covariates, prefer `SPECTRA` or `MOFA-FLEX`.

## Next steps

- **[Cohort statistics & DE](cohort_and_de.md):** Run donor-aware differential abundance, sample-cloud PERMANOVA, pseudobulk export, and multi-seed stability checks.
- **[Reading the outputs](outputs.md):** Review scales, units, and diagnostic flags across all HDProVI outputs.
- **[Scope and limits](../scope.md):** Check when to choose HDProVI versus complementary tools such as `MOFA-FLEX`, `edgeR`, or `PyDESeq2`.
