# Why each default

This page lists the defaults of {class}`~hdprovi.HDProVI` and {meth}`~hdprovi.HDProVI.train`—both user-facing parameters and internally locked architectural constants—along with their provenance and benchmark evidence.

- **Tested:** Directly ablated against alternatives in HDProVI benchmarks.
- **Benchmarked:** Used across the full benchmark suite without a separate hyperparameter sweep.
- **Reasoned:** Chosen from mathematical or statistical first principles.
- **Inherited:** Adopted from released MrVI or totalVI without a separate ablation here.
- **Not compared:** Fixed at a simple default without ablating larger values.
- **Off:** Inactive at its default value.
- ***(locked)*:** Settled internally and not exposed as a public keyword argument (loaded `v2.x`/`v3.0` checkpoints still restore their saved values).

## Protein model

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `protein_noise_model` | `"ambient_isotype"` | Tested | Across 5 benchmark cohorts (`experiments/figures/output/tables/fig2_summary.tsv`), mean background removal is `0.73` (`ambient_isotype`) vs. `0.76` (`totalvi`) and `0.79` (`ambient`); selected as default for `0` dead proteins (vs. `6.0` on `pdc101` for `totalvi`, `8.4` for `ambient`), stronger `malt` removal (`0.24` vs. `0.17`), and explicit ambient vs. nonspecific decomposition |
| `ambient_burden_prior` *(locked)* | `(0.0, 2.0)` | Tested | Tightening SD `2.0 → 0.25` cut synthetic drift in long fits, but removed no background on `malt` tumour cells and weakened Mulè `RPS4Y1`/`XIST` sex DE; auto-centered on empty-droplet log mean UMI when `droplet_counts` are present |
| `nonspecific_nonnegative`, `nonspecific_isotype_reg` *(locked)* | `False`, `0.0` | Tested, 3 seeds | Regularization values `0.0–1.0` gave comparable removal in v4.1 (`0.700–0.719` on Mulè, per-seed `0.690–0.728`; `0.694–0.700` on `GSE194315`, per-seed `0.688–0.705`; `experiments/figures/output/tables/ed2_nonspecific_grid.tsv`) |
| `n_nuisance` | `1` | Not compared | One per-cell factor by default; `n_nuisance > 1` activates locked `nuisance_ortho_reg=1e-2` and warns if fewer than 4 isotype controls are present |
| `nuisance_ortho_reg` *(locked)* | `0.0` (`n_nuisance=1`), `1e-2` (`>1`) | Reasoned | Off-diagonal Gram penalty on row-normalized nuisance loadings to prevent factor collapse across FcR subclasses |
| `efficiency_prior_mode` *(locked)* | `"hierarchical"` | Tested, 6 cohorts × 3 seeds | Zero-sum centered Gaussian prior on `log_per_batch_efficiency` (`mean_b(log e_{bp}) = 0`) fixing global scale while keeping cross-batch titration ratios free ([ambient-isotype model](ambient_isotype.md)). Together with `scale_global_priors_by_n_obs=True`, `fore_scale_min_margin=0.3`, and `gamma_poisson` + `outlier_bg_prob=0.01`, lifted 6-cohort removal `52.9% → 79.7%` (Mulè unstained `6.8% → 72.6%`), cut `FDP95` `0.051 → 0.020`, lowered sim MAE `15.7 → 11.1`, and kept `0` dead proteins |
| `fore_scale_min_margin` *(locked)* | `0.3` | Tested, 6 cohorts × 3 seeds | Lower separation margin above `1.0` on `fore_scale` (and `0.3·(A+N)` native floor) preventing flat foreground collapse (`max_flat = 1` across 18 fits; `0` on `10x 5k`, `sim_realistic`, and `sim_stress`) |
| `rna_dispersion_floor` | `None` | Tested, 5 cohorts × 3 seeds | Opt-in smooth lower offset (`floor + exp(px_r)`) on RNA dispersion `theta` for clonal spikes; defaults to `None` because positive floors worsened general RNA RMSE and 90% interval coverage |
| `rna_ambient_profile` | `None` | Tested, 7 cohorts × 3 seeds | Opt-in whole-transcriptome-anchored RNA ambient mixture with RT-efficiency coupling and `p >= 0.5` gating; defaults to `None` so fits without empty-droplet RNA matrices remain plain NB |
| `rna_ambient_prior_sd` *(locked)* | `0.5` | Tested, 7 cohorts × 3 seeds | Normal prior SD on per-cell log ambient RNA burden around the projected whole-transcriptome `q15` anchor |
| `measured_proteins_by_sample` | `None` | Off | Auto-infers partial-panel and RNA-only sample masks from zero columns when omitted |
| `background_mixing_reg` *(locked)* | `1e-3` | Tested, 5 cohorts × 3 seeds | `0.0` inflated `GSE328561` `FDP95` to `0.436`; `1e-2` caused dead proteins on Mulè (`0.67/3` fits) |
| `protein_dropout_rate` *(locked)* | `0.15` | Tested, Mulè holdout | Cuts the mean `u` L2 gap between RNA-only and CITE-seq queries by `25.0%` (`0.469 → 0.352`, cosine `0.992 → 0.995`; `experiments/figures/output/tables/number_ledger.md`) without hurting full-panel denoising |
| `scale_global_priors_by_n_obs` *(locked)* | `True` | Tested, 6 cohorts × 3 seeds | Scales batch-indexed protein efficiency priors by `1 / N_{b(c),p}` (or `1 / N_{b(c)}`) and optional nonspecific priors (when `nonspecific_isotype_reg > 0`) by `1 / N`. Paired with hierarchical efficiency and `fore_scale_min_margin=0.3`, cuts `10x 5k` `dual>=3` `46.8% → 4.3%` and `GSE328561` `FDP95` `0.135 → 0.019` |

## Protein readout & intervals

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `native_posterior_mode` *(locked)* | `"gamma_poisson"` | Tested, 6 cohorts × 3 seeds | Conjugate Gamma-Poisson foreground posterior conditioned on observed count `y`; lifts within-lineage Spearman `0.652 → 0.993`, cuts sim MAE `-29.7%`, lifts Mulè blinded unstained removal `6.8% → 72.6%`, and keeps `GSE328561` `FDP95 = 0.019` under v4.1 defaults |
| `outlier_bg_prob` *(locked)* | `0.01` | Tested, 6 cohorts × 3 seeds | Symmetric heavy-tailed aggregate mixture weight in `positive_probability`; zero runtime cost, improves removal (`+0.8` to `+17.4 pp`), Brier score across all 4 real cohorts, `pdc101` `FDP95`, and Mulè calibration offset (`4 → 2`) |
| `gate_proteins` (`threshold`, `min_native_counts`, `min_fold_over_background`) | `0.5`, `0.0`, `None` | Tested, 6 cohorts × 3 seeds | Pure Bayes positivity reaches `0.935` real-cohort balanced accuracy under v4.1 defaults without clipping dim markers (`gse328561_holdout`: `0.924` vs. `0.904`). Pass `min_native_counts=1.0, min_fold_over_background=2.0` on high-background panels |
| `n_draws` (decomposition / intervals) | `25` / `100` | Tested, 6 cohorts × 3 seeds | `25` matches `100` to `< 0.001` on decomposition metrics; `100` keeps 95% interval tails stable (`estimand="count"`) |

## Latent space

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `n_latent`, `n_latent_u` | `30`, `10` | Inherited (MrVI) | `n_latent=10` was tested only alongside other changes and did not improve performance |
| `n_latent_sample` | `16` | Inherited (MrVI) | — |
| `u_prior` *(locked)* | `"mog"` | Tested, 5 seeds | On Mulè PBMCs (5 seeds), `"mog"` beats `"standard"` by `+1.3 pp` `u` cell-type purity (`0.873` vs. `0.860`) and `+2.1 pp` `CD45RA/RO` subset purity (`0.930` vs. `0.909`) |
| `u_prior_mixture_k` *(locked)* | `20` | Inherited (MrVI) | — |

## Networks

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `use_layer_norm`, `use_batch_norm` *(locked)* | `"both"`, `"none"` | Reasoned | BatchNorm statistics can carry donor effects into `u` |
| `qu_kwargs` *(locked)* | 2 layers | Inherited (MrVI) | — |
| `qz_kwargs` *(locked)* | dropout `0.03`, stopped gradients | Inherited (MrVI) | — |

## Training

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `max_epochs`, `n_epochs_kl_warmup` | `150`, `100` | Benchmarked | Used across all 30 default-model benchmark fits; below 5,000 cells, 150 epochs missed donor effects in 3 of 24 simulations vs. 0 of 24 at 400 epochs |
| `lr` | `2e-3` | Inherited (MrVI) | — |
| `batch_size` | `256` | Inherited (totalVI) | — |
| Adam `eps`, `weight_decay` | `1e-8`, `1e-8` | Inherited (MrVI) | — |
| `early_stopping` (`early_stopping_after_kl_warmup` *(locked)*) | `True` (`True`) | Reasoned | Stopping before warm-up completes under-regularizes the priors |
| `reduce_lr_on_plateau` *(locked)* | `False` | Inherited (MrVI) | — |
| `train_size` | `0.9` | Inherited (`scvi-tools`) | — |
| `device_cache` | `True` | Reasoned | Caches dense training/validation tensors on CUDA when free VRAM permits (`device_cache=False` keeps host batching) |

## Preprocessing

| Choice | In the examples | Evidence |
| --- | --- | --- |
| Variable genes | 4,000 for `HDProVI` + post-fit `fit_whole_transcriptome_decoder()` for all expressed genes | Training `HDProVI` directly on 15k–22k expressed genes degraded multi-batch `u` mixing (`-5.0 pp`), purity (`-2.3 pp`), and VRAM (`5.3×`), while 4k HVG training + frozen-`z` `WholeTranscriptomeDecoder` preserves 100% of HVG-4k quality and captures 95–97% of all-gene non-HVG denoising gain |
| Empty-droplet method | `"scar"`; `"umi_window"` for ADT-only matrices | Default whole-transcriptome selection; `"umi_window"` provides a fallback when RNA empty droplets are unavailable |
| `eb_prior_strength` *(locked)* | `50.0` (when `shrinkage="empirical_bayes"`) | Tested across mild and strong lane-shift regimes (`n_empty=60..2000`); avoids over-shrinking low-empty strong-shift lanes (`100.0` degraded L1 error) |
| `rna_weight_temperature` *(locked)* | `0.01` (`missing_lane_fallback="rna_weighted"`) | Tested across 13-lane `GSE328561` LOO CV; cuts missing-lane L1 error `-23.1%` (`0.226 → 0.174`) vs. `0.10` |
| `max_adt_umi` | Off (`None`) | Opt-in upper-tail filter when raw droplets contain antibody aggregates |

## Next steps

- **[How the ambient-isotype model works](ambient_isotype.md):** Read the equations and plate diagram behind the locked protein defaults.
- **[Hyperparameter tuning](guides/autotune.md):** Sweep tunable parameters (`n_latent`, `n_latent_u`, `lr`, `batch_size`) with collapse monitoring.
- **[Scope and limits](scope.md):** Review tested dataset sizes and study-design limits.
