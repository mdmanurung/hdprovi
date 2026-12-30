# Why each default

This page lists the defaults of {class}`~hdprovi.HDProVI` and {meth}`~hdprovi.HDProVI.train` (both user-facing dataset parameters and internally locked architectural/regularization constants), where each comes from, and how well it was tested.

- **Tested**: compared with alternatives here.
- **Inherited**: taken from released MrVI or totalVI, not compared here.
- **Off**: the setting does nothing at its default.
- *(locked)*: settled internally and not exposed as a public keyword argument (loaded `v2.x`/`v3.0` checkpoints retain their saved values).

## Protein model

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `protein_noise_model` | `"ambient_isotype"` | Tested, then chosen by the maintainer | Across the 5 benchmark cohorts in `experiments/figures/output/tables/fig2_summary.tsv`, mean background removal is `0.73` (`0.728`) for `HDProVI (ambient_isotype)` vs. `0.76` (`0.762`) for `HDProVI (totalvi)` (and `0.79` for `HDProVI (ambient)`); chosen as default for zero dead proteins (`0` vs. `6.0` on `pdc101` for `HDProVI (totalvi)` and `8.4` for `HDProVI (ambient)`), higher `malt` background removal (`0.24` vs. `0.17`), and explicit ambient vs. nonspecific decomposition |
| `ambient_burden_prior` *(locked)* | `(0.0, 2.0)` | Tested | Tightening the log-burden prior SD from `2.0` to `0.25` reduced synthetic ambient drift in long fits, but on real cohorts it removed no background on `malt` tumour cells and weakened the Mulè `RPS4Y1`/`XIST` sex effect, so the wider `(0.0, 2.0)` prior stays default (centered on the empirical empty-droplet log mean burden when `droplet_counts` are present) |
| `nonspecific_nonnegative`, `nonspecific_isotype_reg` *(locked)* | `False`, `0.0` | Tested, 3 seeds | Values from 0 to 1 gave similar removal on one blood cohort (0.33-0.38; single seeds 0.28-0.45) |
| `n_nuisance` | `1` | Not compared | One factor per cell; `n_nuisance > 1` enables locked `nuisance_ortho_reg=1e-2` and warns if fewer than 4 isotype controls are present |
| `nuisance_ortho_reg` *(locked)* | `0.0` (`n_nuisance=1`), `1e-2` (`>1`) | Reasoned | Off-diagonal Gram penalty on row-normalized nuisance loadings to prevent factor collapse across FcR subclasses |
| `efficiency_prior_mode` *(locked)* | `"hierarchical"` | Tested, 6 cohorts × 3 seeds | Zero-sum cross-batch centered hierarchical Gaussian prior on `log_per_batch_efficiency` (`mean_b(log e_{bp}) = 0`, fixing `e_{0p} = 1` on single-batch cohorts while keeping batch-to-batch titration ratios `e_{b1,p}/e_{b2,p}` free so global per-protein drift cannot distort empty-droplet ratios `a_p / a_iso`). Combined with `scale_global_priors_by_n_obs=True`, `fore_scale_min_margin=0.3`, and `gamma_poisson` + `outlier_bg_prob=0.01`, it boosted 6-cohort background removal `52.9% -> 79.7%` (Mulè unstained `6.8% -> 72.6%`), cut `FDP95` `0.051 -> 0.020` and `dual>=3` `23.2% -> 11.5%`, lowered simulation MAE `15.7 -> 11.1`, rejected `4x` lane-confounded ambient DE (`P_2`/`P_3` LFC `0.00`), and kept `max_flat = 1` (`0` dead) |
| `fore_scale_min_margin` *(locked)* | `0.3` | Tested, 6 cohorts × 3 seeds | Lower margin above `1.0` on `fore_scale` (and minimum foreground separation in `ambient_isotype`) preventing flat collapse under batch-scaled global priors (`max_flat = 1` across all 18 fits; `0` on `10x 5k`, `sim_realistic`, and `sim_stress`) |
| `rna_dispersion_floor` | `None` | Tested, 5 cohorts × 3 seeds | Opt-in smooth lower offset (`floor + exp(px_r)`) on RNA NB dispersion `theta` to resist clonal-spike variance collapse; stays `None` because positive floors worsened general RNA RMSE and 90% interval coverage |
| `rna_ambient_profile` | `None` | Tested, 7 cohorts × 3 seeds | Opt-in whole-transcriptome-anchored RNA ambient mixture (`estimate_rna_ambient()` / `estimate_rna_ambient_per_sample()`, locked prior SD `0.5`) with RT-efficiency coupling and `p >= 0.5` gating in `get_rna_posterior()`; stays `None` by default so fits without raw empty-droplet RNA matrices remain plain NB |
| `rna_ambient_prior_sd` *(locked)* | `0.5` | Tested, 7 cohorts × 3 seeds | Normal prior SD on per-cell log ambient RNA burden around the projected whole-transcriptome `q15` anchor |
| `measured_proteins_by_sample` | `None` | Off | Auto-infers partial-panel and RNA-only sample masks from zero columns when `None` |
| `background_mixing_reg` *(locked)* | `1e-3` | Tested, 5 cohorts × 3 seeds | `0.0` inflated `GSE328561` `FDP95` to `0.436`; `1e-2` caused dead proteins on Mulè (`0.67/3` fits) |
| `protein_dropout_rate` *(locked)* | `0.15` | Tested, 5 cohorts × 3 seeds | On held-out Mulè donors, `0.15` cut the `u` L2 gap between RNA-only and CITE-seq queries by `43%` (`0.458 -> 0.260`, cosine `0.992 -> 0.997`) without hurting full-panel denoising (`0.10`/`0.20` did not improve) |
| `scale_global_priors_by_n_obs` *(locked)* | `True` | Tested, 6 cohorts × 3 seeds | `1 / N_{b(c)}` scaling for batch-indexed protein efficiency and nonspecific intercept priors (and `1 / N` for shared nonspecific loadings). Paired with `efficiency_prior_mode="hierarchical"` and `fore_scale_min_margin=0.3`, cuts `10x 5k` `dual>=3` `46.8% -> 4.3%` and `GSE328561` `FDP95` `0.135 -> 0.019` |

## Protein readout & intervals

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `native_posterior_mode` *(locked)* | `"gamma_poisson"` | Tested, 6 cohorts × 3 seeds | Conjugate Gamma-Poisson foreground posterior conditioned on observed count `y`; lifts within-lineage Spearman `0.652 -> 0.993`, cuts simulation MAE `-29.7%`, jumps Mulè blinded unstained removal `6.8% -> 72.6%`, and improves raw interval coverage while keeping `GSE328561` `FDP95 = 0.019` under the v3.0 model defaults |
| `outlier_bg_prob` *(locked)* | `0.01` | Tested, 6 cohorts × 3 seeds | Heavy-tailed aggregate-contaminant mixture weight in `positive_probability`; zero runtime cost, improves removal (`+0.8` to `+17.4 pp`), Brier score across all 4 real cohorts, `pdc101` `FDP95`, and Mulè calibration offset (`4 -> 2`) |
| `gate_proteins` (`threshold`, `min_native_counts`, `min_fold_over_background`) | `0.5`, `0.0`, `None` | Tested, 6 cohorts × 3 seeds | Pure Bayes positivity reaches `0.935` real-cohort balanced accuracy under v3.0 defaults without clipping dim markers on shallow panels (`gse328561_holdout`: `0.924` vs `0.904`). Pass opt-in `min_native_counts=1.0, min_fold_over_background=2.0` on high-background panels |
| `n_draws` (decomposition / intervals) | `25` / `100` | Tested, 6 cohorts × 3 seeds | `25` matches `100` to `< 0.001` on decomposition metrics; `100` keeps 95% interval tails stable (`estimand="count"`) |

## Latent space

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `n_latent`, `n_latent_u` | `30`, `10` | Inherited (MrVI) | `n_latent=10` was tested only together with other changes and was not better |
| `n_latent_sample` | `16` | Inherited (MrVI) | none |
| `u_prior` *(locked)* | `"mog"` | Tested, 5 seeds | On Mulè PBMCs (5 seeds), `"mog"` beats `"standard"` by `+1.3 pp` `u` cell-type purity (`0.873` vs `0.860`) and `+2.1 pp` `CD45RA/RO` subset purity (`0.930` vs `0.909`) |
| `u_prior_mixture_k` *(locked)* | `20` | Inherited (MrVI) | none |

## Networks

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `use_layer_norm`, `use_batch_norm` *(locked)* | `"both"`, `"none"` | Reasoned | Batch statistics can carry donor effects. The opposite choice was tested only together with other changes |
| `qu_kwargs` *(locked)* | 2 layers | Inherited (MrVI) | none |
| `qz_kwargs` *(locked)* | dropout 0.03, stopped gradients | Inherited (MrVI) | none |

## Training

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `max_epochs`, `n_epochs_kl_warmup` | 150, 100 | Benchmarked | All 30 default-model benchmark fits used them. Other schedules were not compared on real data. In simulations below 5,000 cells it missed donor effects in 3 of 24 fits, against 0 of 24 with 400 epochs |
| `lr` | `2e-3` | Inherited (MrVI) | none |
| `batch_size` | `256` | Inherited (totalVI) | none |
| Adam `eps`, `weight_decay` | `1e-8`, `1e-8` | Inherited (MrVI) | none |
| `early_stopping` (`early_stopping_after_kl_warmup` *(locked)*) | `True` (`True`) | Reasoned | Stopping before warm-up ends would weaken the priors. It does not prevent ambient leakage |
| `reduce_lr_on_plateau` *(locked)* | `False` | Inherited (MrVI) | none |
| `train_size` | 0.9 | Inherited (scvi-tools) | none |
| `device_cache` | `True` | Reasoned | Caches dense training/validation tensors on CUDA when free memory allows; pass `device_cache=False` to force host-side batching |

## Preprocessing

| Choice | In the examples | Evidence |
| --- | --- | --- |
| Variable genes | 4,000 for `HDProVI` training + post-fit `fit_whole_transcriptome_decoder()` for all expressed genes | Tested across 2k–22k genes: training `HDProVI` directly on all 15k–22k expressed genes degraded multi-batch `u` mixing (`-5.0 pp`), purity (`-2.3 pp`), and VRAM (`5.3×`), while training `HDProVI` on 4k HVGs plus a frozen-`z` `WholeTranscriptomeDecoder` preserves 100% of HVG-4k latent/ADT quality and captures 95–97% of direct all-gene non-HVG denoising gain |
| Empty-droplet method | `"scar"`; `"umi_window"` for protein-only matrices | Compared on one benchmark figure, with no effect claimed here |
| `eb_prior_strength` *(locked)* | `50.0` (when `shrinkage="empirical_bayes"`) | Tested across mild & strong lane-shift regimes (`n_empty=60..2000`); avoids over-shrinking strong-shift low-empty lanes (`100.0` degraded strong-shift L1 error) |
| `rna_weight_temperature` *(locked)* | `0.01` (when `missing_lane_fallback="rna_weighted"`) | Tested across 13-lane `GSE328561` LOO CV; cuts missing-lane L1 error `-23.1%` (`0.226 -> 0.174`) vs `0.10` |
| `max_adt_umi` | off | none |
