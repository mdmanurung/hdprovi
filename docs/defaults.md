# Why each default

This page lists every default of {class}`~hdprovi.HDProVI` and {meth}`~hdprovi.HDProVI.train`, where it comes from, and how well it was tested.

- **Tested**: compared with alternatives here.
- **Inherited**: taken from released MrVI or totalVI, not compared here.
- **Off**: the setting does nothing at its default.

## Protein model

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `protein_noise_model` | `"ambient_isotype"` | Tested, then chosen by the maintainer | It was not eligible under the benchmark's pre-set rule. On held-out data it removed more background than `"totalvi"` (0.76 against 0.50), but left more proteins flat (3.2 against 1.0). ADR-0014 to ADR-0016 |
| `ambient_burden_prior` | `(0.0, 2.0)` | Tested | A width of 0.25 has the same trade-off |
| `nonspecific_nonnegative`, `nonspecific_isotype_reg` | `False`, `0.0` | Tested, 3 seeds | Values from 0 to 1 gave similar removal on one blood cohort (0.33-0.38; single seeds 0.28-0.45) |
| `n_nuisance` | `1` | Not compared | One factor per cell; `n_nuisance > 1` enables default `nuisance_ortho_reg=1e-2` and warns if fewer than 4 isotype controls are present |
| `nuisance_ortho_reg` | `None` (`0.0` for `n_nuisance=1`, `1e-2` for `>1`) | Reasoned | Off-diagonal Gram penalty on row-normalized nuisance loadings to prevent factor collapse across FcR subclasses |
| `efficiency_prior_mode` | `"independent"` | Tested, 5 seeds | Opt-in `"hierarchical"` places a hierarchical Gaussian partial-pooling prior on per-batch `log_per_batch_efficiency` whenever `n_batch > 1`. Paired with `scale_global_priors_by_n_obs=True` and `fore_scale_min_margin=0.01`, it cut `GSE328561` `CD3+CD14+` FDP95 `46.3% -> 0.84%`, `10x 5k` `dual>=3` `29.1% -> 3.0%` (removal `+13.8 pp`), and `sim_realistic` removal `+28.1 pp` with matched `u` UMAPs, but stays opt-in because `GSE328561` still showed `5.6 ± 1.1` flat proteins (down from `7.0 ± 1.2` unpooled, vs `0.8 ± 0.4` default) |
| `fore_scale_min_margin` | `0.0` | Off | Opt-in lower margin above `1.0` on `fore_scale` (and minimum foreground separation in `ambient_isotype`) to prevent flat collapse on weak markers |
| `rna_dispersion_floor` | `None` | Off | Opt-in smooth lower offset (`floor + exp(px_r)`) on RNA NB dispersion `theta` across training and inference to resist clonal-spike variance collapse |
| `measured_proteins_by_sample` | `None` | Off | Auto-infers partial-panel and RNA-only sample masks from zero columns when `None` |
| `background_mixing_reg` | `1e-3` | Inherited (totalVI) | none |
| `protein_dropout_rate` | `0.15` | Tested, 5 seeds | On held-out Mulè donors (5 seeds), `0.15` cut the `u` L2 gap between RNA-only and CITE-seq queries by `43%` (`0.458 -> 0.260`, cosine `0.992 -> 0.997`), trading modest full-panel `prior_mean` unstained-removal headroom (`45.4%` at `0.0` vs. `36.1%` at `0.15`) |
| `scale_global_priors_by_n_obs` | `False` | Off (tested, 5 seeds) | Opt-in `1 / N_{b(c)}` scaling for batch-indexed protein efficiency and nonspecific intercept priors (and `1 / N` for shared nonspecific loadings). Slashes `GSE328561` `CD3+CD14+` FDP95 (`16.0% -> 1.9%`) and `10x 5k` `dual>=3` (`50.3% -> 4.1%`), but stays default `False` because it left `7.0` flat proteins on `GSE328561` (`3.4` under `gp_agg_robust`) |

## Latent space

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `n_latent`, `n_latent_u` | `30`, `10` | Inherited (MrVI) | `n_latent=10` was tested only together with other changes and was not better |
| `n_latent_sample` | `16` | Inherited (MrVI) | none |
| `u_prior` | `"mog"` | Tested, 5 seeds | On Mulè PBMCs (5 seeds), `"mog"` beats `"standard"` by `+1.3 pp` `u` cell-type purity (`0.873` vs `0.860`) and `+2.1 pp` `CD45RA/RO` subset purity (`0.930` vs `0.909`) |
| `u_prior_mixture_k` | `20` | Inherited (MrVI) | none |

## Networks

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `use_layer_norm`, `use_batch_norm` | `"both"`, `"none"` | Reasoned | Batch statistics can carry donor effects. The opposite choice was tested only together with other changes |
| `qu_kwargs` | 2 layers | Inherited (MrVI) | none |
| `qz_kwargs` | dropout 0.03, stopped gradients | Inherited (MrVI) | none |

## Training

| Setting | Default | Basis | Evidence |
| --- | --- | --- | --- |
| `max_epochs`, `n_epochs_kl_warmup` | 150, 100 | Benchmarked | All 30 default-model benchmark fits used them. Other schedules were not compared on real data. In simulations below 5,000 cells it missed donor effects in 3 of 24 fits, against 0 of 24 with 400 epochs |
| `lr` | `2e-3` | Inherited (MrVI) | none |
| `batch_size` | `256` | Inherited (totalVI) | none |
| Adam `eps`, `weight_decay` | `1e-8`, `1e-8` | Inherited (MrVI) | none |
| `early_stopping`, `early_stopping_after_kl_warmup` | `True`, `True` | Reasoned | Stopping before warm-up ends would weaken the priors. It does not prevent ambient leakage |
| `reduce_lr_on_plateau` | `False` | Inherited (MrVI) | none |
| `train_size` | 0.9 | Inherited (scvi-tools) | none |
| `device_cache` | `True` | Reasoned | Caches dense training/validation tensors on CUDA when free memory allows; pass `device_cache=False` to force host-side batching |

## Preprocessing

| Choice | In the examples | Evidence |
| --- | --- | --- |
| Variable genes | 2,000 in the quickstart, 4,000 in the benchmarks | The two were not compared |
| Empty-droplet method | `"scar"`; `"umi_window"` for protein-only matrices | Compared on one benchmark figure, with no effect claimed here |
| `max_adt_umi` | off | none |

The design records are in [`docs/adr`](https://github.com/mdmanurung/hdprovi/tree/main/docs/adr).
