# How the ambient isotype model works

`protein_noise_model="ambient_isotype"` splits the expected count of each protein into ambient, nonspecific and native parts. It is the default, and it needs an ambient profile and isotype names ([quickstart](quickstart.md)). This page explains how it works and gives its equations. With count-conditioned `gamma_poisson` `native_posterior`, empirical empty-droplet burden anchoring, and hierarchical cross-batch efficiency priors, it was tested on the Mulè PBMC CITE-seq cohort. It removed `94.5%` of the counts of an isotype that was not declared as one (5 seeds, `94.1–95.0%`; `experiments/figures/output/tables/fig2_heldout_iso.tsv`).

Unstained cells still show a gap between in-sample and unseen cell populations, although count-conditioned `gamma_poisson` `native_posterior` substantially narrows it. When unstained cells were part of the training data, the model removed `81.7%` of their counts (5 seeds, `78.1–86.4%`; `experiments/figures/output/tables/ed_fig8_metrics.tsv`). When they were kept out of training, it removed `74.0%` (5 seeds, `73.3–74.5%`; `experiments/figures/output/tables/fig2_summary.tsv`; `72.6%` in the 3-seed default-selection sweep in [Why each default](defaults.md)), leaving residual counts mainly on abundant ubiquitous proteins (such as CD18 and HLA-ABC). Register known unstained controls via `unstained_key` or include representative cell populations in training.

````{admonition} Key features
:class: tip

- **Three named parts of the expected count.** The fitted mean of each protein in each cell is ambient antibody, nonspecific binding or native signal. Each part is returned per cell and protein.
- **Ambient profile from empty droplets.** The ambient part scales a measured antibody mix by a per-cell burden, as scAR {cite:p}`Sheng_2022` does.
- **Nonspecific binding from isotype controls.** A per-cell factor $h$ comes from the isotype counts and the log total ADT count of the cell. It sets the nonspecific term, in the spirit of dsb {cite:p}`Mule_2022`.
- **Foreground probability & `native_posterior`.** Each target protein in each cell gets $1-\pi_{cp}$ (prior foreground weight) and exact Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$, giving `native_posterior` and discrete `gate_proteins()` calls (with optional `min_native_counts` / `min_fold_over_background` guards).
- **The default model.** It raises `ValueError` when the ambient profile or the isotype names are missing. Set `protein_noise_model="totalvi"` to fit without them.
````

In words: each protein count comes from a background or a foreground component. The background has two parts, ambient antibody that floats free in the droplet and nonspecific binding to the cell. The foreground adds the native signal on top. The mixture follows totalVI {cite:p}`Gayoso_2021`. The native signal is built differently (step 2).

Here $e$ is the efficiency, $A$ the ambient part, $N$ the nonspecific part and $S$ the native signal:

$$
\text{count} \;\sim\; \text{background}\,\big(e\,(A+N)\big) \;\text{or}\; \text{foreground}\,\big(e\,(A+N+S)\big)
$$

## The model as a plate diagram

```{figure} _static/plate_ambient-isotype.svg
:alt: Plate diagram of the ambient_isotype protein model. The sample-aware latent z and the batch give the background weight pi and the native signal S. The ambient part A is a per-cell burden times the empty-droplet profile. The nonspecific part N comes from a per-cell factor h, a per-batch offset and a per-protein loading. The count y is a mixture of two negative binomials scaled by the efficiency e, with dispersion theta. Three encoders infer z, the burden and h.
:width: 100%

Generative model for the count $y_{cp}$ of protein $p$ in cell $c$. Arrows run from parent to child. Plates repeat what they hold: over cells ($c$), proteins ($p$) and batch or lane/sample by protein ($b/s, p$). Dashed circles are functions of their parents, and the efficiency $e_{bp}$ uses a zero-sum cross-batch centered hierarchical Gaussian prior scaled by $1 / N_{b(c)}$. The panel below the diagram lists the three encoders that give the approximate posteriors of $z$ (with 15% modality dropout and partial-panel mask $M_{s,p}$), $\log c$ and $h$.
```

## Symbols

Read the table once, then use it as a lookup for the equations below.

  | Symbol                              | Meaning                                                                                                     | Source                                  |
  | ----------------------------------- | ----------------------------------------------------------------------------------------------------------- | --------------------------------------- |
  | $y_{cp}$                            | observed count                                                                                              | data                                    |
  | $z_c$                               | sample-aware latent of the cell                                                                             | HDProVI hierarchy                       |
  | $a_{bp}$                            | ambient profile: share of protein $p$ among ambient counts in batch, sample, or lane $b(c)$                 | empty droplets (`estimate_adt_ambient`) |
  | $\mu^{\text{emp}}_{b(c)}$           | empirical log mean empty-droplet ADT UMI burden (`batch_ambient_log_scale` / `sample_ambient_log_scale`)  | empty droplets (`droplet_counts`)       |
  | $M_{s(c),p}$                        | sample-level protein measurement mask (1 measured, 0 unmeasured)                                            | `measured_proteins_by_sample` / `MuData`|
  | $c_c$                               | ambient burden of the cell, a scale on the profile                                                          | inferred                                |
  | $h_c$                               | nuisance factor of the cell, from the isotype controls                                                      | inferred                                |
  | $\eta_{bp}$, $\Lambda_p$            | per-batch offset and per-protein loading of the nonspecific term                                            | learned                                 |
  | $\alpha_{cp}$, $f_{cp}$, $\pi_{cp}$ | decoder outputs from $z_c$ and batch: log background level, foreground scale ($f_{cp} \ge 1.3$ with locked `fore_scale_min_margin=0.3`), background weight | learned                                 |
  | $m_p$                               | 1 for a target protein, 0 for an isotype control                                                            | `isotype_names`                         |
  | $e_{bp}$                            | per-batch efficiency of protein $p$                                                                         | learned                                 |
  | $\theta_p$                          | negative binomial dispersion                                                                                | learned                                 |

## Generative model

The model has four steps for cell $c$ in batch $b$ and protein $p$.

**Step 1. Draw the per-cell variables.** When `AmbientProfile.droplet_counts` is present, $\mu^{\text{emp}}_{b(c)}$ is automatically anchored to the log mean empty-droplet ADT UMI count for the cell's batch or sample/lane (falling back to $0$ when omitted).

$$
\log c_c \sim \mathcal{N}(\mu^{\text{emp}}_{b(c)},\, 2^2), \qquad h_c \sim \mathcal{N}(0,\, I)
$$

**Step 2. Build the three parts of the mean.** In the generative likelihood and noise decomposition (with locked `fore_scale_min_margin=0.3`), the target native signal is floored at $0.3\,(A_{cp} + N_{cp})$ to prevent flat foreground collapse, and is clamped to $S_{cp} = 0$ on isotype controls ($m_p = 0$) and on cells marked by `unstained_key`:

$$
A_{cp} = c_c\, a_{bp}, \qquad
N_{cp} = \operatorname{softplus}\!\big(\eta_{bp} + \Lambda_p^{\top} h_c\big), \qquad
S_{cp} = m_p\, \mathbb{1}[c \notin \text{unstained}]\, \max\!\big(e^{\alpha_{cp}}\, f_{cp},\; 0.3\,(A_{cp} + N_{cp})\big)
$$

For ambient-free counterfactual decoding (`_deterministic_decode`, used by `get_counterfactual_expression()`, `differential_expression()`, and `predict_covariate_counterfactual()`), droplet ambient $A_{cp}$ and nonspecific binding $N_{cp}$ are omitted, so pure native signal is $m_p\, e^{\alpha_{cp}}\, f_{cp}$ without the $0.3\,(A_{cp} + N_{cp})$ floor.

**Step 3. Form the two mixture means.** Both share the efficiency $e_{bp}$.

$$
\mu^{\text{bg}}_{cp} = e_{bp}\,(A_{cp} + N_{cp}), \qquad
\mu^{\text{fg}}_{cp} = e_{bp}\,(A_{cp} + N_{cp} + S_{cp})
$$

**Step 4. Draw the count** from a two-component negative binomial (NB) mixture with dispersion $\theta_p$:

$$
y_{cp} \sim \pi_{cp}\, \mathrm{NB}\!\big(\mu^{\text{bg}}_{cp},\, \theta_p\big)
 + (1 - \pi_{cp})\, \mathrm{NB}\!\big(\mu^{\text{fg}}_{cp},\, \theta_p\big)
$$

### What follows from the equations

1. **Isotype controls and `unstained_key` cells are background only.** For isotype controls ($m_p = 0$) and for known unstained control cells registered via `unstained_key`, $S_{cp} = 0$ so $\mu^{\text{fg}}_{cp} = \mu^{\text{bg}}_{cp}$. For isotype controls, their mixing weight does not change the likelihood and is not identified; for `unstained_key` cells, the background-mixing regularization penalty is skipped and `foreground_probability` and target `positive_probability` are clamped to $0$.
2. **Native signal is the excess of the foreground over the background.** Only $S$ is native. $A$ and $N$ are removed.
3. **The native signal of a stained target protein stays bounded away from zero.** Both $e^{\alpha_{cp}} > 0$ and $f_{cp} \ge 1.3$ (`fore_scale_min_margin=0.3`, locked), and the generative/decomposition likelihood further enforces $S_{cp} \ge 0.3\,(A_{cp} + N_{cp})$ so foreground and background remain separated during training and decomposition (while counterfactual `_deterministic_decode` uses the ambient-free $e^{\alpha_{cp}}\, f_{cp}$).

The prior on $\log c$ is $\mathcal{N}(\mu^{\text{emp}}_{b(c)}, 2^2)$, centered on $\mu^{\text{emp}}_{b(c)}$ whenever `droplet_counts` are present (or $(0, 2^2)$ otherwise). The factor $h$ has one dimension by default (`n_nuisance=1`; setting `n_nuisance > 1` activates orthogonality regularization across nuisance loadings). The batch efficiency $e_{bp}$ uses a zero-sum cross-batch centered hierarchical Gaussian prior ($\text{mean}_b \log e_{bp} = 0$, fixing $e_{0p} = 1$ on single-batch cohorts while leaving batch-to-batch titration ratios free) with $1/N_{b(c)}$ batch-size prior scaling, and locked `fore_scale_min_margin=0.3` sets $f_{cp} \ge 1.3$ plus the $0.3\,(A_{cp} + N_{cp})$ separation floor in the generative/decomposition likelihood. Native protein can absorb ambient, more so on longer fits; see the known limits in the changelog.

## How it is fitted

Two small encoders sit next to the HDProVI encoder (`qu` is trained with 15% modality dropout and masked by $M_{s(c),p}$), as the panel under the diagram shows:

- A **burden encoder** reads $\log(1 + y_{cp})$ across measured proteins and $\log(1 + \textstyle\sum_p y_{cp})$ and gives $q(\log c_c \mid y_c)$.
- An **isotype encoder** reads $\log(1 + y_{c,\text{iso}})$ for the isotype controls and $\log(1 + \textstyle\sum_p y_{cp})$ and gives $q(h_c \mid \text{isotypes}, \log(1 + \textstyle\sum_p y_{cp}))$.

Training maximises the HDProVI evidence lower bound. In this mode the loss gains two terms, $\mathrm{KL}\big(q(\log c)\,\|\,\mathcal{N}(\mu^{\text{emp}}_{b(c)}, 2^2)\big)$ and $\mathrm{KL}\big(q(h)\,\|\,\mathcal{N}(0, I)\big)$, and the totalVI prior on the background level is not used. A small $10^{-3}$ penalty pulls the mixing logit toward the background, as in totalVI.

## What you read out

`model.get_protein_noise_decomposition()` returns, per cell and protein, each part times the efficiency:

$$
\text{native} = e_{bp}\,(1 - \pi_{cp})\, S_{cp}, \qquad
\text{ambient} = e_{bp}\, A_{cp}, \qquad
\text{nonspecific} = e_{bp}\, N_{cp}
$$

- `observed` is their sum, the fitted expected count. It is not the measured count.
- `foreground_probability` is $1 - \pi_{cp}$, the decoder's prior weight on the foreground.
- `positive_probability` is the robust Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$ computed in log-space from the two NB mixture components with a locked symmetric 1% heavy-tailed outlier NB mixture (`outlier_bg_prob=0.01`, mean $\max(\mu^{\text{fg}}_{cp}, 50)$, dispersion $0.5$, mixed equally into both the background and foreground likelihoods so negative cells with antibody aggregates revert to their low prior without tail inversion on bright positive expressers). Use `model.gate_proteins(threshold=0.5)` (optionally with `min_native_counts` / `min_fold_over_background` effect-size guards) for discrete positivity calls, and `model.get_decontamination_diff()` / `model.run_diagnostics()` to inspect pre- vs. post-denoising count changes.
- `native_posterior` is the conjugate Gamma-Poisson foreground posterior native expectation conditioned on the observed count $y_{cp}$ and weighted by that same robust `positive_probability` (sharing the symmetric 1% heavy-tailed outlier mixture). Compared to the prior-weighted `native` mean, `native_posterior` sharpens within-lineage dynamic range (median positive-lineage Spearman rank agreement `0.993` across 6 benchmark cohorts in [Why each default](defaults.md), and `0.997` across 5 Mulè PBMC seeds in `experiments/figures/output/tables/fig2_summary.tsv`).
- Isotype columns are omitted from `get_protein_noise_decomposition()` and are `NaN` in `get_protein_foreground_probability()`. Unmeasured proteins on partial-panel or RNA-only donors are `NaN` by default (`impute_unmeasured=False`); pass `impute_unmeasured=True` to read imputed native protein counts.

## Uncertainty of the native counts

`hdprovi.protein_native_intervals(models, adata)` gives per-cell quantiles of the native count of each protein (`estimand="count"`, the default). Each draw samples foreground with robust posterior probability $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$; otherwise the draw is 0. Under `estimand="count"`, each foreground draw uses the exact shared-dispersion $\text{BetaBinomial}(y_{cp},\, \theta_p s_{cp},\, \theta_p (1 - s_{cp}))$ split (so every draw stays bounded in $[0, y_{cp}]$ and compatible with integer-offset calibration). Passing `estimand="rate"` instead returns continuous underlying native-rate intervals: $p \cdot \text{Gamma}(\theta_p + y_{cp},\, \theta_p / \mu_{\text{fg}} + 1)$ with $p \sim \text{Beta}(\theta_p s_{cp},\, \theta_p (1 - s_{cp}))$. `calibrate_protein_intervals()` rejects `estimand="rate"` intervals because its integer offset applies to discrete counts.

Pass several fits of the same data that differ only in their training seed. Their draws are pooled with equal weight. One fit's interval is far narrower than the error of the native/ambient split. In the pilot, a single fit covered planted native counts in 83% of entries at nominal 95%; 5 pooled seeds covered 89%. Use 100 draws per seed; 25 draws lose 4-9 points of coverage in the tails. `between_seed_share` reports how much of the spread comes from seed disagreement.

Intervals are uncalibrated until checked against cells with known native = 0. `hdprovi.calibrate_protein_intervals(intervals, control_cells, per_protein=False, observed_counts=None)` widens the bounds by the smallest count offset that brings the controls to 95% coverage and labels each protein `calibrated` or `uncalibrated` (control coverage below 0.90). Pass `per_protein=True` when abundant antibodies (such as CD18 or HLA-ABC) require larger protein-specific offsets without inflating intervals for well-behaved markers, and pass `observed_counts` to clamp calibrated upper bounds strictly to `[0, y]`. Control cells are unstained cells processed with the stained ones and kept out of training; a boolean cells x proteins table also works, for example for proteins known to be absent.

- On both simulations the global offset (1 and 2 counts) carried 95% coverage over to cells with real signal (0.948 on both). Before calibration, five pooled seeds covered 0.89 and 0.84. The least covered protein reached 0.90 and 0.68 after global calibration, so check single proteins.
- A held-out isotype is not a usable control: it was always covered while abundant proteins in the same cells were not.
- On Mulè unstained cells kept out of training, a single global offset leaves 6 of 84 proteins uncalibrated, led by CD18 (50% covered), HLA-ABC (58%) and CD5 (60%). With `per_protein=True` (default `max_offset=None`) and `observed_counts`, all 84 proteins reach calibrated coverage (`0/84` uncalibrated, min `93.0%`) with zero median width increase on already-calibrated markers and `upper <= y` preserved everywhere; still treat abundant-protein point estimates in unstained cells with caution.

`get_protein_noise_decomposition(..., quantiles=(0.025, 0.5, 0.975))` adds `native_count_q<level>` from the one fit.

## Why unanchored joint VAEs induce false coexpression (and how HDProVI avoids it)

Single-level joint multimodal VAEs such as `totalVI` can induce synthetic double-positive populations (e.g., `CD4+CD8+` T cells or `CD19+CD14+` cross-lineage streaks) through four compounding mechanisms:

1. **Non-subtracted multiplicative foreground**: `totalVI`'s `get_normalized_expression(..., include_protein_background=False)` returns $(1 - \pi_{cp})\,\beta_{cp}\,\alpha_{cp}$, retaining background $\beta_{cp}$ inside foreground predictions.
2. **Shared-latent smoothing across 3'-mRNA-sparse boundaries**: Because *CD4* mRNA suffers high dropout in 3' scRNA-seq, `CD4` and `CD8` T cells sit in adjacent transcriptional neighborhoods; decoding prior weights $1 - \pi_{cp}(z_c)$ smoothly over a single shared latent `z` creates a continuous `CD4+CD8+` interpolation bridge.
3. **Unmodeled per-cell Fc/ambient coupling**: Without empty-droplet `AmbientProfile` anchoring or an isotype-anchored nonspecific factor $h_c$, correlated technical background (e.g., debris or Fc-sticky monocytes) is absorbed into `z`, generating diagonal cross-lineage streaks (`CD19+CD14+`, `CD3+CD14+`).
4. **Prior-only decoding**: Prior-only $1 - \pi_{cp}(z_c)$ assigns nonzero protein signal whenever a cell's latent neighborhood sits near positive cells, even when observed $y_{cp}$ is at background.

`HDProVI` breaks this chain by (i) additively subtracting empty-droplet ambient $A_{cp}$ and isotype-anchored nonspecific binding $N_{cp}$, (ii) training `qu` with 15% modality dropout, (iii) conditioning on observed counts via conjugate Gamma-Poisson `native_posterior` and robust Bayes positivity, and (iv) applying compound effect-size gating (`gate_proteins(..., min_native_counts=3.0, min_fold_over_background=2.0)`), reducing Mulè `CD4+CD8+` (`≥ 3` counts) from `68.5%` in `totalVI` (`73.9%` within T cells) to `1.0%` (`1.2%` within T cells) while preserving true `CD19+CD20+` B-cell coexpression (`11.1%` vs. `11.7%`).

## Limits

- Where the fit cannot tell $S$ from $N$, native and nonspecific are not separately identified.
- When `droplet_counts` are present on `AmbientProfile`, HDProVI automatically centers the $\log c$ prior on the empty-droplet mean ADT UMI count across pooled, per-batch, and per-sample/lane profiles; if a hand-constructed `AmbientProfile` omits `droplet_counts`, the prior remains centered at $(0.0, 2.0)$.
- Always inspect `model.run_diagnostics()` and `model.get_decontamination_diff()` on proteins with very low counts or high upper-tail aggregate UMI droplets (`estimate_adt_ambient(..., max_adt_umi=...)`).
- When a donor in a multi-cohort panel measures target proteins without isotype controls, HDProVI falls back to the batch-level nonspecific baseline `softplus(nuisance_eta)` (`h = 0`) rather than hard-zeroing nonspecific binding (RNA-only donors stay at `0`) and logs the resolved per-sample mode in `model.sample_noise_modes_`.
