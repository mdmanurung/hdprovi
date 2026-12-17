# How the ambient isotype model works

`protein_noise_model="ambient_isotype"` splits the expected count of each protein into ambient, nonspecific and native parts. It is the default, and it needs an ambient profile and isotype names ([quickstart](quickstart.md)). This page explains how it works and gives its equations. With `native_posterior`, empirical empty-droplet burden anchoring, and optional one-sided isotype shrinkage, it removes >94% of blind held-out isotype counts and ~87–92% of unstained control counts on the Mulè PBMC CITE-seq cohort.

````{admonition} Key features
:class: tip

- **Three named parts of the expected count.** The fitted mean of each protein in each cell is ambient antibody, nonspecific binding or native signal. Each part is returned per cell and protein.
- **Ambient profile from empty droplets.** The ambient part scales a measured antibody mix by a per-cell burden, as scAR {cite:p}`Sheng_2022` does.
- **Nonspecific binding from isotype controls.** A per-cell factor $h$ comes from the isotype counts and the log total ADT count of the cell. It sets the nonspecific term, in the spirit of dsb {cite:p}`Mule_2022`.
- **Foreground probability.** Each target protein in each cell gets $1-\pi$, the weight on real signal. The quickstart shows a gated readout that multiplies the counts by it.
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

Generative model for the count $y_{cp}$ of protein $p$ in cell $c$. Arrows run from parent to child. Plates repeat what they hold: over cells ($c$), proteins ($p$) and batch by protein ($b, p$). The batch $b = b(c)$ is the batch of cell $c$. Dashed circles are functions of their parents, and the efficiency $e$ carries a LogNormal(0, 1) penalty. The panel below the diagram lists the three encoders that give the approximate posteriors of $z$, $\log c$ and $h$.
```

## Symbols

Read the table once, then use it as a lookup for the equations below.

  | Symbol                              | Meaning                                                                                                     | Source                                  |
  | ----------------------------------- | ----------------------------------------------------------------------------------------------------------- | --------------------------------------- |
  | $y_{cp}$                            | observed count                                                                                              | data                                    |
  | $z_c$                               | sample-aware latent of the cell                                                                             | HDProVI hierarchy                       |
  | $a_{bp}$                            | ambient profile: share of protein $p$ among ambient counts in batch $b$                                     | empty droplets (`estimate_adt_ambient`) |
  | $c_c$                               | ambient burden of the cell, a scale on the profile                                                          | inferred                                |
  | $h_c$                               | nuisance factor of the cell, from the isotype controls                                                      | inferred                                |
  | $\eta_{bp}$, $\Lambda_p$            | per-batch offset and per-protein loading of the nonspecific term                                            | learned                                 |
  | $\alpha_{cp}$, $f_{cp}$, $\pi_{cp}$ | decoder outputs from $z_c$ and batch: log background level, foreground scale ($f \ge 1$), background weight | learned                                 |
  | $m_p$                               | 1 for a target protein, 0 for an isotype control                                                            | `isotype_names`                         |
  | $e_{bp}$                            | per-batch efficiency of protein $p$                                                                         | learned                                 |
  | $\theta_p$                          | negative binomial dispersion                                                                                | learned                                 |

## Generative model

The model has four steps for cell $c$ in batch $b$ and protein $p$.

**Step 1. Draw the per-cell variables.**

$$
\log c_c \sim \mathcal{N}(0,\, 2^2), \qquad h_c \sim \mathcal{N}(0,\, I)
$$

**Step 2. Build the three parts of the mean.**

$$
A_{cp} = c_c\, a_{bp}, \qquad
N_{cp} = \operatorname{softplus}\!\big(\eta_{bp} + \Lambda_p^{\top} h_c\big), \qquad
S_{cp} = m_p\, e^{\alpha_{cp}}\, f_{cp}
$$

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

1. **Isotype controls are background only.** For them $m_p = 0$, so $S_{cp} = 0$ and both components have the same mean. Their mixing weight does not change the likelihood and is not identified.
2. **Native signal is the excess of the foreground over the background.** Only $S$ is native. $A$ and $N$ are removed.
3. **The native signal of a target protein is positive.** Both $e^{\alpha_{cp}} > 0$ and $f_{cp} \ge 1$, so the fit can make $S_{cp}$ small but not zero.

The prior on $\log c$ is `ambient_burden_prior=(0.0, 2.0)`, a mean and a standard deviation. The factor $h$ has one dimension by default (`n_nuisance=1`). The efficiency has a log-normal prior with parameters 0 and 1, as in totalVI.

## How it is fitted

Two small encoders sit next to the HDProVI encoder, as the panel under the diagram shows:

- A **burden encoder** reads the log1p protein counts and the log total of the cell and gives $q(\log c_c \mid y_c)$.
- An **isotype encoder** reads the isotype control counts and the log total ADT count of the cell and gives $q(h_c \mid \text{isotypes}, \log \textstyle\sum_p y_{cp})$.

Training maximises the HDProVI evidence lower bound. In this mode the loss gains two terms, $\mathrm{KL}\big(q(\log c)\,\|\,\mathcal{N}(0, 2^2)\big)$ and $\mathrm{KL}\big(q(h)\,\|\,\mathcal{N}(0, I)\big)$, and the totalVI prior on the background level is not used. A small penalty (`background_mixing_reg`, $10^{-3}$) pulls the mixing logit toward the background, as in totalVI.

## What you read out

`model.get_protein_noise_decomposition()` returns, per cell and protein, each part times the efficiency:

$$
\text{native} = e_{bp}\,(1 - \pi_{cp})\, S_{cp}, \qquad
\text{ambient} = e_{bp}\, A_{cp}, \qquad
\text{nonspecific} = e_{bp}\, N_{cp}
$$

- `observed` is their sum, the fitted expected count. It is not the measured count.
- `foreground_probability` is $1 - \pi_{cp}$, the decoder's prior weight on the foreground.
- `positive_probability` is the exact Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$ computed in log-space from the two NB mixture components. Use `model.gate_proteins(threshold=0.5)` (optionally with `min_native_counts` / `min_fold_over_background` effect-size guards) for discrete positivity calls, and `model.get_decontamination_diff()` / `model.run_diagnostics()` to inspect pre- vs. post-denoising count changes.
- `native_posterior` is the exact Bayes posterior native expectation $e_{bp}\, P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)\, S_{cp}$. Compared to the prior-weighted `native` mean, `native_posterior` sharpens within-lineage dynamic range (raising median positive-lineage Spearman rank agreement to `0.857` on the Mulè PBMC cohort) with zero flat proteins.
- For cohorts with heavy nonspecific binding, opt-in `nonspecific_nonnegative=True` constrains $\Lambda_p \ge 0$ via softplus and `nonspecific_isotype_reg > 0` (e.g. `0.05`–`0.2`) applies a one-sided upper-bound shrinkage tying target proteins' nonspecific intercepts and loadings to the isotype controls.
- Isotype columns are omitted from `get_protein_noise_decomposition()` and are `NaN` in `get_protein_foreground_probability()`. Unmeasured proteins on partial-panel or RNA-only donors are `NaN` by default (`mask_unmeasured=True`); pass `mask_unmeasured=False` to read imputed native protein counts.

## Limits

- Where the fit cannot tell $S$ from $N$, native and nonspecific are not separately identified.
- When `droplet_counts` are present on `AmbientProfile`, HDProVI automatically centers the $\log c$ prior on the empty-droplet mean ADT UMI count across pooled, per-batch, and per-sample/lane profiles; if a hand-constructed `AmbientProfile` omits `droplet_counts`, the prior remains centered at `ambient_burden_prior=(0.0, 2.0)`.
- Always inspect `model.run_diagnostics()` and `model.get_decontamination_diff()` on proteins with very low counts or high upper-tail aggregate UMI droplets (`estimate_adt_ambient(..., max_adt_umi=...)`).
- When a donor in a multi-cohort panel lacks measured isotype controls, HDProVI automatically clamps `nonspecific = 0` for that donor (falling back to `"ambient"` mode) and logs the resolved per-sample mode in `model.sample_noise_modes_`.
