# How the ambient-isotype model works

`protein_noise_model="ambient_isotype"` is HDProVI's default surface-protein likelihood. Rather than relying on an unanchored two-component mixture, it uses empty droplets and isotype control antibodies to split each protein's expected count into three physically interpretable components: **ambient antibody**, **nonspecific binding**, and **native biological signal**.

````{admonition} Key features
:class: tip

- **Three named count components:** Each protein's expected count decomposes into free-floating `ambient` antibody, `nonspecific` cell-surface binding, and `native` biological signal.
- **Empty-droplet anchoring:** The ambient component scales the measured empty-droplet antibody composition by a per-cell ambient burden $c_c$, following scAR {cite:p}`Sheng_2022`.
- **Isotype-anchored nonspecific factor:** A per-cell nuisance factor $h_c$, inferred from isotype controls and total ADT counts, governs nonspecific binding, following dsb {cite:p}`Mule_2022`.
- **Count-conditioned `native_posterior` and gating:** Updates the prior foreground weight $1 - \pi_{cp}$ with the observed count to compute a robust Bayes posterior probability $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$, preserving sharp dynamic range in `native_posterior` and supporting discrete `gate_proteins()` calls.
- **Fail-closed default:** Raises `ValueError` if `ambient_profile` or `isotype_names` is omitted. When controls are unavailable, pass `protein_noise_model="ambient"` (empty droplets only) or `"totalvi"` (neither control).
````

## Preliminaries

Each observed protein count $y_{cp}$ arises from either a **background** state or a **foreground** state. The background combines free-floating ambient antibody ($A$) and nonspecific cell-surface binding ($N$), whereas the foreground adds native biological signal ($S$). Both states share a per-batch capture efficiency $e$, following the two-component Negative Binomial mixture framework of totalVI {cite:p}`Gayoso_2021`:

$$
\text{count} \;\sim\; \text{background}\,\big(e\,(A+N)\big) \;\text{or}\; \text{foreground}\,\big(e\,(A+N+S)\big)
$$

### Notation reference

| Symbol | Meaning | Source |
| --- | --- | --- |
| $y_{cp}$ | Observed protein count for cell $c$ and protein $p$ | Input data |
| $z_c$ | Sample-aware latent representation of cell $c$ | HDProVI hierarchy |
| $a_{bp}$ | Ambient proportion of protein $p$ in batch, sample, or lane $b(c)$ | Empty droplets (`estimate_adt_ambient`) |
| $\mu^{\text{emp}}_{b(c)}$ | Empirical log mean ADT UMI count in empty droplets (`batch_ambient_log_scale` / `sample_ambient_log_scale`) | Empty droplets (`droplet_counts`) |
| $M_{s(c),p}$ | Sample-level measurement mask ($1$ measured, $0$ unmeasured) | `measured_proteins_by_sample` / `MuData` |
| $c_c$ | Per-cell ambient burden scaling the empty-droplet profile | Inferred |
| $h_c$ | Per-cell nuisance factor for nonspecific binding, inferred from isotype controls | Inferred |
| $\eta_{bp}$, $\Lambda_p$ | Per-batch offset and per-protein loading of nonspecific binding | Learned |
| $\alpha_{cp}$, $f_{cp}$, $\pi_{cp}$ | Decoder outputs from $z_c$ and batch: log baseline, foreground scale ($f_{cp} \ge 1.3$ via locked `fore_scale_min_margin=0.3`), and background mixing weight | Learned |
| $m_p$ | Target indicator ($1$ target antibody, $0$ isotype control) | `isotype_names` |
| $e_{bp}$ | Per-batch capture efficiency of protein $p$ | Learned |
| $\theta_p$ | Negative Binomial inverse dispersion | Learned |

## Generative process

```{figure} _static/plate_ambient-isotype.svg
:alt: Plate diagram of the ambient_isotype protein model showing latent variables, learned parameters, deterministic components A, N, pi, S, observed count y, and inference encoders below.
:width: 100%

Plate diagram of the `ambient_isotype` generative model for count $y_{cp}$ (cell $c$, protein $p$, batch/lane/sample $b/s$) and its three variational encoders below.
```

For each cell $c$ in batch or lane $b$ and each protein $p$, the generative process proceeds in four steps:

1. **Draw per-cell technical latent variables.** When `AmbientProfile.droplet_counts` is available, $\mu^{\text{emp}}_{b(c)}$ is anchored to the log mean empty-droplet ADT UMI count for that cell's batch, sample, or lane, and defaults to $0$ otherwise:

$$
\log c_c \sim \mathcal{N}(\mu^{\text{emp}}_{b(c)},\, 2^2), \qquad h_c \sim \mathcal{N}(0,\, I)
$$

2. **Construct the three mean components.** In the generative likelihood and noise decomposition, the locked margin `fore_scale_min_margin=0.3` bounds native signal on stained targets below at $0.3\,(A_{cp} + N_{cp})$ to prevent flat foreground collapse. For isotype controls ($m_p = 0$) and cells flagged by `unstained_key`, native signal is clamped to $S_{cp} = 0$:

$$
A_{cp} = c_c\, a_{bp}, \qquad
N_{cp} = \operatorname{softplus}\!\big(\eta_{bp} + \Lambda_p^{\top} h_c\big), \qquad
S_{cp} = m_p\, \mathbb{1}[c \notin \text{unstained}]\, \max\!\big(e^{\alpha_{cp}}\, f_{cp},\; 0.3\,(A_{cp} + N_{cp})\big)
$$

   For ambient-free counterfactual decoding in {meth}`~hdprovi.HDProVI.sample_counterfactual_expression`, {meth}`~hdprovi.HDProVI.differential_expression`, and {meth}`~hdprovi.HDProVI.predict_covariate_counterfactual`, both ambient antibody $A_{cp}$ and nonspecific binding $N_{cp}$ are omitted, giving pure native signal $m_p\, e^{\alpha_{cp}}\, f_{cp}$ without the $0.3\,(A_{cp} + N_{cp})$ lower bound.

3. **Assemble the background and foreground mixture means** under shared capture efficiency $e_{bp}$:

$$
\mu^{\text{bg}}_{cp} = e_{bp}\,(A_{cp} + N_{cp}), \qquad
\mu^{\text{fg}}_{cp} = e_{bp}\,(A_{cp} + N_{cp} + S_{cp})
$$

4. **Sample the observed count** from a two-component Negative Binomial mixture with inverse dispersion $\theta_p$:

$$
y_{cp} \sim \pi_{cp}\, \mathrm{NB}\!\big(\mu^{\text{bg}}_{cp},\, \theta_p\big)
 + (1 - \pi_{cp})\, \mathrm{NB}\!\big(\mu^{\text{fg}}_{cp},\, \theta_p\big)
$$

### Structural consequences

- **Isotype controls and `unstained_key` cells are strictly background:** Because $S_{cp} = 0$, $\mu^{\text{fg}}_{cp} = \mu^{\text{bg}}_{cp}$. For isotype controls, $\pi_{cp}$ drops out of the likelihood; for `unstained_key` cells, the background-mixing regularization penalty is skipped, and both `foreground_probability` and target `positive_probability` are clamped to `0`.
- **Additive background subtraction:** Native signal $S_{cp}$ captures only the excess above $A_{cp} + N_{cp}$ rather than carrying background multiplicatively.
- **Bounded foreground separation:** The locked `fore_scale_min_margin=0.3` constraint enforces $f_{cp} \ge 1.3$ and $S_{cp} \ge 0.3\,(A_{cp} + N_{cp})$ during training and decomposition, preventing foreground and background components from collapsing into one another.

## Inference

Alongside HDProVI's hierarchical cell-state encoder `qu`, which trains with 15% modality dropout and the partial-panel mask $M_{s(c),p}$, the model uses two lightweight nuisance encoders:

- **Ambient burden encoder:** Takes $\log(1 + y_{cp})$ across measured proteins and $\log(1 + \textstyle\sum_p y_{cp})$ to infer $q(\log c_c \mid y_c)$.
- **Isotype nuisance encoder:** Takes $\log(1 + y_{c,\text{iso}})$ for isotype controls and $\log(1 + \textstyle\sum_p y_{cp})$ to infer $q(h_c \mid y_{c,\text{iso}}, \log(1 + \textstyle\sum_p y_{cp}))$.

Training maximizes the HDProVI evidence lower bound (ELBO). Relative to `"totalvi"` mode, the objective adds $\mathrm{KL}\big(q(\log c)\,\|\,\mathcal{N}(\mu^{\text{emp}}_{b(c)}, 2^2)\big)$ and $\mathrm{KL}\big(q(h)\,\|\,\mathcal{N}(0, I)\big)$ in place of totalVI's empirical background prior. Three regularization terms stabilize estimation:

- **Nuisance dimension (`n_nuisance=1`):** Setting `n_nuisance > 1` activates locked orthogonality regularization (`nuisance_ortho_reg=1e-2`) across normalized nuisance loadings.
- **Zero-sum cross-batch efficiency prior:** Constraining $\text{mean}_b \log e_{bp} = 0$ fixes $e_{0p} = 1$ on single-batch cohorts while leaving cross-batch titration ratios free. Per-batch log-efficiency deviations ($\sigma_w = 0.5$) are scaled by $1 / N_{b(c),p}$ (or $1 / N_{b(c)}$) and protein-mean hyperpriors by $1 / N$, so global prior strength remains $O(1)$ across cohort sizes.
- **Background-mixing penalty:** A $10^{-3}$ penalty nudges mixing logits toward background, matching totalVI.

## Tasks

### Noise decomposition and `native_posterior`

Calling {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` returns each efficiency-scaled component per cell and protein (see [PBMC cohort showcase](guides/pbmc_showcase.md) for a worked example and [Reading the outputs](guides/outputs.md) for shapes and units):

$$
\text{native} = e_{bp}\,(1 - \pi_{cp})\, S_{cp}, \qquad
\text{ambient} = e_{bp}\, A_{cp}, \qquad
\text{nonspecific} = e_{bp}\, N_{cp}
$$

- **`observed`:** Fitted total expected count ($\text{native} + \text{ambient} + \text{nonspecific}$), not the raw measured count.
- **`foreground_probability`:** Prior foreground weight $1 - \pi_{cp}$ from the decoder, before conditioning on $y_{cp}$.
- **`positive_probability`:** Robust Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$, computed in log space with a locked symmetric 1% heavy-tailed outlier Negative Binomial mixture (`outlier_bg_prob=0.01`, mean $\max(\mu^{\text{fg}}_{cp}, 50)$, dispersion $0.5$). Sharing this outlier component across background and foreground ensures that antibody aggregates on negative cells revert to their low prior without tail inversion on bright expressers. Use {meth}`~hdprovi.HDProVI.gate_proteins` (`threshold=0.5`, optionally with `min_native_counts` or `min_fold_over_background`) for discrete calls.
- **`native_posterior`:** Conjugate Gamma-Poisson foreground posterior expectation conditioned on $y_{cp}$ and weighted by `positive_probability`:

$$
\text{native\_posterior}_{cp}
= P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)\,
  \frac{S_{cp}}{A_{cp} + N_{cp} + S_{cp}}\,
  \frac{\theta_p + y_{cp}}{\theta_p / \mu^{\text{fg}}_{cp} + 1}
$$

  Conditioning on observed counts preserves sharp dynamic range within lineages while collapsing background cells toward zero.

By default, isotype controls are omitted (`drop_isotypes=True`) and appear as `NaN` in `get_protein_foreground_probability()`. Unmeasured donor–protein entries remain `NaN` unless `impute_unmeasured=True`.

### Uncertainty intervals and control calibration

{func}`~hdprovi.protein_native_intervals` computes per-cell quantiles of native protein signal across pooled training seeds. For single-fit quantiles, pass `quantiles=(0.025, 0.5, 0.975)` to `get_protein_noise_decomposition()`:

```python
from hdprovi import calibrate_protein_intervals, protein_native_intervals

intervals = protein_native_intervals(models_by_seed, adata, n_draws=100)
cal = calibrate_protein_intervals(
    intervals,
    control_cells=is_unstained_mask,
    per_protein=True,
    observed_counts=raw_protein_df,
)
```

- **`estimand="count"` (default):** Each draw samples foreground membership with probability `positive_probability` (else `0`) and partitions $y_{cp}$ via the exact shared-dispersion $\text{BetaBinomial}(y_{cp},\, \theta_p s_{cp},\, \theta_p (1 - s_{cp}))$. Every draw stays within $[0, y_{cp}]$ and remains compatible with integer-offset calibration.
- **`estimand="rate"`:** Returns continuous underlying native-rate intervals $p \cdot \text{Gamma}(\theta_p + y_{cp},\, \theta_p / \mu_{\text{fg}} + 1)$ with $p \sim \text{Beta}(\theta_p s_{cp},\, \theta_p (1 - s_{cp}))$; this mode is incompatible with integer-offset calibration.

Follow three practical rules when constructing and calibrating native-count intervals:

- **Pool multiple seeds with `n_draws=100`:** Single-fit variational intervals under-cover true native counts. Pool draws across independent training seeds, inspect `between_seed_share` for seed disagreement, and keep `n_draws=100` per seed so 95% interval tails remain stable.
- **Calibrate per protein on held-out negative controls:** Pass `per_protein=True` (default `max_offset=None`) and `observed_counts` to {func}`~hdprovi.calibrate_protein_intervals`, using held-out unstained cells or a boolean `cells x proteins` absent-marker mask. Per-protein calibration brings abundant ubiquitous markers such as CD18 and HLA-ABC to target coverage without widening already-calibrated markers, while preserving `upper <= y`.
- **Do not calibrate on held-out isotypes:** Isotype controls can reach full coverage while abundant biological proteins in the same cells remain under-covered.

## Known limits

Review these structural limits before drawing conclusions from negative controls or long training runs:

- **In-sample vs. unseen cell populations:** Background removal is stronger for cell populations represented during training than for completely unseen populations, where residual counts concentrate on abundant ubiquitous markers such as CD18 and HLA-ABC. Include representative populations during training or register known unstained controls via `unstained_key`.
- **Native vs. nonspecific identifiability:** When the data cannot separate $S$ from $N$, or when overly long training lets native signal absorb ambient counts, the native and nonspecific components are not uniquely identified. Always inspect `model.run_diagnostics()` and `model.get_decontamination_diff()`.
- **Missing `droplet_counts`:** Hand-constructed `AmbientProfile` objects that omit `droplet_counts` fall back to a $\mathcal{N}(0, 2^2)$ prior on log ambient burden instead of empirical empty-droplet centering.
- **Donors without isotype controls in multi-cohort panels:** Target-only donors fall back to the batch-level nonspecific baseline `softplus(nuisance_eta)` ($h = 0$) rather than setting nonspecific binding to zero, whereas RNA-only donors remain `0`. Inspect `model.sample_noise_modes_` to verify the resolved mode for each sample.

## Next steps

- **[PBMC cohort showcase](guides/pbmc_showcase.md):** See `ambient_isotype` denoising, coexpression marginals, and diagnostics on real human PBMCs.
- **[Reading the outputs](guides/outputs.md):** Look up units, shapes, and diagnostic flags for every protein output.
- **[Scope and limits](scope.md):** Review modeling assumptions and where alternative tools fit better.
