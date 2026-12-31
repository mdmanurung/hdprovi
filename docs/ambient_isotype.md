# How the ambient-isotype model works

`protein_noise_model="ambient_isotype"` is HDProVI's default surface-protein likelihood. Rather than relying solely on an unanchored two-component mixture, it uses empty droplets and isotype control antibodies to split each protein's expected count into three physically interpretable components—**ambient soup**, **nonspecific binding**, and **native biological signal**.

````{admonition} Key features
:class: tip

- **Three named count components:** Every protein expectation decomposes into `ambient` antibody soup, `nonspecific` cell-level binding, and `native` biological signal.
- **Empty-droplet anchoring:** The ambient component scales a measured empty-droplet antibody mix by a per-cell burden $c_c$, inspired by scAR {cite:p}`Sheng_2022`.
- **Isotype-anchored nonspecific factor:** A per-cell nuisance factor $h_c$ inferred from isotype controls and total ADT counts drives nonspecific binding, inspired by dsb {cite:p}`Mule_2022`.
- **Count-conditioned `native_posterior` & gating:** Combines prior foreground weight $1 - \pi_{cp}$ with robust Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$ for sharp dynamic range (`native_posterior`) and discrete `gate_proteins()` calls.
- **Fail-closed default:** Raises `ValueError` if `ambient_profile` or `isotype_names` is omitted; pass `protein_noise_model="ambient"` (empty droplets only) or `"totalvi"` (neither) when controls are unavailable.
````

## Preliminaries

Conceptually, each observed protein count $y_{cp}$ comes from either a **background** state or a **foreground** state. The background combines free-floating ambient antibody ($A$) and nonspecific cell-surface binding ($N$), while the foreground adds native biological signal ($S$) on top. Both components share a per-batch capture efficiency $e$, following the two-component Negative Binomial mixture framework of totalVI {cite:p}`Gayoso_2021`:

$$
\text{count} \;\sim\; \text{background}\,\big(e\,(A+N)\big) \;\text{or}\; \text{foreground}\,\big(e\,(A+N+S)\big)
$$

### Notation reference

| Symbol | Meaning | Source |
| --- | --- | --- |
| $y_{cp}$ | Observed protein count for cell $c$, protein $p$ | Input data |
| $z_c$ | Sample-aware latent representation of cell $c$ | HDProVI hierarchy |
| $a_{bp}$ | Ambient share of protein $p$ in batch, sample, or lane $b(c)$ | Empty droplets (`estimate_adt_ambient`) |
| $\mu^{\text{emp}}_{b(c)}$ | Empirical log mean empty-droplet ADT UMI burden (`batch_ambient_log_scale` / `sample_ambient_log_scale`) | Empty droplets (`droplet_counts`) |
| $M_{s(c),p}$ | Sample-level measurement mask ($1$ measured, $0$ unmeasured) | `measured_proteins_by_sample` / `MuData` |
| $c_c$ | Per-cell ambient burden scaling the empty-droplet profile | Inferred |
| $h_c$ | Per-cell nonspecific nuisance factor from isotype controls | Inferred |
| $\eta_{bp}$, $\Lambda_p$ | Per-batch offset and per-protein loading of nonspecific binding | Learned |
| $\alpha_{cp}$, $f_{cp}$, $\pi_{cp}$ | Decoder outputs from $z_c$ and batch: log baseline, foreground scale ($f_{cp} \ge 1.3$ via locked `fore_scale_min_margin=0.3`), background mixing weight | Learned |
| $m_p$ | Target indicator ($1$ target antibody, $0$ isotype control) | `isotype_names` |
| $e_{bp}$ | Per-batch capture efficiency of protein $p$ | Learned |
| $\theta_p$ | Negative Binomial inverse dispersion | Learned |

## Generative process

```{figure} _static/plate_ambient-isotype.svg
:alt: Plate diagram of the ambient_isotype protein model showing latent variables, learned parameters, deterministic components A, N, pi, S, observed count y, and inference encoders below.
:width: 100%

Plate diagram of the `ambient_isotype` generative model for count $y_{cp}$ (cell $c$, protein $p$, batch/lane/sample $b/s$) and its three variational encoders below.
```

For each cell $c$ in batch/lane $b$ and protein $p$, the generative process consists of four steps:

1. **Draw per-cell technical latents.** Whenever `AmbientProfile.droplet_counts` is available, $\mu^{\text{emp}}_{b(c)}$ is automatically anchored to the log mean empty-droplet ADT UMI count for the cell's batch or sample/lane (falling back to $0$ when omitted):

$$
\log c_c \sim \mathcal{N}(\mu^{\text{emp}}_{b(c)},\, 2^2), \qquad h_c \sim \mathcal{N}(0,\, I)
$$

2. **Construct the three mean components.** In the generative likelihood and noise decomposition (with locked `fore_scale_min_margin=0.3`), native signal on stained targets is floored at $0.3\,(A_{cp} + N_{cp})$ to prevent flat foreground collapse, and is clamped to $S_{cp} = 0$ on isotype controls ($m_p = 0$) and on cells flagged by `unstained_key`:

$$
A_{cp} = c_c\, a_{bp}, \qquad
N_{cp} = \operatorname{softplus}\!\big(\eta_{bp} + \Lambda_p^{\top} h_c\big), \qquad
S_{cp} = m_p\, \mathbb{1}[c \notin \text{unstained}]\, \max\!\big(e^{\alpha_{cp}}\, f_{cp},\; 0.3\,(A_{cp} + N_{cp})\big)
$$

   In ambient-free counterfactual decoding (used by {meth}`~hdprovi.HDProVI.sample_counterfactual_expression`, {meth}`~hdprovi.HDProVI.differential_expression`, and {meth}`~hdprovi.HDProVI.predict_covariate_counterfactual`), droplet ambient $A_{cp}$ and nonspecific binding $N_{cp}$ are omitted, so pure native signal is $m_p\, e^{\alpha_{cp}}\, f_{cp}$ without the $0.3\,(A_{cp} + N_{cp})$ floor.

3. **Assemble the background and foreground mixture means** under shared efficiency $e_{bp}$:

$$
\mu^{\text{bg}}_{cp} = e_{bp}\,(A_{cp} + N_{cp}), \qquad
\mu^{\text{fg}}_{cp} = e_{bp}\,(A_{cp} + N_{cp} + S_{cp})
$$

4. **Sample the observed count** from a two-component Negative Binomial mixture with dispersion $\theta_p$:

$$
y_{cp} \sim \pi_{cp}\, \mathrm{NB}\!\big(\mu^{\text{bg}}_{cp},\, \theta_p\big)
 + (1 - \pi_{cp})\, \mathrm{NB}\!\big(\mu^{\text{fg}}_{cp},\, \theta_p\big)
$$

### Structural consequences

- **Isotype controls and `unstained_key` cells are strictly background:** Because $S_{cp} = 0$, $\mu^{\text{fg}}_{cp} = \mu^{\text{bg}}_{cp}$. For isotypes, $\pi_{cp}$ drops out of the likelihood; for `unstained_key` cells, the background-mixing regularization penalty is skipped and `foreground_probability` and target `positive_probability` are clamped to `0`.
- **Additive background subtraction:** Native signal $S_{cp}$ represents strictly the excess above $A_{cp} + N_{cp}$ rather than retaining background multiplicatively.
- **Bounded foreground separation:** Locked `fore_scale_min_margin=0.3` guarantees $f_{cp} \ge 1.3$ and $S_{cp} \ge 0.3\,(A_{cp} + N_{cp})$ during training and decomposition, preventing foreground/background collapse.

## Inference

Two lightweight nuisance encoders sit alongside HDProVI's hierarchical cell-state encoder `qu` (which trains with 15% modality dropout and partial-panel mask $M_{s(c),p}$):

- **Ambient burden encoder:** Takes $\log(1 + y_{cp})$ across measured proteins together with $\log(1 + \textstyle\sum_p y_{cp})$ to infer $q(\log c_c \mid y_c)$.
- **Isotype nuisance encoder:** Takes $\log(1 + y_{c,\text{iso}})$ for isotype controls together with $\log(1 + \textstyle\sum_p y_{cp})$ to infer $q(h_c \mid y_{c,\text{iso}}, \log(1 + \textstyle\sum_p y_{cp}))$.

Training maximizes the HDProVI evidence lower bound (ELBO). Relative to `"totalvi"` mode, the loss adds $\mathrm{KL}\big(q(\log c)\,\|\,\mathcal{N}(\mu^{\text{emp}}_{b(c)}, 2^2)\big)$ and $\mathrm{KL}\big(q(h)\,\|\,\mathcal{N}(0, I)\big)$ while dropping totalVI's empirical background prior. Additional regularization details:

- **Nuisance dimension (`n_nuisance=1`):** Setting `n_nuisance > 1` enables locked orthogonality regularization (`nuisance_ortho_reg=1e-2`) across normalized nuisance loadings.
- **Zero-sum cross-batch efficiency prior:** $\text{mean}_b \log e_{bp} = 0$ fixes $e_{0p} = 1$ on single-batch cohorts while leaving cross-batch titration ratios free; per-batch log-efficiency deviations ($\sigma_w = 0.5$) are scaled by $1 / N_{b(c),p}$ (or $1 / N_{b(c)}$) and protein-mean hyperpriors by $1 / N$ so global prior strength remains $O(1)$ across cohort sizes.
- **Background-mixing penalty:** A $10^{-3}$ penalty nudges mixing logits gently toward background, matching totalVI.

## Tasks

### Noise decomposition and `native_posterior`

Calling {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` (walked through in [PBMC cohort showcase](guides/pbmc_showcase.md) and summarized in [Reading the outputs](guides/outputs.md)) returns every efficiency-scaled component per cell and protein:

$$
\text{native} = e_{bp}\,(1 - \pi_{cp})\, S_{cp}, \qquad
\text{ambient} = e_{bp}\, A_{cp}, \qquad
\text{nonspecific} = e_{bp}\, N_{cp}
$$

- **`observed`:** The fitted total expected count ($\text{native} + \text{ambient} + \text{nonspecific}$), not the raw measured count.
- **`foreground_probability`:** Prior foreground weight $1 - \pi_{cp}$ from the decoder before conditioning on $y_{cp}$.
- **`positive_probability`:** Robust Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$ computed in log space with a locked symmetric 1% heavy-tailed outlier NB mixture (`outlier_bg_prob=0.01`, mean $\max(\mu^{\text{fg}}_{cp}, 50)$, dispersion $0.5$) shared across both background and foreground so antibody aggregates on negative cells revert to their low prior without tail inversion on bright expressers. Use {meth}`~hdprovi.HDProVI.gate_proteins` (`threshold=0.5`, optionally with `min_native_counts` / `min_fold_over_background`) for discrete calls.
- **`native_posterior`:** Conjugate Gamma-Poisson foreground posterior expectation conditioned on $y_{cp}$ and weighted by `positive_probability`:

$$
\text{native\_posterior}_{cp}
= P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)\,
  \frac{S_{cp}}{A_{cp} + N_{cp} + S_{cp}}\,
  \frac{\theta_p + y_{cp}}{\theta_p / \mu^{\text{fg}}_{cp} + 1}
$$

  Conditioning on observed counts preserves sharp within-lineage dynamic range while collapsing background cells toward zero.

Isotype columns are omitted by default (`drop_isotypes=True`) and are `NaN` in `get_protein_foreground_probability()`. Unmeasured donor–protein entries stay `NaN` unless `impute_unmeasured=True`.

### Uncertainty intervals and control calibration

{func}`~hdprovi.protein_native_intervals` computes per-cell quantiles of each protein's native signal across pooled training seeds (single-fit quantiles are also available via `get_protein_noise_decomposition(..., quantiles=(0.025, 0.5, 0.975))`):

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

- **`estimand="count"` (default):** Each draw samples foreground with probability `positive_probability` (else `0`) and splits $y_{cp}$ using the exact shared-dispersion $\text{BetaBinomial}(y_{cp},\, \theta_p s_{cp},\, \theta_p (1 - s_{cp}))$, guaranteeing every draw stays in $[0, y_{cp}]$ and compatible with integer-offset calibration.
- **`estimand="rate"`:** Returns continuous underlying native-rate intervals $p \cdot \text{Gamma}(\theta_p + y_{cp},\, \theta_p / \mu_{\text{fg}} + 1)$ with $p \sim \text{Beta}(\theta_p s_{cp},\, \theta_p (1 - s_{cp}))$ (incompatible with integer-offset calibration).

Follow three practical rules when constructing and calibrating native-count intervals:

- **Pool multiple seeds with `n_draws=100`:** Single-fit variational intervals under-cover true native counts; pool draws across multiple independent training seeds (inspect `between_seed_share` for seed disagreement) and keep `n_draws=100` per seed so 95% interval tails remain stable.
- **Calibrate per protein on held-out negative controls:** Pass `per_protein=True` (default `max_offset=None`) and `observed_counts` to {func}`~hdprovi.calibrate_protein_intervals` using held-out unstained cells or a boolean `cells x proteins` absent-marker mask so abundant ubiquitous markers (such as CD18 and HLA-ABC) achieve target coverage without inflating widths on already-calibrated markers while preserving `upper <= y`.
- **Do not calibrate on held-out isotypes:** Isotype controls can achieve full coverage even while abundant biological proteins in the same cells remain under-covered.

## Known limits

Review these structural limits before drawing conclusions from negative controls or long training runs:

- **In-sample vs. unseen cell populations:** Background removal is stronger when representative populations are seen during training than on completely unseen populations (where residual counts concentrate on abundant ubiquitous markers such as CD18 and HLA-ABC). Include representative populations during training or register known unstained controls via `unstained_key`.
- **Native vs. nonspecific identifiability:** Where the data cannot separate $S$ from $N$ (or during overly long fits where native signal absorbs ambient), native and nonspecific parts are not uniquely identified; always inspect `model.run_diagnostics()` and `model.get_decontamination_diff()`.
- **Missing `droplet_counts`:** Hand-constructed `AmbientProfile` objects without `droplet_counts` fall back to a $\mathcal{N}(0, 2^2)$ log-burden prior instead of empirical empty-droplet centering.
- **Donors without isotype controls in multi-cohort panels:** Target-only donors fall back to the batch-level nonspecific baseline `softplus(nuisance_eta)` ($h = 0$) rather than hard-zeroing nonspecific binding (RNA-only donors remain `0`); inspect `model.sample_noise_modes_` to verify resolved per-sample modes.

## Next steps

- **[PBMC cohort showcase](guides/pbmc_showcase.md):** See `ambient_isotype` denoising, coexpression marginals, and diagnostics on real human PBMCs.
- **[Reading the outputs](guides/outputs.md):** Look up units, shapes, and diagnostic flags for every protein output.
- **[Scope and limits](scope.md):** Review modeling assumptions and where alternative tools fit better.
