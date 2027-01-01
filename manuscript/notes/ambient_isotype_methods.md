# Ambient-Isotype Protein Model — Mathematical Methods Archive

> **Provenance:** Archived from `docs/ambient_isotype.md` on 2027-01-01 when trimming the ReadTheDocs documentation to concise package usage guides. Preserves the complete notation table, generative equations, variational inference details, `native_posterior` derivation, and uncertainty-interval estimands for the HDProVI manuscript Methods section.

---

## Notation reference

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

---

## Generative process

For each cell $c$ in batch or lane $b$ and each protein $p$, the generative process proceeds in four steps (see `docs/_static/plate_ambient-isotype.svg`):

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

   For ambient-free counterfactual decoding (`sample_counterfactual_expression`, `differential_expression`, `predict_covariate_counterfactual`), both ambient antibody $A_{cp}$ and nonspecific binding $N_{cp}$ are omitted, giving pure native signal $m_p\, e^{\alpha_{cp}}\, f_{cp}$ without the $0.3\,(A_{cp} + N_{cp})$ lower bound.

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

---

## Variational inference and regularization

Alongside HDProVI's hierarchical cell-state encoder `qu` (trained with 15% modality dropout and partial-panel mask $M_{s(c),p}$), two nuisance encoders operate on observed protein counts:

- **Ambient burden encoder:** Takes $\log(1 + y_{cp})$ across measured proteins and $\log(1 + \textstyle\sum_p y_{cp})$ to infer $q(\log c_c \mid y_c)$.
- **Isotype nuisance encoder:** Takes $\log(1 + y_{c,\text{iso}})$ for isotype controls and $\log(1 + \textstyle\sum_p y_{cp})$ to infer $q(h_c \mid y_{c,\text{iso}}, \log(1 + \textstyle\sum_p y_{cp}))$.

Relative to `"totalvi"` mode, the ELBO adds $\mathrm{KL}\big(q(\log c)\,\|\,\mathcal{N}(\mu^{\text{emp}}_{b(c)}, 2^2)\big)$ and $\mathrm{KL}\big(q(h)\,\|\,\mathcal{N}(0, I)\big)$ in place of totalVI's empirical background prior. Three regularization terms stabilize estimation:

- **Nuisance dimension (`n_nuisance=1`):** Setting `n_nuisance > 1` activates locked orthogonality regularization (`nuisance_ortho_reg=1e-2`) across normalized nuisance loadings.
- **Zero-sum cross-batch efficiency prior:** Constraining $\text{mean}_b \log e_{bp} = 0$ fixes $e_{0p} = 1$ on single-batch cohorts while leaving cross-batch titration ratios free. Per-batch log-efficiency deviations ($\sigma_w = 0.5$) are scaled by $1 / N_{b(c),p}$ (or $1 / N_{b(c)}$) and protein-mean hyperpriors by $1 / N$, so global prior strength remains $O(1)$ across cohort sizes.
- **Background-mixing penalty:** A $10^{-3}$ penalty nudges mixing logits toward background, matching totalVI.

---

## Noise decomposition, robust Bayes positivity, and `native_posterior`

Efficiency-scaled component expectations per cell and protein:

$$
\text{native} = e_{bp}\,(1 - \pi_{cp})\, S_{cp}, \qquad
\text{ambient} = e_{bp}\, A_{cp}, \qquad
\text{nonspecific} = e_{bp}\, N_{cp}
$$

- **`positive_probability`:** Robust Bayes posterior responsibility $P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)$, computed in log space with a locked symmetric 1% heavy-tailed outlier Negative Binomial mixture (`outlier_bg_prob=0.01`, mean $\max(\mu^{\text{fg}}_{cp}, 50)$, dispersion $0.5$). Sharing this outlier component across background and foreground ensures that antibody aggregates on negative cells revert to their low prior without tail inversion on bright expressers.
- **`native_posterior`:** Conjugate Gamma-Poisson foreground posterior expectation conditioned on $y_{cp}$ and weighted by `positive_probability`:

$$
\text{native\_posterior}_{cp}
= P(\text{fg} \mid y_{cp}, z_c, c_c, h_c)\,
  \frac{S_{cp}}{A_{cp} + N_{cp} + S_{cp}}\,
  \frac{\theta_p + y_{cp}}{\theta_p / \mu^{\text{fg}}_{cp} + 1}
$$

---

## Uncertainty interval estimands

- **`estimand="count"` (default):** Each draw samples foreground membership with probability `positive_probability` (else `0`) and partitions $y_{cp}$ via the exact shared-dispersion $\text{BetaBinomial}(y_{cp},\, \theta_p s_{cp},\, \theta_p (1 - s_{cp}))$, where $s_{cp} = S_{cp} / (A_{cp} + N_{cp} + S_{cp})$. Every draw stays within $[0, y_{cp}]$ and remains compatible with integer-offset calibration (`calibrate_protein_intervals`).
- **`estimand="rate"`:** Returns continuous underlying native-rate intervals $p \cdot \text{Gamma}(\theta_p + y_{cp},\, \theta_p / \mu_{\text{fg}} + 1)$ with $p \sim \text{Beta}(\theta_p s_{cp},\, \theta_p (1 - s_{cp}))$; incompatible with integer-offset calibration.

---

## Cohort-level statistical methods notes (archived from `docs/guides/cohort_and_de.md`)

- **Differential abundance (`method="qlf_nb"`, `normalization="tmm"`):** Donor-by-cell-type quasi-likelihood negative binomial GLM with Robinson–Oshlack pooled TMM effective library sizes, empirical-Bayes quasi-dispersion moderation, and Kish effective degrees of freedom; remains calibrated under 10-fold group-correlated cell-count imbalance and major-lineage compositional shifts.
- **Counterfactual DE (`is_de_eb`):** McCarthy & Smyth (2009) `limma::treat` composite-null empirical-Bayes moderated $t$-test evaluating $H_0: |\text{LFC}| \le \delta$ (reduces to Smyth 2004 at $\delta = 0$), paired with vectorized $\delta$-consistent / Freedman–Lane donor permutations and group-blind DESeq2 median-of-ratios counterfactual RNA size-factor normalization (`normalize_size_factors="auto"` for $\delta > 0$, $\delta \ge 0.2$ for DRVI).
- **Sparsity-preserving RNA normalization (`docs/guides/rna_and_batch_correction.md`):**
  - `scran_logcounts` (Lun, Bach & Marioni 2016 pure-Python pooling deconvolution): reduces PC1 library-size confounding by `>3-fold` vs. `log1p_cp10k` on human PBMCs while remaining unbiased across asymmetric transcriptional bursts.
  - `pf_log1p_pf` (Booeshaghi et al. 2022 / `scclr`): `O(nnz)` proportional fitting $\rightarrow$ `log1p` $\rightarrow$ proportional fitting; double row-sum rescaling can distort null housekeeping fold-changes under strong expression bursts.
