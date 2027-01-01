# How the ambient-isotype model works

`protein_noise_model="ambient_isotype"` is HDProVI's default surface-protein likelihood. Using empty droplets {cite:p}`Sheng_2022` and isotype control antibodies {cite:p}`Mule_2022`, it separates each protein's expected count into three components: free-floating **ambient antibody** (`ambient`, $A$), cell-level **nonspecific binding** (`nonspecific`, $N$), and **native biological signal** (`native`, $S$). Following the two-component Negative Binomial mixture of totalVI {cite:p}`Gayoso_2021`, each observed count arises from either a background state or a foreground state under a shared per-batch capture efficiency $e$, while isotype controls and cells flagged via `unstained_key` are clamped to background ($S = 0$):

$$
\text{count} \;\sim\; \text{background}\,\big(e\,(A+N)\big) \;\text{or}\; \text{foreground}\,\big(e\,(A+N+S)\big)
$$

```{note}
`protein_noise_model="ambient_isotype"` fails closed and raises `ValueError` if `ambient_profile` or `isotype_names` is omitted. When controls are unavailable, pass `protein_noise_model="ambient"` (empty droplets only) or `protein_noise_model="totalvi"` (neither control).
```

```{figure} _static/plate_ambient-isotype.svg
:alt: Plate diagram of the ambient_isotype protein model showing latent variables, learned parameters, deterministic components A, N, pi, S, observed count y, and inference encoders below.
:width: 100%

Plate diagram of the `ambient_isotype` generative model for observed count $y_{cp}$ (cell $c$, protein $p$, batch/lane/sample $b/s$) and its three variational encoders below.
```

## Noise decomposition outputs

Calling {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` returns efficiency-scaled per-cell protein tables (see [Reading the outputs](guides/outputs.md) for shapes and units):

- **`native`:** Prior-weighted expected native count, scaling `e * S` by the decoder's prior foreground weight.
- **`native_posterior`:** Count-conditioned posterior expectation of native signal weighted by `positive_probability`. Use this readout for visualization and ranking to preserve lineage contrast while shrinking background cells toward zero.
- **`ambient`:** Efficiency-scaled free-floating ambient antibody count (`e * A`) anchored to the empty-droplet profile.
- **`nonspecific`:** Efficiency-scaled cell-level nonspecific binding count (`e * N`) anchored to isotype controls.
- **`observed`:** Fitted total expected count (`native + ambient + nonspecific`), not the raw measured count.
- **`foreground_probability`:** Decoder prior probability of the foreground state before conditioning on observed counts.
- **`positive_probability`:** Count-conditioned Bayes posterior probability of foreground membership, built to resist tail inversion from antibody aggregates. Convert probabilities to discrete boolean calls with {meth}`~hdprovi.HDProVI.gate_proteins` (`threshold=0.5`, plus optional `min_native_counts` and `min_fold_over_background`).

By default, isotype controls are omitted (`drop_isotypes=True`) and appear as `NaN` in `get_protein_foreground_probability()`. Unmeasured donor–protein entries remain `NaN` unless `impute_unmeasured=True`.

## Uncertainty intervals and control calibration

{func}`~hdprovi.protein_native_intervals` computes per-cell native-signal quantiles across pooled training seeds. For single-fit quantiles, pass `quantiles=(0.025, 0.5, 0.975)` to {meth}`~hdprovi.HDProVI.get_protein_noise_decomposition`:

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

Two `estimand` modes control what the intervals summarize:

- **`estimand="count"` (default):** Draws discrete native counts bounded between `0` and each observed count by partitioning the observed count conditionally on foreground membership; compatible with integer-offset control calibration.
- **`estimand="rate"`:** Draws continuous underlying native expression rates rather than bounded observed counts; incompatible with integer-offset calibration.

### Calibration guidelines

- **Pool seeds with `n_draws=100`:** Single-fit variational intervals under-cover true native counts. Pool draws across independent training seeds, inspect `between_seed_share` for seed disagreement, and keep `n_draws=100` per seed so 95% interval tails remain stable.
- **Calibrate `per_protein=True` on held-out negative controls:** Pass `per_protein=True` (default `max_offset=None`) and `observed_counts` to {func}`~hdprovi.calibrate_protein_intervals`, using held-out unstained cells or a `cells x proteins` boolean absent-marker mask. Per-protein calibration brings abundant ubiquitous markers to target coverage without widening already-calibrated markers while keeping upper bounds at or below observed counts.
- **Do not calibrate on held-out isotypes:** Isotype controls can reach full coverage while abundant biological proteins in the same cells remain under-covered.

## Practical limits

- **In-sample vs. unseen cell populations:** Background removal is stronger on cell populations seen during training than on unseen populations, where residual counts concentrate on abundant ubiquitous markers. Include representative populations during training or register known unstained cells via `unstained_key`.
- **Native vs. nonspecific identifiability:** When the data cannot separate native signal from nonspecific binding, or when overly long training lets native signal absorb ambient counts, these components are not uniquely identified. Audit fits with `model.run_diagnostics()` and `model.get_decontamination_diff()`.
- **Missing `droplet_counts`:** Hand-constructed `AmbientProfile` objects that omit `droplet_counts` lose empirical empty-droplet centering and fall back to a broad zero-centered prior on log ambient burden.
- **Donors without isotype controls:** In multi-cohort panels, target-only donors fall back to the batch-level nonspecific baseline rather than zero, whereas RNA-only donors remain `0`. Inspect `model.sample_noise_modes_` to verify each sample's resolved noise mode.

## Next steps

- **[PBMC cohort walkthrough](guides/pbmc_showcase.md):** Fit `ambient_isotype`, visualize denoising, and run diagnostics on a multi-donor PBMC cohort.
- **[Reading the outputs](guides/outputs.md):** Look up units, shapes, and diagnostic flags for every protein output.
- **[Scope and limits](scope.md):** Review modeling assumptions and where alternative tools fit better.
