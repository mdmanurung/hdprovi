# Denoising, gating & diagnostics

## When to use

Run these checks right after training to verify that ambient soup and nonspecific binding were removed cleanly, that markers did not collapse to background, and that denoised proteins agree with cognate RNA markers.

## Noise decomposition & Bayes positivity gating

{meth}`~hdprovi.HDProVI.get_protein_noise_decomposition` splits every expected protein count into `native`, `ambient`, and `nonspecific` parts alongside the exact Bayes posterior foreground probability `positive_probability` ($P(\text{fg} \mid y, z, c, h)$). {meth}`~hdprovi.HDProVI.gate_proteins` thresholds `positive_probability` into a nullable boolean `DataFrame`.

```python
decomp = model.get_protein_noise_decomposition(mdata, n_samples=10)
native = decomp["native"]
pos_prob = decomp["positive_probability"]
calls = model.gate_proteins(mdata, threshold=0.5, n_samples=10)
```

## Executable diagnostic report

{meth}`~hdprovi.HDProVI.run_diagnostics` runs protein-collapse, ambient/isotype calibration, RNA-protein marker concordance, latent disentanglement, and donor posterior predictive checks in one call and returns a {class}`~hdprovi.diagnostics.DiagnosticReport`:

```python
from hdprovi import plot_diagnostic_report

report = model.run_diagnostics(
    mdata,
    cell_type_key="cell_type",
    marker_pairs={"P_0": "G_0", "P_3": "G_5", "P_4": "G_10"},
    n_samples=5,
)
print(report.to_markdown())
fig = plot_diagnostic_report(report, save_path="diagnostics.png")
```

```{figure} ../_static/user_guide/diagnostics.png
:alt: Diagnostic report figure showing per-protein native signal share on the left and donor posterior predictive check scatter on the right.
:width: 100%

Output of `plot_diagnostic_report(report)`. Left: native protein share across biological markers (orange highlights low-signal or ambient-dominated proteins such as a pure ambient confounder `P_2`). Right: donor-level posterior predictive check comparing predicted vs. observed protein means.
```

## Pre- vs. post-decontamination diffs

{meth}`~hdprovi.HDProVI.get_decontamination_diff` and {meth}`~hdprovi.HDProVI.add_decontamination_diff` quantify how much ADT signal was removed per feature, per cell, and per sample, splitting removed counts into ambient vs. nonspecific shares:

```python
from hdprovi import plot_decontamination_diff

diff = model.get_decontamination_diff(mdata, groupby=None, n_samples=5)
model.add_decontamination_diff(mdata, inplace=True)  # adds hdprovi_* columns to obs

fig = plot_decontamination_diff(
    diff["feature_diff"],
    diff["cell_diff"],
    sample_ids=mdata.obs["sample"].astype(str).to_numpy(),
    save_path="decontamination_diff.png",
)
```

```{figure} ../_static/user_guide/decontamination_diff.png
:alt: Pre vs. post decontamination feature sums scatter on the left and per-sample percent ADT removed boxplots on the right.
:width: 100%

Output of `plot_decontamination_diff(...)`. Left: log1p denoised native sums vs. raw ADT sums (proteins dominated by ambient soup, such as `P_2`, drop well below the diagonal while true markers stay near it). Right: distribution of per-cell percent ADT counts removed across measured donors.
```

## How to read & caveats

- **Flat or switched-off proteins**: Always check `report.switched_off_proteins` and `diff["feature_diff"]` before concluding a protein is biologically absent. Both `ambient_isotype` and `totalvi` can leave low-count proteins flat.
- **Rare-population markers**: The default `p95_fg_prob < 0.10` collapse rule is evaluated over all measured cells, so a marker restricted to a population below 5% of cells (for example, pDC markers) can be flagged even when its positive cells have foreground probability near 1. Inspect the flag message and adjust {class}`~hdprovi.diagnostics.DiagnosticThresholds` if needed.
- **Optional plotting extra**: Plotting functions import `matplotlib` lazily; install `matplotlib` or the `plots` extra ([installation](../installation.md)).
