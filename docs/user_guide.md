# Quickstart

HDProVI models CITE-seq RNA and protein counts together with a sample-aware latent space. It combines the totalVI likelihood {cite:p}`Gayoso_2021` with the two-level latent space of MrVI {cite:p}`Boyeau_2025`.

- `u` is the cell state. Use it for maps, clustering and integration.
- `z = z_base(u) + eps(u, sample)` adds a sample-specific residual. Use it for questions about donors.

```{figure} _static/architecture.svg
:alt: Schematic of the HDProVI architecture, from counts and sample label through u and z to the RNA and protein likelihoods.
:width: 100%

The encoder reads RNA counts, protein counts and the sample label and gives `u`. An attention block over `u` and a learned sample embedding gives the residual `eps`. The totalVI decoder reads `z`, batch and library size. The box under Protein is the default `ambient_isotype` protein model. It needs an ambient profile and isotype names; without both the protein model is the totalVI mixture.
```

## Install

```bash
pip install hdprovi
```

HDProVI needs Python 3.12 or newer and scvi-tools 1.5.2. See [installation](installation.md) for uv and GPU setups.

## Fit a model

Register the sample and batch columns, then fit. RNA and protein inputs must be raw, non-negative, integer-like counts.

```python
from hdprovi import HDProVI

HDProVI.setup_anndata(
    adata,
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)
model = HDProVI(adata, sample_key="donor", protein_noise_model="totalvi")  # no empty droplets or isotype controls
model.train()

u = model.get_latent_representation()  # cell state, for maps and clustering
z = model.get_latent_representation(give_z=True)  # donor-aware
```

`z` separates donors far more than totalVI does, as upstream MrVI does, also in cell types with no donor effect. Do not read a distance in `z` as a donor difference by itself.

This fit has no ambient profile or isotype names, so the protein model is the totalVI mixture and a warning says so. The next section shows the default `ambient_isotype` path.

## Denoise proteins: the ambient isotype default

The default `protein_noise_model="ambient_isotype"` needs two things: an ambient profile from the empty droplets and the names of the isotype controls. Without both the constructor raises `ValueError`; pass `protein_noise_model="totalvi"` to fit without them.

```python
from hdprovi.preprocessing import estimate_adt_ambient

# raw holds every unfiltered droplet with RNA and ADT features; cells are the called cells
profile = estimate_adt_ambient(
    raw.X, raw.obs_names.to_numpy(), cells.obs_names.to_numpy(), raw.var_names.tolist(), adt_features=adt_names
)
model = HDProVI(adata, sample_key="donor", ambient_profile=profile, isotype_names=isotype_names)
model.train()

native = model.get_protein_noise_decomposition()["native"]  # denoised counts, cells x proteins
```

```{figure} _static/architecture_ambient-isotype.svg
:alt: Schematic of the protein noise model with protein_noise_model="ambient_isotype": ambient, nonspecific and native parts of the protein mean.
:width: 100%

The `ambient_isotype` protein model. A burden encoder reads the protein counts and scales the ambient profile `a` into `A = c · a`. An isotype encoder gives a nonspecific term `N`. The native part `S` comes from the decoder. Isotype controls are fitted with background only.
```

`ambient_isotype` models each count as foreground plus ambient plus a nonspecific term. The ambient part comes from the empty-droplet profile. The nonspecific part is driven by the isotype controls, which are fitted with background only. [How the ambient isotype model works](ambient_isotype.md) gives the equations and a plate diagram. `docs/examples/first_fit.py` runs this end to end on one public 10x data set.

To keep the observed counts where the model is confident the signal is real, multiply them by the foreground probability:

```python
probability = model.get_protein_noise_decomposition()["foreground_probability"]
gated = probability * adata.obsm["protein"].loc[probability.index, probability.columns]
```

### What the benchmark showed

In the default-choice benchmark (`reviews/2026-12-08-default-benchmark/report.md`, ADR-0014, ADR-0016) the owner chose `"ambient_isotype"` as the default although no alternative met the frozen rule. On a held-out public data set (five seeds), `ambient_isotype` removed 0.76 of the background on negative cells, against 0.50 for `totalvi`. Positive Score was within 0.03 and scIB scores within 0.01. It zeroed no protein, but left 3.2 flat proteins per fit against 1.0, so check proteins with low counts. Against scAR it removed more background on 6 of 7 real data sets and far less on one (PDC101). The ambient models are experimental and not shown to beat dsb.

## Denoise proteins without empty droplets

Leave `ambient_profile` and `isotype_names` out. The model is then `totalvi` and a warning names what is missing. Set `protein_noise_model="totalvi"` to silence it.

With `totalvi`, `native` is the foreground excess over background and is exactly 0 for a protein whose foreground scale the fit left at 1. On one CITE-seq set it was about 0 in every cell for 6 to 11 proteins, on a second for 26 to 50 of 277, and on a third for 0 to 2. Check `native.max() < 1e-3` per protein before you read a protein as absent.

## Compare samples

```python
da = model.differential_abundance_test(sample_cov_key="condition", groupby="cell_type", density_estimator="knn")
distances = model.get_local_sample_distances(groupby="cluster", keep_cell=False)
```

### Embed the samples

`get_sample_divergence` measures how far apart two samples’ cell clouds are in `z`, and `get_sample_embedding` turns the matrix into coordinates by classical MDS (GloScope, Wang et al., Genome Biol 2024).

```python
divergence = model.get_sample_divergence(dens="KNN", k=50, min_cells=500, max_cells_per_sample=2000)
embedding = model.get_sample_embedding(divergence=divergence)
share = embedding.attrs["variance_share"]  # share of the whole configuration carried by each axis
```

Read the plot with these limits:

- **Axis shares.** Use `variance_share` on the axis labels. Two axes often carry well under half of the variance. `negative_share` is above 0 when the divergence is not a metric, as it is not.
- **Cells per sample.** The k-NN estimator uses distances to the k-th neighbour, which grow when a sample has few cells, so a small sample can look far from all the others. A sample needs more than `k` cells or it gets NaN and is left out, by name. Use `min_cells` to leave small samples out and `max_cells_per_sample` to put every sample on one footing; the `n_cells` column shows what each sample contributed.
- **Which latent.** The embedding is built on `z`, which carries each sample's own effect. Samples can sit apart because the model conditioned on them. Do not read distance as a donor difference by itself.
- **No test.** The plot is descriptive. It does not say whether groups differ. A test of group structure needs at least 8 donors per group.

`differential_expression()` raises. Aggregate raw counts per donor and condition and use a replicate-aware method such as PyDESeq2, edgeR or dreamlet.

## Not supported

Reference-query surgery (`ArchesMixin`, scArches) is not supported: `load_query_data` and `minify_adata` raise `NotImplementedError`. No streaming data module is shipped, and the package does not claim inference for samples absent from the training set.

## Calibration limits in 1.0.0

Read this section before you report an interval, a p-value or a protein readout. The first two limits come from simulations and the others from real CITE-seq data. None of the checks covers every setting.

**Posterior widths of `u` and `z` are overconfident in simulation.** In a simulation-based calibration run, 130 of 130 rank ECDFs for `u` and 379 of 390 for `z` fell outside the acceptance band, with U-shaped rank histograms. The data-generating decoder had random weights, each fit used 480 cells, and the posterior family was a mean-field Gaussian. Do not read the posterior spread of `u` or `z` as calibrated.

**The donor-level DA test is slightly conservative in one null setting.** With `density_estimator="knn"` it rejected in 0.034 of 1000 beta-binomial null data sets (8 against 8 donors, 95% interval 0.024 to 0.047) at a nominal 0.05. That is below the preregistered band of 0.037 to 0.064, so the calibration check was not met. Other group sizes and null models are not covered.

**The DA test has low power.** On one public blood data set with 200 random 8 against 8 donor splits, it found a planted change in 1, 5 and 20 of 200 splits for log2 fold changes of 0.24, 0.65 and 1.3. edgeR on per-donor counts found it in 4, 15 and 135, but called some cell type in 0.105 of the null splits against 0.035. Do not read a non-significant result as “no change”, and run a donor-level count method next to this test.

**One known-biology check of the DA test failed.** In influenza-vaccine blood (20 donors), B cells were expected to be higher in high responders. The `knn` effect was negative (-0.17, BH-adjusted p 0.64), and so was the edgeR log fold change (-0.25, BH-adjusted p 0.83). In COVID-19 blood the expected sign for pDC was met (-0.76, BH-adjusted p 0.10; edgeR -1.05, 0.04).

**The ambient protein models are experimental.** The denoising comparisons are descriptive. In every readout checked, CD19 on sorted T cells stayed 2 to 5 times above the ambient expectation. RNA-based cell labels are not ground truth for protein, so a signal on a cell with the “wrong” RNA label is not shown to be noise.
