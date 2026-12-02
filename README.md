# HDProVI

HDProVI was developed under the name MrTotalVI (package `mrtotalvi`); see the [migration notes][].

[![Tests][badge-tests]][tests]
[![Documentation][badge-docs]][documentation]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/mdmanurung/hdprovi/test.yaml?branch=main
[badge-docs]: https://app.readthedocs.org/projects/hdprovi/badge/

HDProVI (Hierarchical Denoising of Proteins via Variational Inference) models CITE-seq RNA and protein counts in a sample-aware latent space.
It combines the TOTALVI likelihood ([Gayoso et al. 2021][totalvi]) with the two-level latent space of MrVI ([Boyeau et al. 2025][mrvi]):

- `u` is the cell state, from an encoder conditioned on sample.
- `z = z_base(u) + eps(u, sample)` adds a sample-specific residual from an attention module.
- The TOTALVI decoder reads `z`, batch and library size.

It builds on [scvi-tools][] (>= 1.5.2).

## Status

1.0.0 is the first stable release. The model, training and the latent readouts are stable. The donor-level differential abundance test (`differential_abundance_test`) has a stable interface, but its type-I error was checked in one null setting only and fell just below the preregistered band (see below). The ambient protein noise models, the protein residual latent and the protein-only latent are experimental and off by default. Every other option the [changelog][] marks EXPERIMENTAL is experimental too, and its default leaves it inactive: `protein_likelihood_weight`, `get_sample_divergence(gmm_model="vve")`, `nuisance_h_input` and `learn_ambient_profile`. Their arguments and outputs can change in a later release. A benchmark paper is in preparation. Cite the software with `CITATION.cff`.

Read “Calibration limits in 1.0.0” in the user guide (`docs/user_guide.md`) before you report posterior widths, DA p-values or ambient-model denoising: the posterior widths of `u` and `z` are overconfident in simulation, and the DA test is not shown to be calibrated beyond one null setting.

## Installation

hdprovi needs Python 3.12 or newer. After the 1.0.0 release is published to PyPI, install it with:

```bash
pip install hdprovi
```

To get the development version, install from GitHub:

```bash
pip install git+https://github.com/mdmanurung/hdprovi.git
```

See [installation][] for uv and GPU setups.

## Usage

`adata` holds raw RNA counts in the `counts` layer and protein counts in `obsm["protein"]`.

```python
from hdprovi import HDProVI

HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor_timepoint",
    batch_key="batch",
)
model = HDProVI(adata, sample_key="donor_timepoint")
model.train(n_epochs_kl_warmup=40)  # set warm-up here; train() overwrites plan_kwargs values

u = model.get_latent_representation(give_z=False)  # cell state; donor information can remain in u
z = model.get_latent_representation(give_z=True)  # cell state with the sample residual
```

With empty droplets, fit the ambient protein noise model with one pooled profile. Use `protein_noise_model="ambient_isotype"` when the panel has isotype controls, and `"ambient"` when it does not:

```python
from hdprovi.preprocessing import estimate_adt_ambient

profile = estimate_adt_ambient(raw_counts, raw_barcodes, cell_barcodes, feature_names, adt_features=protein_names)
model = HDProVI(
    adata,
    sample_key="donor_timepoint",
    protein_noise_model="ambient_isotype",
    ambient_profile=profile,
    isotype_names=isotype_names,
)
model.train()
native = model.get_protein_noise_decomposition()["native"]  # denoised protein counts
```

The user guide section “Ambient protein noise: recommended setup with empty droplets” gives the evidence, the dead-protein check and the options to leave off. The ambient protein noise models are experimental in 1.0.0.

The [user guide][] covers priors, counterfactual samples and the statistical APIs.
The [API reference][] lists every method.
Users of the `mdmanurung/scvi-tools` fork should read the [migration notes][].

## Release notes and bugs

See the [changelog][]. Report bugs on the [issue tracker][].

## Citation

An HDProVI paper is not out yet. Please cite the two methods it combines:

- Gayoso A, Steier Z, Lopez R, et al. Joint probabilistic modeling of single-cell multi-omic data with totalVI. *Nature Methods* 18, 272–282 (2021). [doi:10.1038/s41592-020-01050-x][totalvi]
- Boyeau P, Hong J, Gayoso A, et al. Deep generative modeling of sample-level heterogeneity in single-cell genomics. *Nature Methods* 22, 2264–2274 (2025). [doi:10.1038/s41592-025-02808-x][mrvi]

The opt-in ambient protein noise models build on two further methods. Cite them if you use those models:

- Sheng C, Lopes R, Li G, et al. Probabilistic machine learning ensures accurate ambient denoising in droplet-based single-cell omics. *bioRxiv* (2022). [doi:10.1101/2022.01.14.476312][scar]
- Mulè MP, Martins AJ, Tsang JS. Normalizing and denoising protein expression data from droplet-based single cell profiling. *Nature Communications* 13, 2099 (2022). [doi:10.1038/s41467-022-29356-8][dsb]

## License

BSD 3-Clause. The code derives from the scvi-tools TOTALVI and MrVI implementations; see `LICENSE`.

[totalvi]: https://doi.org/10.1038/s41592-020-01050-x
[mrvi]: https://doi.org/10.1038/s41592-025-02808-x
[scar]: https://doi.org/10.1101/2022.01.14.476312
[dsb]: https://doi.org/10.1038/s41467-022-29356-8
[scvi-tools]: https://scvi-tools.org/
[issue tracker]: https://github.com/mdmanurung/hdprovi/issues
[tests]: https://github.com/mdmanurung/hdprovi/actions/workflows/test.yaml
[documentation]: https://hdprovi.readthedocs.io
[installation]: https://hdprovi.readthedocs.io/page/installation.html
[user guide]: https://hdprovi.readthedocs.io/page/user_guide.html
[migration notes]: https://hdprovi.readthedocs.io/page/migration.html
[changelog]: https://hdprovi.readthedocs.io/page/changelog.html
[api reference]: https://hdprovi.readthedocs.io/page/api.html
