# Hyperparameter tuning

## When to use

Use {func}`~hdprovi.run_autotune` to search latent dimensions, learning rates, or regularization weights with Ray Tune while forwarding `protein_noise_model`, `ambient_profile`, `rna_ambient_profile`, `isotype_names`, and `measured_proteins_by_sample` cleanly to every worker (for both `AnnData` and `MuData`).

## Run a Ray Tune search

Install the optional `autotune` extra first ([installation](../installation.md); includes `muon` for `MuData` support). On a shared machine or HPC node, always initialize Ray with an explicit CPU cap and pass `ignore_reinit_error=True` so Ray does not claim every CPU on the node:

```python
import ray
from ray import tune
from hdprovi import HDProVI, run_autotune

HDProVI.setup_anndata(
    adata,
    layer="counts",
    protein_expression_obsm_key="protein",
    sample_key="donor",
    batch_key="batch",
)

ray.init(num_cpus=4, ignore_reinit_error=True, include_dashboard=False)
try:
    experiment = run_autotune(
        adata,
        metrics="elbo_validation",
        mode="min",
        search_space={
            "model_params": {
                "sample_key": "donor",
                "n_latent": tune.choice([16, 30]),
                "n_latent_u": tune.choice([8, 10]),
            },
            "train_params": {
                "max_epochs": 150,
                "batch_size": 128,
            },
        },
        num_samples=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        rna_ambient_profile=rna_ambient,  # optional, for ambient RNA removal
        isotype_names=isotype_names,
        measured_proteins_by_sample=measured_by_donor,  # optional, for partial-panel cohorts
        resources={"cpu": 2, "gpu": 0},
        ignore_reinit_error=True,
    )
finally:
    ray.shutdown()
```

## Notes

- **Collapse monitoring**: Whenever the primary metric targets the validation or training stage (either suffix form such as `"elbo_validation"` or prefix form such as `"validation_loss"`), `run_autotune()` automatically appends `residual_active_units_<stage>` and `residual_share_<stage>` to track whether the donor residual `eps` collapsed across hyperparameter trials.
- **Safe ASHA `grace_period` / `max_t` handling**: Under the default `scheduler="asha"`, if `scheduler_kwargs` omits `grace_period`, `run_autotune()` automatically injects safe `grace_period` and `max_t` defaults aligned to the KL warm-up length (emitting a warning) so trials are not pruned while `kl_weight < 1.0`. Pass explicit `scheduler_kwargs` or `scheduler="fifo"` to override; explicit `grace_period < kl_warmup` or `grace_period >= max_t` emits a warning.
- **`rna_ambient_profile`**: Pass `rna_ambient_profile=...` (from {func}`~hdprovi.estimate_rna_ambient` or {func}`~hdprovi.estimate_rna_ambient_per_sample`) to forward the RNA ambient mixture prior to every Ray worker identically to `ambient_profile`.
- **`MuData` support**: `run_autotune` accepts a `MuData` registered with `HDProVI.setup_mudata()` identically to `AnnData` (`scvi.autotune` requires `muon`, which is bundled in the `hdprovi[autotune]` extra).
