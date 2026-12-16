# Hyperparameter tuning

## When to use

Use {func}`~hdprovi.run_autotune` to search latent dimensions, learning rates, or regularization weights with Ray Tune while forwarding `protein_noise_model`, `ambient_profile`, `isotype_names`, and `measured_proteins_by_sample` cleanly to every worker (for both `AnnData` and `MuData`).

## Run a Ray Tune search

Install the optional `autotune` extra first ([installation](../installation.md)). On a shared machine or HPC node, always initialize Ray with an explicit CPU cap and pass `ignore_reinit_error=True` so Ray does not claim every CPU on the node:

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
        metrics="validation_loss",
        mode="min",
        search_space={
            "model_params": {
                "sample_key": "donor",
                "n_latent": tune.choice([16, 30]),
                "n_latent_u": tune.choice([8, 10]),
            },
            "train_params": {
                "max_epochs": 50,
                "batch_size": 128,
            },
        },
        num_samples=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=ambient,
        isotype_names=isotype_names,
        measured_proteins_by_sample=measured_by_donor,  # optional, for partial-panel cohorts
        resources={"cpu": 2, "gpu": 0},
        ignore_reinit_error=True,
    )
finally:
    ray.shutdown()
```

## Notes

- **Collapse monitoring**: Training logs `residual_active_units` and `residual_share` per epoch so you can check whether the donor residual `eps` collapsed across hyperparameter trials.
- **`MuData` support**: `run_autotune` accepts a `MuData` registered with `HDProVI.setup_mudata()` identically to `AnnData`.
