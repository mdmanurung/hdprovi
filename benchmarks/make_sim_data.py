"""make_sim_data.py

Purpose: write the four simulation data sets of benchmarks/frozen.yaml (data.sim), each with its truth, droplets and the pooled
         ambient profile that the droplet arms read.
Run:     PYTHONPATH=<mrtotalvi_pkg/db18ad6>/src <mrtotalvi .venv>/bin/python benchmarks/make_sim_data.py     (CPU, about 1 min)
         The db18ad6 clone on PYTHONPATH makes the profile pickle under the module name every fit clone can load.
Inputs:  benchmarks/frozen.yaml        scenarios, data seeds and generator arguments
         benchmarks/simulate.py        the simulator
Outputs: <work>/data/sim_<scenario>_s<seed>/
           adata.h5ad            RNA counts in X, obsm["protein"], obs sample (= donor), donor, batch, condition, cell_type
           truth.pkl             truth dict of simulate_citeseq_v3
           empties.pkl           unfiltered droplets dict of simulate_citeseq_v3
           ambient_pooled.pkl    estimate_adt_ambient on those droplets
"""

import pickle
from pathlib import Path

import yaml
from simulate import simulate_citeseq_v3

from hdprovi.preprocessing import estimate_adt_ambient

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "mrtotalvi_bench/bench_default_20261208"


def main():
    """Simulate and write the four data sets."""
    sim = yaml.safe_load((HERE / "frozen.yaml").read_text())["data"]["sim"]
    for scenario, scenario_kwargs in sim["scenarios"].items():
        for seed in sim["data_seeds"]:
            out = WORK / "data" / f"sim_{scenario}_s{seed}"
            out.mkdir(parents=True)  # a data folder is never overwritten

            # Simulate ---------------------------------------------------------
            adata, truth, empties = simulate_citeseq_v3(seed=seed, **sim["kwargs"], **scenario_kwargs)
            adata.obs["sample"] = adata.obs["donor"]

            # Ambient profile --------------------------------------------------
            ambient = estimate_adt_ambient(
                empties["raw_counts"],
                empties["raw_barcodes"],
                adata.obs_names,
                empties["feature_names"],
                empties["adt_features"],
            )

            # Write ------------------------------------------------------------
            adata.write_h5ad(out / "adata.h5ad")
            (out / "truth.pkl").write_bytes(pickle.dumps(truth))
            (out / "empties.pkl").write_bytes(pickle.dumps(empties))
            (out / "ambient_pooled.pkl").write_bytes(pickle.dumps(ambient))
            print(out.name, adata.shape, ambient.n_cell_free)


if __name__ == "__main__":
    main()
