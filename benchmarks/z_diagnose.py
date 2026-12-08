"""Why does z separate donors far more than totalVI with the run as batch key?

Purpose: test three causes on Mule, mostly on saved fits.
Run:     sbatch benchmarks/z_diagnose.sbatch saved     (saved HDProVI fits)
         sbatch --array=0-4 benchmarks/z_diagnose.sbatch mrvi  (upstream MrVI, RNA only)
Inputs:  Mule h5ad of frozen.yaml
         <work>/fits/{totalvi_pkg,totalvi_searched,totalvi_scvitools}/mule/s<seed>/
Outputs: <work>/z_mixing/diagnose_saved.tsv          one row per arm, seed, lineage, quantity
         <work>/z_mixing/diagnose_mrvi_s<seed>.tsv   the same for upstream MrVI u and z

Causes and predictions, written before the first run:
  size       the shift is large beside the spread of cells of one donor.
             Predicts: shift/spread far higher in z than in totalVI (run key), and
             mixing rises smoothly as the shift is scaled down (alpha).
  subspace   z has 30 dimensions, fc(u) spans 10. A shift in the other 20 moves a
             donor where no cell varies. Predicts: fc(u) + shift outside the span
             separates donors; fc(u) + shift inside the span mixes much better; and
             n_latent=10 (arm totalvi_searched, which also has kl_z_weight 0.1)
             separates less.
  inherited  upstream MrVI has the same layout and prior. Predicts: MrVI z mixes
             about as little as ours.
Mixing is metrics.capture_mixing_within_donor (other donor, same run and lineage).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
OUT = WORK / "z_mixing"
DATA = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
SEEDS = [20261107, 20261108, 20261109, 20261110, 20261111]
LINEAGES = ["CD4 T", "CD8 T", "B", "NK", "classical mono"]
ARMS = ["totalvi_pkg", "totalvi_searched"]  # 30- and 10-dimensional z
ALPHAS = [0.25, 0.5, 0.75]  # share of the shift kept; 0 and 1 are z_base and z


def score(latents: dict, shifts: dict, adata, arm: str, seed: int) -> list[dict]:
    """Mixing per latent and lineage, and the size of donor differences."""
    import metrics as m

    obs = adata.obs
    donor = obs["sample"].astype(str).to_numpy()
    lineage = obs["celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other").to_numpy()
    run = obs["batch"].astype(str).to_numpy()
    rows = []
    for group in LINEAGES:
        use = (donor != "unstained") & (lineage == group)
        key = pd.MultiIndex.from_arrays([run[use], donor[use]])
        for name, latent in latents.items():
            x = np.asarray(latent[use], dtype=np.float64)
            v = m.capture_mixing_within_donor(x, run[use], donor[use], lineage[use])
            rows.append({"quantity": "mixing", "latent": name, "lineage": group, "value": v})
            # donor centroids around their run centroid, over cells around their donor
            frame = pd.DataFrame(x)
            centroid = frame.groupby([key.get_level_values(0), key.get_level_values(1)]).transform("mean")
            run_centroid = frame.groupby(run[use]).transform("mean")
            shift = ((centroid - run_centroid) ** 2).sum(axis=1).mean()
            spread = ((frame - centroid) ** 2).sum(axis=1).mean()
            rows.append(
                {"quantity": "shift_over_spread", "latent": name, "lineage": group, "value": np.sqrt(shift / spread)}
            )
        for name, (inside, outside) in shifts.items():
            share = (outside[use] ** 2).sum() / ((inside[use] ** 2).sum() + (outside[use] ** 2).sum())
            rows.append({"quantity": "shift_share_outside_span", "latent": name, "lineage": group, "value": share})
    return [{"arm": arm, "seed": seed} | row for row in rows]


def saved() -> None:
    """Decompose z of the saved fits."""
    import anndata as ad

    import hdprovi

    adata = ad.read_h5ad(DATA)
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            fit = WORK / "fits" / arm / "mule" / f"s{seed}"
            model = hdprovi.HDProVI.load(str(fit / "model"), adata=adata.copy())
            u = model.get_latent_representation(give_z=False)
            z = model.get_latent_representation(give_z=True)
            fc = model.module.qz.fc  # None when u and z have the same size: z_base = u
            weight = np.eye(u.shape[1]) if fc is None else fc.weight.detach().cpu().numpy()
            base = u if fc is None else u @ weight.T + fc.bias.detach().cpu().numpy()
            eps = z - base
            basis = np.linalg.qr(weight)[0]  # orthonormal columns spanning fc(u)
            inside = eps @ basis @ basis.T
            latents = {"z": z, "z_base": base, "shift inside span": base + inside}
            latents["shift outside span"] = base + (eps - inside)
            latents |= {f"alpha {a}": base + a * eps for a in ALPHAS}
            rows += score(latents, {"z": (inside, eps - inside)}, adata, arm, seed)
    for seed in SEEDS:
        run_key = pd.read_parquet(WORK / "fits/totalvi_scvitools/mule" / f"s{seed}" / "latent_u.parquet")
        latents = {"totalVI, run key": run_key.loc[adata.obs_names].to_numpy()}
        rows += score(latents, {}, adata, "totalvi_scvitools", seed)
    pd.DataFrame(rows).to_csv(OUT / "diagnose_saved.tsv", sep="\t", index=False)


def mrvi(seed: int) -> None:
    """Fit upstream MrVI (RNA only) at its defaults and score u and z."""
    import anndata as ad
    import scvi

    adata = ad.read_h5ad(DATA)
    scvi.settings.seed = seed
    fit = adata.copy()
    scvi.external.MRVI.setup_anndata(fit, sample_key="sample", batch_key="batch")
    model = scvi.external.MRVI(fit)
    model.train()
    latents = {f"MrVI {name}": model.get_latent_representation(give_z=z) for name, z in (("u", False), ("z", True))}
    pd.DataFrame(score(latents, {}, adata, "mrvi", seed)).to_csv(
        OUT / f"diagnose_mrvi_s{seed}.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    saved() if sys.argv[1] == "saved" else mrvi(int(sys.argv[2]))
