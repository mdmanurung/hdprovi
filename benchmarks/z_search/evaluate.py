"""Score one z candidate of benchmarks/z_search/card.yaml.

Purpose: fit (or reuse) a candidate on Mule and a simulation, and score z and u.
Run:     evaluate.py --id c001 --init '{"z_u_prior_scale": -2}' [--train '{...}'] [--alpha 0.4]
             [--reuse c000] [--stage screening|finalists]
Inputs:  card.yaml; Mule h5ad; <work>/data/<sim>/{adata.h5ad,truth.pkl}
         <work>/fits/totalvi_pkg/mule/ (read only, the base fits)
Outputs: <work>/tuso_z/candidates/<id>/<set>_s<seed>/model/     new fits
         <work>/tuso_z/candidates/<reuse or id>/...             reused fits
         <work>/tuso_z/candidates/<id>/<stage>.tsv              one row per set, seed, quantity
         one METRIC_JSON line on stdout

--alpha keeps that share of the donor shift: z = z_base + alpha * eps (read-out only).
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import metrics as m  # noqa: E402
import scvi  # noqa: E402
from scvi import REGISTRY_KEYS  # noqa: E402

import hdprovi  # noqa: E402

# Parameters -------------------------------------------------------------------
BENCH = HERE.parents[2] / "mrtotalvi_bench"
WORK = BENCH / "bench_default_20261208"
RUN = WORK / "tuso_z/candidates"
MULE = BENCH / "bench_p3_20261201/P3.2-mule-unstained/data/dsb_plus_unstained.h5ad"
CARD = yaml.safe_load((HERE / "card.yaml").read_text())
FROZEN = yaml.safe_load((HERE.parent / "frozen.yaml").read_text())
NULL_TYPES = ["ct0", "ct3"]  # no planted donor or condition effect


def load_data(key: str) -> ad.AnnData:
    """Mule, or one simulation of the main benchmark."""
    return ad.read_h5ad(MULE if key == "mule" else WORK / "data" / key / "adata.h5ad")


def get_model(args, key: str, seed: int, adata: ad.AnnData):
    """Load the base or reused fit, else fit the candidate and save it."""
    source = args.reuse or args.id
    saved = RUN / source / f"{key}_s{seed}" / "model"
    base_fit = WORK / "fits/totalvi_pkg" / key / f"s{seed}" / "model"
    if source == "c000" and base_fit.exists():
        saved = base_fit
    if saved.exists():
        return hdprovi.HDProVI.load(str(saved), adata=adata.copy())
    if args.reuse and args.reuse != "c000":
        raise ValueError(f"no fit of {args.reuse} for {key} seed {seed}")
    scvi.settings.seed = seed
    data = adata.copy()
    hdprovi.HDProVI.setup_anndata(data, **FROZEN["setup_anndata"])
    kwargs = {"protein_noise_model": "totalvi"} | json.loads(args.init)
    model = hdprovi.HDProVI(data, sample_key="sample", **kwargs)
    model.train(**json.loads(args.train))
    model.save(saved)
    return model


def latents(model, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """U and the (possibly shrunk) z of every cell."""
    u = model.get_latent_representation(give_z=False)
    z = model.get_latent_representation(give_z=True)
    if alpha != 1.0:
        base = z_base(model, u)
        z = base + alpha * (z - base)
    return u, z


def z_base(model, u: np.ndarray) -> np.ndarray:
    """Z before the donor shift: a linear map of u, or u itself."""
    fc = model.module.qz.fc
    if fc is None:
        return u
    return u @ fc.weight.detach().cpu().numpy().T + fc.bias.detach().cpu().numpy()


def sim_slope(model, truth: dict, alpha: float) -> float:
    """fit.z_donor_slope with the same shrinking of the shift as the read-out."""
    obs = model.adata.obs
    cells = np.flatnonzero((obs["cell_type"] == truth["donor_program_cell_type"]).to_numpy())
    donors = list(truth["donor_levels"].index)
    reps = model.get_local_sample_representation(indices=cells, give_mean=True).sel(sample=donors).to_numpy()
    if alpha != 1.0:
        base = z_base(model, model.get_latent_representation(indices=cells, give_z=False))
        reps = base[:, None, :] + alpha * (reps - base[:, None, :])
    batch = model.adata_manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY)[cells]
    batch = torch.as_tensor(np.asarray(batch), dtype=torch.long, device=model.device)
    genes = [model.adata.var_names.get_loc(g) for g in truth["donor_program_genes"]]
    decoder = model.module.eval().decoder
    fitted = []
    with torch.no_grad():
        for d in range(len(donors)):
            z = torch.as_tensor(reps[:, d, :], dtype=torch.float32, device=model.device)
            px = decoder.px_decoder(z, batch)
            logits = decoder.px_scale_decoder(torch.cat([px, z], dim=-1), batch)
            fitted.append(float(decoder.px_scale_activation(logits)[:, genes].sum(dim=-1).mean()))
    share = truth["donor_program_share"].loc[obs.index[cells]]
    planted = share.groupby(obs["donor"].iloc[cells], observed=True).mean()
    effect = truth["donor_levels"][["condition"]].assign(
        planted=np.log2(planted.reindex(donors).to_numpy()), fitted=np.log2(fitted)
    )
    return float(np.mean([np.polyfit(g["planted"], g["fitted"], 1)[0] for _, g in effect.groupby("condition")]))


def mixing(x: np.ndarray, obs: pd.DataFrame, group: np.ndarray, use: np.ndarray) -> float:
    """Donor mixing inside run and cell group."""
    donor = obs["sample"].astype(str).to_numpy()[use]
    run = obs["batch"].astype(str).to_numpy()[use]
    return m.capture_mixing_within_donor(x[use], run, donor, group[use])


def main() -> None:
    """Score the candidate on its stage's sets and print one summary line."""
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True)
    p.add_argument("--init", default="{}")
    p.add_argument("--train", default="{}")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--reuse")
    p.add_argument("--log-sigma", default="0")  # zdata clone only: log SD of p(z | u, sample)
    p.add_argument("--stage", default="screening", choices=["screening", "finalists"])
    args = p.parse_args()
    os.environ["ZDATA_LOG_SIGMA"] = args.log_sigma
    stage = CARD[args.stage]
    sim_seeds = stage.get("sim_seeds", stage["mule_seeds"])
    target = CARD["primary"]["target"]
    rows = []

    # Mule ---------------------------------------------------------------------
    adata = load_data("mule")
    lineage = adata.obs["celltypist"].astype(str).map(m.RNA_GROUPS).fillna("other").to_numpy()
    stained = adata.obs["sample"].astype(str).to_numpy() != "unstained"
    for seed in stage["mule_seeds"]:
        model = get_model(args, "mule", seed, adata)
        u, z = latents(model, args.alpha)
        for group in target:
            use = stained & (lineage == group)
            for name, x in (("u_mix", u), ("z_mix", z)):
                rows.append(("mule", seed, name, group, mixing(x, adata.obs, lineage, use)))

    # Simulation ---------------------------------------------------------------
    for key in stage["sim"]:
        adata = load_data(key)
        truth = pickle.loads((WORK / "data" / key / "truth.pkl").read_bytes())
        group = adata.obs["cell_type"].astype(str).to_numpy()
        for seed in sim_seeds:
            model = get_model(args, key, seed, adata)
            u, z = latents(model, args.alpha)
            for cell_type in sorted(set(group)):
                use = group == cell_type
                for name, x in (("u_mix", u), ("z_mix", z)):
                    rows.append((key, seed, name, cell_type, mixing(x, adata.obs, group, use)))
            rows.append((key, seed, "sim_slope", "all", sim_slope(model, truth, args.alpha)))

    # Summary ------------------------------------------------------------------
    table = pd.DataFrame(rows, columns=["set", "seed", "quantity", "group", "value"])
    (RUN / args.id).mkdir(parents=True, exist_ok=True)
    table.to_csv(RUN / args.id / f"{args.stage}.tsv", sep="\t", index=False)
    mule = table[table["set"] == "mule"].groupby(["quantity", "group"])["value"].median()
    sim = table[table["set"] != "mule"]
    summary = {
        "id": args.id,
        "z_gap": float(np.mean([abs(mule["z_mix", g] - t) for g, t in target.items()])),
        "z_mix": {g: round(float(mule["z_mix", g]), 3) for g in target},
        "u_mix": {g: round(float(mule["u_mix", g]), 3) for g in target},
        "sim_slope": float(sim.loc[sim["quantity"] == "sim_slope", "value"].median()),
        "sim_null_mix": float(sim.loc[(sim["quantity"] == "z_mix") & sim["group"].isin(NULL_TYPES), "value"].mean()),
    }
    print("METRIC_JSON: " + json.dumps(summary))


if __name__ == "__main__":
    main()
