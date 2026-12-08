"""Equal-budget settings search on tuning-only simulation data.

Purpose: give each of the five noise families the same ten extra settings, scored
    on two simulation data sets that score nothing else, and keep the best
    feasible one per family as its "searched" base. Ledger: tusoskill state.
Run:     .venv/bin/python benchmarks/search.py data     (PYTHONPATH=<db18ad6 clone>/src)
         .venv/bin/python benchmarks/search.py round1   writes configs and a job list
         sbatch ... benchmarks/tune_array.sbatch <list>
         .venv/bin/python benchmarks/search.py score    (CPU job)
         .venv/bin/python benchmarks/search.py round2   derived from the round 1 scores
         .venv/bin/python benchmarks/search.py select   writes benchmarks/searched.json
Inputs:  benchmarks/frozen.yaml (search block), <work>/tune/<arm>/<data>/s<seed>/
Outputs: <work>/data/sim_tune_*/, <work>/tuso/{configs.json,scores.tsv,list_*.txt},
         benchmarks/searched.json, benchmarks/search_scores.tsv
"""

import json
import pickle
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import anndata as ad
import metrics as m
import numpy as np
import pandas as pd
import yaml

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1] / "mrtotalvi_bench/bench_default_20261208"
TUSO = WORK / "tuso"
FROZEN = yaml.safe_load((HERE / "frozen.yaml").read_text())
SEARCH = FROZEN["search"]
MARGIN = FROZEN["comparison"]["margin"]
STATE = Path.home() / ".claude/skills/tusoskill/scripts/biomni_method_state.py"
DATASETS = [f"sim_tune_{name}_s{spec['data_seed']}" for name, spec in SEARCH["tuning_data"].items()]
SEED = SEARCH["training_seed"]
FAMILIES = list(FROZEN["noise_arms"])
REFERENCE = "totalvi_t00"
LATENT = ["scib_batch", "scib_bio", "mixing"]
DENOISE = ["removal", "positive_score"]


def load_configs() -> dict:
    """Arm -> {"factors": [...], "init": {...}, "train": {...}}."""
    path = TUSO / "configs.json"
    return json.loads(path.read_text()) if path.exists() else {}


def config_of(factors: list) -> dict:
    """Merge named factors, later ones overriding, into model and train arguments."""
    init, train = {}, {}
    for name in factors:
        init |= SEARCH["factors"][name].get("init", {})
        train |= SEARCH["factors"][name].get("train", {})
    return {"factors": factors, "init": init, "train": train}


def write_round(configs: dict, new: list, name: str) -> None:
    """Save all configs and the job list of the new arms (one fit per line)."""
    TUSO.mkdir(parents=True, exist_ok=True)
    (TUSO / "configs.json").write_text(json.dumps(configs, indent=1))
    lines = [f"{arm} {data} {SEED}" for arm in new for data in DATASETS]
    (TUSO / f"list_{name}.txt").write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} fits -> {TUSO / f'list_{name}.txt'}")


def make_data() -> None:
    """Simulate the two tuning data sets, as make_sim_data.py does for the scored ones."""
    from simulate import simulate_citeseq_v3

    from hdprovi.preprocessing import estimate_adt_ambient

    sim = FROZEN["data"]["sim"]
    for name, spec in SEARCH["tuning_data"].items():
        out = WORK / "data" / f"sim_tune_{name}_s{spec['data_seed']}"
        out.mkdir(parents=True)
        adata, truth, empties = simulate_citeseq_v3(seed=spec["data_seed"], **sim["kwargs"], **sim["scenarios"][name])
        adata.obs["sample"] = adata.obs["donor"]
        ambient = estimate_adt_ambient(
            empties["raw_counts"],
            empties["raw_barcodes"],
            adata.obs_names,
            empties["feature_names"],
            empties["adt_features"],
        )
        adata.write_h5ad(out / "adata.h5ad")
        (out / "truth.pkl").write_bytes(pickle.dumps(truth))
        (out / "empties.pkl").write_bytes(pickle.dumps(empties))
        (out / "ambient_pooled.pkl").write_bytes(pickle.dumps(ambient))
        print(out.name, adata.shape)


def round1() -> None:
    """t00 = package defaults, t01-t05 = one factor each, for every family."""
    configs = {}
    for family in FAMILIES:
        configs[f"{family}_t00"] = config_of([])
        for i, factor in enumerate(SEARCH["round1"], start=1):
            configs[f"{family}_t{i:02d}"] = config_of([factor])
    write_round(configs, list(configs), "round1")


def score_dataset(data: str, arms: list) -> pd.DataFrame:
    """Metrics of the finished tuning fits of one data set, one row per arm."""
    from score import read_fit_matrix, scib_rows, unintegrated_pca

    folder = WORK / "data" / data
    adata = ad.read_h5ad(folder / "adata.h5ad")
    truth = pd.read_pickle(folder / "truth.pkl")
    raw = adata.obsm["protein"]
    proteins = [p for p in raw.columns if p not in m.ISOTYPES["sim"]]
    native_truth = truth["native"].loc[adata.obs_names, proteins]
    sub = unintegrated_pca(adata, adata.obs_names)
    sub.obs["cell_type"] = sub.obs["cell_type"].astype(str)
    donor, batch, label = (sub.obs[k].astype(str).to_numpy() for k in ("donor", "batch", "cell_type"))
    rows = {}
    for arm in arms:
        fit = WORK / "tune" / arm / data / f"s{SEED}"
        info = json.loads((fit / "fit_info.json").read_text())
        native = read_fit_matrix(fit / "native.parquet", adata.obs_names, proteins)
        u = read_fit_matrix(fit / "latent_u.parquet", adata.obs_names).to_numpy()
        sub.obsm[arm] = u
        rows[arm] = {
            "removal": m.removal(raw, native, native_truth == 0),
            "positive_score": m.detection_rate(native, native_truth > 0),
            "n_dead": len(m.dead_proteins(native.drop(columns=truth["absent_targets"]), m.ISOTYPES["sim"])),
            "z_donor_slope": info["z_donor_slope"],
            "mixing": min(m.capture_mixing_within_donor(u, donor, batch, label), 1.0),
            "minutes": info["minutes"],
        }
    scib = scib_rows(sub, arms, "batch", "cell_type", bio=True, batch=True)
    for arm in arms:
        rows[arm]["scib_batch"] = scib.loc[arm, "Batch correction"]
        rows[arm]["scib_bio"] = scib.loc[arm, "Bio conservation"]
    return pd.DataFrame(rows).T.rename_axis("arm").reset_index().assign(dataset=data)


def planted_rmse(arm: str, data: str) -> float:
    """native_log1p_rmse of one tuning fit, over the non-isotype proteins."""
    truth = pd.read_pickle(WORK / "data" / data / "truth.pkl")["native"]
    native = pd.read_parquet(WORK / "tune" / arm / data / f"s{SEED}" / "native.parquet")
    return m.native_log1p_rmse(native.drop(columns=m.ISOTYPES["sim"], errors="ignore"), truth)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per arm: mean over the tuning sets, feasibility and the objective."""
    complete = scores.groupby("arm")["dataset"].nunique() == len(DATASETS)
    scores = scores[scores["arm"].isin(complete.index[complete])]
    mean = scores.groupby("arm").mean(numeric_only=True)
    mean["rmse"] = [np.mean([planted_rmse(arm, data) for data in DATASETS]) for arm in mean.index]
    ref = mean.loc[REFERENCE]
    guards = scores.groupby("arm").agg(n_dead=("n_dead", "max"), slope=("z_donor_slope", "min"))
    feasible = (guards["n_dead"] == 0) & (guards["slope"] >= 0.3)
    for metric in LATENT + DENOISE:
        feasible &= mean[metric] >= ref[metric] - MARGIN[metric]
    objective = mean[DENOISE].mean(axis=1)
    # Removal and Positive Score saturate on the simulation, so equal objectives
    # (3 decimals) are ordered by the error against the planted native rate.
    return mean.assign(feasible=feasible, objective=objective, key=objective.round(3) - mean["rmse"] / 1e4)


def score() -> None:
    """Score every unscored finished fit and add complete arms to the tusoskill ledger."""
    configs = load_configs()
    table = TUSO / "scores.tsv"
    done = pd.read_csv(table, sep="\t") if table.exists() else pd.DataFrame(columns=["arm", "dataset"])
    seen = set(zip(done["arm"], done["dataset"], strict=True))
    new = []
    for data in DATASETS:
        arms = [
            a
            for a in configs
            if (a, data) not in seen and (WORK / "tune" / a / data / f"s{SEED}" / "fit_info.json").exists()
        ]
        if arms:
            new.append(score_dataset(data, arms))
    if not new:
        print("nothing new to score")
        return
    scores = pd.concat([done, *new], ignore_index=True) if len(done) else pd.concat(new, ignore_index=True)
    scores.to_csv(table, sep="\t", index=False)
    summary = summarise(scores)
    logged = TUSO / "logged.txt"
    already = set(logged.read_text().split()) if logged.exists() else set()
    for arm, row in summary.iterrows():
        if arm in already:
            continue
        # t00 rows are the family baselines, not search iterations.
        substantive = not arm.endswith("_t00")
        family = arm.rsplit("_", 1)[0]
        command = [
            sys.executable,
            str(STATE),
            "add-experiment",
            "--root",
            str(TUSO),
            "--candidate-id",
            arm,
            "--intervention",
            "settings" if substantive else "baseline",
            "--method-family",
            family,
            "--decision",
            "archive",
            "--score",
            f"{row['objective']:.5f}",
            "--summary",
            f"factors={configs[arm]['factors']} feasible={bool(row['feasible'])}",
            "--metric-analysis",
            " ".join(f"{k}={row[k]:.3f}" for k in LATENT + DENOISE),
        ]
        if not substantive:
            command.append("--non-substantive")
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        already.add(arm)
    logged.write_text("\n".join(sorted(already)))
    print(summary[["objective", "rmse", "feasible"] + LATENT + DENOISE].round(3).to_string())


def round2() -> None:
    """Five combinations per family of its best three round-1 factors, by a fixed rule."""
    configs = load_configs()
    summary = summarise(pd.read_csv(TUSO / "scores.tsv", sep="\t"))
    new = []
    for family in FAMILIES:
        arms = [f"{family}_t{i:02d}" for i in range(1, len(SEARCH["round1"]) + 1)]
        ranked = summary.loc[arms].sort_values(["feasible", "key"], ascending=False)
        factors = [configs[a]["factors"][0] for a in ranked.index]
        wanted = [list(c) for c in combinations(factors[:3], 2)]
        wanted += [factors[:3], [factors[0], factors[3]]]
        wanted += [[factors[0], extra] for extra in SEARCH["fallback"]]
        tried = [config_of([]), *(configs[a] for a in arms)]
        seen = [(c["init"], c["train"]) for c in tried]
        picked = []
        for names in wanted:
            c = config_of(names)
            if (c["init"], c["train"]) not in seen and len(picked) < 5:
                picked.append(c)
                seen.append((c["init"], c["train"]))
        for i, c in enumerate(picked, start=len(arms) + 1):
            configs[f"{family}_t{i:02d}"] = c
            new.append(f"{family}_t{i:02d}")
    write_round(configs, new, "round2")


def select() -> None:
    """Best feasible searched setting per family; a family without one gets none."""
    configs = load_configs()
    scores = pd.read_csv(TUSO / "scores.tsv", sep="\t")
    summary = summarise(scores)
    chosen = {}
    for family in FAMILIES:
        mine = summary[summary.index.str.startswith(f"{family}_t") & ~summary.index.str.endswith("_t00")]
        mine = mine[mine["feasible"]]
        if mine.empty:
            continue
        best = mine["key"].idxmax()
        chosen[family] = {"arm": best, **configs[best], "objective": round(float(mine.loc[best, "objective"]), 5)}
    (HERE / "searched.json").write_text(json.dumps(chosen, indent=1) + "\n")
    scores.assign(feasible=scores["arm"].map(summary["feasible"])).to_csv(
        HERE / "search_scores.tsv", sep="\t", index=False
    )
    n = int(np.sum([not a.endswith("_t00") for a in summary.index]))
    print(f"{n} searched settings scored")
    print(json.dumps(chosen, indent=1))


if __name__ == "__main__":
    {"data": make_data, "round1": round1, "score": score, "round2": round2, "select": select}[sys.argv[1]]()
