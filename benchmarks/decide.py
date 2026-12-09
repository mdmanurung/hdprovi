"""Apply the frozen decision rule to the scores.

Purpose: join the per-data-set score tables, compare every candidate with the
    reference as benchmarks/frozen.yaml says, and write one verdict per task.
Run: .venv/bin/python benchmarks/decide.py development
     .venv/bin/python benchmarks/decide.py holdout    (after the holdout is scored)
Inputs:
    mrtotalvi_bench/bench_default_20261208/scores/<dataset>.tsv  [score.py]
    benchmarks/frozen.yaml
Outputs:
    benchmarks/results.tsv                       every score, long form
    benchmarks/verdicts/latent/verdict.json      batch and biology differences
    benchmarks/verdicts/denoise/verdict.json     removal, positive score, guards
    benchmarks/verdicts/default/verdict.json     eligibility and the chosen default
    benchmarks/verdicts/holdout/verdict.json     confirmation on the held-out set
    benchmarks/verdict_development.json          gate file that unlocks holdout scoring
"""

import json
import sys
from pathlib import Path

import metrics as m
import pandas as pd
import yaml

# Parameters -------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
SCORES = Path("/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/scores")
LATENT = ["scib_batch", "scib_bio", "mixing"]
DENOISE = ["removal", "positive_score"]
SIM = "sim"  # the four simulation data sets count as one development set
BASES = ("pkg", "tuned", "searched")  # tie order: less search first


def pool_simulation(results: pd.DataFrame) -> pd.DataFrame:
    """Return dataset x arm x seed x metric values, simulation data sets averaged.

    Mixing is capped at 1. A simulation cell needs all simulation data sets; a
    missing one gives NaN, so a partial fit cannot look complete.
    """
    values = results[["dataset", "arm", "train_seed", "metric", "value"]].copy()
    values.loc[values["metric"] == "mixing", "value"] = values["value"].clip(upper=1)
    is_sim = values["dataset"].str.startswith("sim_")
    sim = values[is_sim]
    keys = ["arm", "train_seed", "metric"]
    grouped = sim.groupby(keys)["value"]
    pooled = grouped.mean().where(grouped.count() == sim["dataset"].nunique()).reset_index()
    pooled["dataset"] = SIM
    return pd.concat([values[~is_sim], pooled], ignore_index=True)


def compare(values: pd.DataFrame, arm: str, comparator: str, frozen: dict, sets: list) -> dict:
    """Per-metric averaged paired differences of `arm` against `comparator`.

    Per seed, the difference is averaged over the data sets where the comparator
    has the metric. A data set or seed the arm lacks makes the metric incomplete.
    """
    margin = frozen["comparison"]["margin"]
    seeds = frozen["training_seeds"]
    out = {}
    for metric in LATENT + DENOISE:
        v = values[(values["metric"] == metric) & values["dataset"].isin(sets)]
        wide = v.pivot_table(index=["dataset", "train_seed"], columns="arm", values="value", dropna=False)
        if comparator not in wide or arm not in wide:
            continue
        used = sorted(wide[comparator].dropna().index.get_level_values("dataset").unique())
        if not used:
            continue
        full = pd.MultiIndex.from_product([used, seeds], names=["dataset", "train_seed"])
        wide = wide.reindex(full)
        diff = wide[arm] - wide[comparator]
        if diff.isna().any():
            out[metric] = {"status": "incomplete", "missing": int(diff.isna().sum())}
            continue
        per_seed = diff.groupby("train_seed").mean()
        mean, sd = float(per_seed.mean()), float(per_seed.std(ddof=1))
        floor = max(2 * sd, margin[metric])
        per_set = diff.groupby("dataset").mean()
        out[metric] = {
            "difference": mean,
            "sd": sd,
            "floor": floor,
            "status": "better" if mean > floor else "worse" if mean < -floor else "same",
            "per_dataset": {k: float(x) for k, x in per_set.items()},
            "veto": sorted(per_set.index[per_set < -3 * margin[metric]]),
        }
    return out


def guards(results: pd.DataFrame, arm: str, reference: str) -> dict:
    """Return the data sets or fits that break each guard; empty lists pass."""
    v = results[results["dataset"] != "holdout"]
    mine, ref = v[v["arm"] == arm], v[v["arm"] == reference]

    def mean_by_set(frame: pd.DataFrame, metric: str) -> pd.Series:
        return frame[frame["metric"] == metric].groupby("dataset")["value"].mean()

    dead = mine[(mine["metric"] == "n_dead") & (mine["value"] > 0)]
    flat = mean_by_set(mine, "n_flat") - mean_by_set(ref, "n_flat")
    auroc = mean_by_set(mine, "lineage_auroc") - mean_by_set(v[v["arm"] == "raw"], "lineage_auroc")
    slope = mine[(mine["metric"] == "z_donor_slope") & ~(mine["value"] >= 0.3)]
    return {
        "dead": sorted({f"{r.dataset}:{int(r.train_seed)}:{int(r.value)}" for r in dead.itertuples()}),
        "flat": sorted(flat.index[flat > 0]),
        "auroc": sorted(auroc.index[auroc < 0]),
        "collapse": sorted({f"{r.dataset}:{int(r.train_seed)}" for r in slope.itertuples()}),
    }


def denoise_win(comparison: dict) -> bool:
    """At least one denoising metric better and none worse or incomplete."""
    status = [comparison.get(x, {}).get("status") for x in DENOISE]
    return "better" in status and not {"worse", "incomplete", None} & set(status)


def split_arm(arm: str) -> tuple[str, str]:
    """'ambient_isotype_tuned' -> ('ambient_isotype', 'tuned')."""
    noise, base = arm.rsplit("_", 1)
    return noise, base


def choose(eligible: list, comparisons: dict, droplets: dict) -> tuple[str, list]:
    """Non-dominated eligible candidates, then droplet-free, base pkg, denoising sum."""
    metrics = [x for x in LATENT + DENOISE if all(x in comparisons[a] for a in eligible)]
    scores = pd.DataFrame({a: {x: comparisons[a][x]["difference"] for x in metrics} for a in eligible}).T
    floors = pd.Series({x: max(comparisons[a][x]["floor"] for a in eligible) for x in metrics})
    front = m.non_dominated(scores, floors)
    best = min(
        front,
        key=lambda a: (
            droplets[split_arm(a)[0]],
            BASES.index(split_arm(a)[1]),
            -sum(comparisons[a][x]["difference"] for x in DENOISE),
        ),
    )
    return best, front


def decide(results: pd.DataFrame, frozen: dict) -> dict:
    """Apply rules 1 to 3 and 5 of frozen.yaml on the development sets."""
    reference = frozen["reference"]
    sets = frozen["comparison"]["development_sets"]
    droplets = {k: v["droplets"] for k, v in frozen["noise_arms"].items()}
    candidates = [f"{n}_{b}" for n in droplets for b in BASES]
    values = pool_simulation(results[results["dataset"] != "holdout"])

    arms = {}
    comparisons = {}
    for arm in candidates:
        comparisons[arm] = compare(values, arm, reference, frozen, sets)
        broken = guards(results, arm, reference)
        reasons = [f"guard {k}: {', '.join(v)}" for k, v in broken.items() if v]
        reasons += [f"{x} {c['status']}" for x, c in comparisons[arm].items() if c["status"] in ("worse", "incomplete")]
        reasons += [f"veto on {x}: {', '.join(c['veto'])}" for x, c in comparisons[arm].items() if c.get("veto")]
        if arm != reference and not denoise_win(comparisons[arm]):
            reasons.append("no denoising win")
        if not comparisons[arm]:
            reasons.append("no scores")
        arms[arm] = {"guards": broken, "comparison": comparisons[arm], "reasons": reasons}

    free = [a for a in candidates if a != reference and not droplets[split_arm(a)[0]] and not arms[a]["reasons"]]
    comparator = choose(free, comparisons, droplets)[0] if free else reference
    eligible = list(free)
    for arm in candidates:
        if arm == reference or not droplets[split_arm(arm)[0]] or arms[arm]["reasons"]:
            continue
        if comparator != reference and not denoise_win(compare(values, arm, comparator, frozen, sets)):
            arms[arm]["reasons"].append(f"no denoising win over droplet-free {comparator}")
        else:
            eligible.append(arm)

    if eligible:
        chosen, front = choose(eligible, comparisons, droplets)
    else:
        chosen, front = reference, []
    return {
        "reference": reference,
        "droplet_free_comparator": comparator,
        "eligible": eligible,
        "non_dominated_eligible": front,
        "chosen": chosen,
        "negative_result": not eligible,
        "reference_guards": arms[reference]["guards"],
        "arms": arms,
    }


def confirm(results: pd.DataFrame, frozen: dict, chosen: str) -> dict:
    """Rule 4: the chosen candidate against the reference on the held-out set."""
    values = results[results["dataset"] == "holdout"][["dataset", "arm", "train_seed", "metric", "value"]].copy()
    values.loc[values["metric"] == "mixing", "value"] = values["value"].clip(upper=1)
    reference = frozen["reference"]
    candidates = [f"{n}_{b}" for n in frozen["noise_arms"] for b in BASES]
    table = {a: compare(values, a, reference, frozen, ["holdout"]) for a in candidates}
    if chosen == reference:
        passed = None
    else:
        c = table[chosen]
        passed = all(x["status"] not in ("worse", "incomplete") for x in c.values()) and any(
            c.get(x, {}).get("difference", 0) > 0 for x in DENOISE
        )
    final = chosen if passed in (True, None) else reference
    return {"chosen_on_development": chosen, "confirmed": passed, "final_default": final, "arms": table}


def _write(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")


def main():
    """Score table in, verdict files out."""
    stage = sys.argv[1]
    frozen = yaml.safe_load((HERE / "frozen.yaml").read_text())
    tables = sorted(SCORES.glob("*.tsv"))
    results = pd.concat([pd.read_csv(t, sep="\t") for t in tables], ignore_index=True)
    results.to_csv(HERE / "results.tsv", sep="\t", index=False)

    if stage == "development":
        out = decide(results, frozen)
        part = {
            task: {a: {x: c for x, c in v["comparison"].items() if x in names} for a, v in out["arms"].items()}
            for task, names in (("latent", LATENT), ("denoise", DENOISE))
        }
        _write(HERE / "verdicts/latent/verdict.json", {"run_id": frozen["run_id"], "arms": part["latent"]})
        _write(
            HERE / "verdicts/denoise/verdict.json",
            {
                "run_id": frozen["run_id"],
                "arms": part["denoise"],
                "guards": {a: v["guards"] for a, v in out["arms"].items()},
            },
        )
        summary = {k: v for k, v in out.items() if k != "arms"}
        summary["reasons"] = {a: v["reasons"] for a, v in out["arms"].items()}
        _write(HERE / "verdicts/default/verdict.json", {"run_id": frozen["run_id"], **summary})
        _write(HERE / "verdict_development.json", {"run_id": frozen["run_id"], "chosen": out["chosen"]})
        print(json.dumps(summary, indent=1))
    elif stage == "holdout":
        chosen = json.loads((HERE / "verdict_development.json").read_text())["chosen"]
        out = confirm(results, frozen, chosen)
        _write(HERE / "verdicts/holdout/verdict.json", {"run_id": frozen["run_id"], **out})
        print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=1))
    else:
        raise ValueError("stage must be 'development' or 'holdout'")


if __name__ == "__main__":
    main()
