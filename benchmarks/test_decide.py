"""Checks of the decision rule on made-up scores.

Purpose: each branch of the frozen rule gives the expected default.
Run: .venv/bin/python -m pytest -q benchmarks/test_decide.py
Inputs: benchmarks/frozen.yaml.
Outputs: none.
"""

from pathlib import Path

import decide as d
import numpy as np
import pandas as pd
import pytest
import yaml

FROZEN = yaml.safe_load((Path(__file__).parent / "frozen.yaml").read_text())
SETS = ["sim_a", "sim_b", "mule", "pdc101"]
BASE = {"scib_batch": 0.5, "scib_bio": 0.6, "mixing": 0.7, "removal": 0.5, "positive_score": 0.8}
GUARD = {"n_dead": 0, "n_flat": 0, "lineage_auroc": 0.9, "z_donor_slope": 0.8}
FROZEN["comparison"]["development_sets"] = ["sim", "mule", "pdc101"]
CANDIDATES = [f"{n}_{b}" for n in FROZEN["noise_arms"] for b in d.BASES]


def _results(shift: dict) -> pd.DataFrame:
    """Scores of every candidate; `shift` maps arm -> {metric: added value}."""
    rng = np.random.default_rng(0)
    rows = []
    for dataset in SETS + ["holdout"]:
        for arm in CANDIDATES + ["raw"]:
            for seed in FROZEN["training_seeds"]:
                for metric, value in {**BASE, **GUARD}.items():
                    noise = 0.001 * rng.standard_normal() if metric in BASE else 0.0
                    value = value + noise + shift.get(arm, {}).get(metric, 0.0)
                    if arm == "raw" and metric == "lineage_auroc":
                        value = 0.7
                    rows.append((dataset, arm, seed, metric, value))
    return pd.DataFrame(rows, columns=["dataset", "arm", "train_seed", "metric", "value"])


def test_nothing_better_keeps_the_reference():
    out = d.decide(_results({}), FROZEN)
    assert out["chosen"] == "totalvi_pkg" and out["negative_result"]


def test_droplet_arm_wins_on_denoising():
    out = d.decide(_results({"ambient_pkg": {"removal": 0.2}}), FROZEN)
    assert out["chosen"] == "ambient_pkg"


def test_win_below_the_margin_does_not_count():
    out = d.decide(_results({"ambient_pkg": {"removal": 0.03}}), FROZEN)
    assert out["chosen"] == "totalvi_pkg"


def test_latent_loss_blocks_a_denoising_win():
    out = d.decide(_results({"ambient_pkg": {"removal": 0.2, "scib_bio": -0.05}}), FROZEN)
    assert out["chosen"] == "totalvi_pkg"
    assert "scib_bio worse" in out["arms"]["ambient_pkg"]["reasons"]


@pytest.mark.parametrize("broken", [{"n_dead": 1}, {"n_flat": 1}, {"lineage_auroc": -0.3}, {"z_donor_slope": -0.6}])
def test_each_guard_blocks(broken):
    out = d.decide(_results({"ambient_pkg": {"removal": 0.2, **broken}}), FROZEN)
    assert out["chosen"] == "totalvi_pkg"


def test_droplet_arm_must_beat_the_droplet_free_winner():
    shift = {"fore_scale_pkg": {"removal": 0.2}, "ambient_pkg": {"removal": 0.21}}
    out = d.decide(_results(shift), FROZEN)
    assert out["droplet_free_comparator"] == "fore_scale_pkg"
    assert out["chosen"] == "fore_scale_pkg"


def test_droplet_arm_far_above_the_droplet_free_winner_is_chosen():
    shift = {"fore_scale_pkg": {"removal": 0.1}, "ambient_pkg": {"removal": 0.3}}
    assert d.decide(_results(shift), FROZEN)["chosen"] == "ambient_pkg"


def test_a_missing_fit_makes_the_arm_ineligible():
    r = _results({"ambient_pkg": {"removal": 0.2}})
    r = r[~((r["arm"] == "ambient_pkg") & (r["dataset"] == "sim_b") & (r["train_seed"] == 20261111))]
    out = d.decide(r, FROZEN)
    assert out["chosen"] == "totalvi_pkg"
    assert any("incomplete" in x for x in out["arms"]["ambient_pkg"]["reasons"])


def test_holdout_confirmation_can_overturn():
    r = _results({"ambient_pkg": {"removal": 0.2}})
    assert d.confirm(r, FROZEN, "ambient_pkg")["final_default"] == "ambient_pkg"
    r.loc[(r["dataset"] == "holdout") & (r["arm"] == "ambient_pkg") & (r["metric"] == "scib_bio"), "value"] -= 0.1
    assert d.confirm(r, FROZEN, "ambient_pkg")["final_default"] == "totalvi_pkg"


def test_float_seeds_and_a_raw_row_without_seed_still_pair():
    # Score tables read from disk hold seeds as floats because the raw rows have none.
    r = _results({"ambient_pkg": {"removal": 0.2}})
    r["train_seed"] = r["train_seed"].astype(float)
    raw = r[r["arm"] == "raw"].drop_duplicates(["dataset", "metric"]).assign(train_seed=np.nan)
    r = pd.concat([r[r["arm"] != "raw"], raw], ignore_index=True)
    assert d.decide(r, FROZEN)["chosen"] == "ambient_pkg"
