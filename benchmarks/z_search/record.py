"""Record finished z candidates in the tusoskill ledger and benchmarks/z_search/results.tsv.

Purpose: apply the guards of card.yaml against candidate c000 and log one iteration each.
Run:     record.py <id> <family> "<hypothesis>" ["<analysis>"]
Inputs:  <work>/tuso_z/candidates/<id>/slurm/result.json and the same of c000
Outputs: <work>/tuso_z/experiments/results.jsonl; benchmarks/z_search/results.tsv (appended)
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "mrtotalvi_bench/bench_default_20261208/tuso_z"
HELPER = Path.home() / ".claude/skills/tusoskill/scripts/biomni_method_state.py"


def metrics(candidate: str) -> dict:
    """The METRIC_JSON of one finished candidate."""
    return json.loads((RUN / "candidates" / candidate / "slurm/result.json").read_text())["metrics"]


def main() -> None:
    """Judge one candidate and write it down."""
    candidate, family, hypothesis = sys.argv[1:4]
    analysis = sys.argv[4] if len(sys.argv) > 4 else ""
    got, base = metrics(candidate), metrics("c000")
    failed = []
    if not base["sim_slope"] - 0.1 <= got["sim_slope"] <= 1.3:
        failed.append("sim_slope")
    if got["sim_null_mix"] < 0.90:
        failed.append("sim_null_mix")
    if any(got["u_mix"][g] < base["u_mix"][g] - 0.05 for g in base["u_mix"]):
        failed.append("u_mix")
    decision = "accept" if not failed and got["z_gap"] < base["z_gap"] else "reject"
    subprocess.run(
        [sys.executable, HELPER, "add-experiment", "--root", RUN, "--candidate-id", candidate]
        + ["--parent-id", "c000", "--method-family", family, "--intervention", family, "--hypothesis", hypothesis]
        + ["--score", str(got["z_gap"]), "--decision", decision, "--metric-analysis", analysis]
        + ["--guardrails", "failed: " + (", ".join(failed) or "none")],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    table = HERE / "results.tsv"
    if not table.exists():
        table.write_text("id\tfamily\tz_gap\tsim_slope\tsim_null_mix\tz_mix\tu_mix\tfailed_guards\tdecision\n")
    z_mix, u_mix = (",".join(f"{v:.2f}" for v in got[k].values()) for k in ("z_mix", "u_mix"))
    with table.open("a") as handle:
        handle.write(
            f"{candidate}\t{family}\t{got['z_gap']:.3f}\t{got['sim_slope']:.3f}\t{got['sim_null_mix']:.3f}\t"
            f"{z_mix}\t{u_mix}\t{','.join(failed) or '-'}\t{decision}\n"
        )
    print(candidate, decision, f"z_gap={got['z_gap']:.3f} slope={got['sim_slope']:.2f} null={got['sim_null_mix']:.3f}")


if __name__ == "__main__":
    main()
