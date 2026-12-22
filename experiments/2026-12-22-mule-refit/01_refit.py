"""Purpose: refit the Mulè arms of the figure suite with the unstained cells truly held out.

Run:     PYTHONPATH=src:benchmarks:experiments/figures python 01_refit.py list          print the fits
         PYTHONPATH=src:benchmarks:experiments/figures python 01_refit.py fit SHARD N   (GPU, about 2 minutes a fit)
Inputs:  job lists of fig2_denoising/run_fig2.py and fig3_hierarchical_latents/run_fig3.py; Mulè data set
Outputs: cache_v2/fits/<arm>/mule/s<seed>/   written by common/runners.py
"""

import json
import sys

from common.runners import has_cached_fit, run_hdprovi_arm
from fig2_denoising.run_fig2 import SEEDS
from fig2_denoising.run_fig2 import _build_fit_jobs as fig2_jobs
from fig3_hierarchical_latents.run_fig3 import _build_fit_jobs as fig3_jobs

# the VampPrior arm was also fitted on the last two seeds, outside the job lists
VAMP = [("hdprovi_uprior_vamp", "mule", s, {"init_overrides": {"u_prior": "vamp"}}) for s in SEEDS[3:]]
JOBS = [j for j in [*fig2_jobs(), *fig3_jobs(), *VAMP] if j[1] == "mule" and j[0].startswith("hdprovi")]


def main():
    """List the fits, or run one shard of them."""
    if sys.argv[1] == "list":
        print("\n".join(f"{arm}/mule/s{seed}" for arm, _, seed, _ in JOBS))
        return
    shard, n_shards = int(sys.argv[2]), int(sys.argv[3])
    for arm, dataset, seed, extra in JOBS[shard::n_shards]:
        if has_cached_fit(arm, dataset, seed):
            print(f"already fitted: {arm} {seed}", flush=True)
            continue
        out = run_hdprovi_arm(arm, dataset, seed, **extra)
        if not json.loads((out / "fit_info.json").read_text())["holdout_unstained"]:
            raise ValueError(f"{out} trained on the unstained cells")


if __name__ == "__main__":
    main()
