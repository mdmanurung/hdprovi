# Run state

Goal spec: `plans/GOAL_PROMPT_2026-12-08.md`. Read it and this file first after any restart.

- Branch: `bench/default-choice-20261208` (from `release/1.0.0-hdprovi` @ db18ad6).
- Work folder outside git: `/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/`.
- Jobs that existed before this run; never touch: 26238397 (mrvi, gpu), 26238396 (bmv), 26229611/26229612 (conn-*), 26238454_* (suites.sh), 26169605/6 (tar_*).
- frozen.yaml: written and committed 2026-12-08 (run_id default-20261208-a). Do not edit it except for a logged bug fix.
- GPU-hours used: 0 of 60.

## Done
- a3490ab: output-scale table (R13), C7 text, old-name guard fix.
- 9c2c8a7: metrics.py, simulate.py, tests.
- Orientation workflow wf_96d5e2ee-810 (reports copied into this session's scratchpad `orient/`).
- Baseline pytest on db18ad6: 954 passed, 1 failed (old-name guard, fixed in a3490ab).
- GSE328561 downloaded to the work folder `holdout_gse328561/download/`.
- frozen.yaml and decisions.tsv.

## Running
- Job 26240248: development fits, array 1-120%5 over `<work>/fit_list.txt` (benchmarks/fit_array.sbatch). Finished or started seed folders are skipped on resubmit; a failed folder has no fit_info.json and must be removed first.
- Job 26240249: scAR probe (sim_realistic_s301, seed 20261107). Then 23 more scAR jobs (see baselines commands below).

## Done (continued)
- de3ab9d frozen design; decide.py + figures.py committed.

## Next
- Patched clones (fore_scale, decontpro) and benchmarks/fit.py; smoke each arm; submit fits.
- benchmarks/prepare_holdout.py; score.py; decide.py; figures; report; ADR; skeptic review.

## Notes
- default_choice_20261207 seed loop died with 8 cells missing (s20261109 on malt, pbmc3p31, pbmc5p, tenx). Reuse finished fits; never resubmit them.

## After the fits
1. `sbatch benchmarks/score.sbatch <dataset>` for the 10 development sets (all 10 tables must exist before decide).
2. `.venv/bin/python benchmarks/decide.py development`
3. Only then: holdout fits (totalvi_pkg, chosen, totalvi_scvitools, scvi x 5 seeds), run_baselines_cpu.sbatch holdout, then scAR, score holdout, `decide.py holdout`.
4. `<scvi-test env>/bin/python benchmarks/figures.py`; report; ADR; guide; skeptic review; pytest, ruff, docs build.
- Probe jobs 26240184-9 completed.
