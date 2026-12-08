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
- Nothing.

## Next
- Patched clones (fore_scale, decontpro) and benchmarks/fit.py; smoke each arm; submit fits.
- benchmarks/prepare_holdout.py; score.py; decide.py; figures; report; ADR; skeptic review.

## Notes
- default_choice_20261207 seed loop died with 8 cells missing (s20261109 on malt, pbmc3p31, pbmc5p, tenx). Reuse finished fits; never resubmit them.
