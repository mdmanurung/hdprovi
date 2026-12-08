# Run state

Goal spec: `plans/GOAL_PROMPT_2026-12-08.md`. Read it and this file first after any restart.

- Branch: `bench/default-choice-20261208` (from `release/1.0.0-hdprovi` @ db18ad6).
- Work folder outside git: `/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/`.
- Jobs that existed before this run; never touch: 26238397 (mrvi, gpu), 26238396 (bmv), 26229611/26229612 (conn-*), 26238454_* (suites.sh), 26169605/6 (tar_*).
- frozen.yaml: NOT yet written. Read no new score before it is committed.
- GPU-hours used: 0 of 60.

## Done
- 2026-12-08: branch and state file.
- 2026-12-08: guide states the failed known-biology check (C7). C6 was already there. Not committed yet.

## Running
- Workflow wf_96d5e2ee-810 (orientation, read code and inventories only).
- Workflow wf_906c7d53-726 (R13 output-scale table; edits docs/user_guide.md only).
- `/goal` is active since 2026-12-08.
- Job 26238493: baseline pytest (R10), log in the work folder `logs/pytest_26238493.log`. CPU only.

## Next
- frozen.yaml, decisions.tsv, commit.
