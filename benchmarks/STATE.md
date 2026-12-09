# Run state

Goal spec: `plans/GOAL_PROMPT_2026-12-08.md`. Read it and this file first after any restart.

- Branch: `bench/default-choice-20261208` (from `release/1.0.0-hdprovi` @ db18ad6).
- Work folder outside git: `/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/bench_default_20261208/`.
- Jobs that existed before this run; never touch: 26238397 (mrvi, gpu), 26238396 (bmv), 26229611/26229612 (conn-*), 26238454_* (suites.sh), 26169605/6 (tar_*).
- frozen.yaml: written and committed 2026-12-08 (run_id default-20261208-a). Do not edit it except for a logged bug fix.
- GPU-hours used: see `sacct -X -u $USER -S 2026-12-08T08:30 -r gpu,gpu-short` (1.1 at 11:40; planned total about 45 of 60).

## Done

- a3490ab: output-scale table (R13), C7 text, old-name guard fix.
- 9c2c8a7: metrics.py, simulate.py, tests.
- Orientation workflow wf_96d5e2ee-810 (reports copied into this session's scratchpad `orient/`).
- Baseline pytest on db18ad6: 954 passed, 1 failed (old-name guard, fixed in a3490ab).
- GSE328561 downloaded to the work folder `holdout_gse328561/download/`.
- frozen.yaml and decisions.tsv.

## Running

- All development fits done (938 results, GPU-hours 37.8 at 20:00). 9 of 10 score tables in `<work>/scores/`.
- Job 26250776: score_mule, resubmitted to the gpu partition (the CPU memory limit blocked it); same scorer.
- Job 26250461 (array 1-3): holdout fits of totalvi_pkg, totalvi_scvitools, scvi. Job 26250462: holdout dsb and scAR inputs. Neither is a score.
- Next: `decide.py development`, then holdout fits of the chosen arm, scAR holdout, readouts.py score, score holdout, `decide.py holdout`, figures.

## Search stage (added on the user's permission to use tusoskill; run_id c; commit 49fd85e)

- Ledger: tusoskill state in `<work>/tuso` (use .venv/bin/python; system python3 is too old). Target 50 iterations = 5 families x 10 settings; t00 baselines do not count.
- Steps: round 1 fits -> `search.py score` (CPU job: use score.sbatch-like wrapper, 8 cpus) -> `search.py round2` -> round 2 fits -> `search.py score` -> `search.py select` writes benchmarks/searched.json.
- Then fit the searched arms on the development sets (5 seeds), score all 10 development sets, `decide.py development`. Holdout only after that.
- auto-optimize-code: permission noted, not applied (decisions T4).

## Carried in from HANDOFF.md (user request)

- Published scPDA and DecontPro matrices linked (28). Decisions H1-H4.
- To submit when the queue allows: d063 fits `sbatch --array=1-10%3 benchmarks/fit_array.sbatch <work>/fit_list_d063.txt`.
- After the fits: `sbatch benchmarks/readouts.sbatch <arm>` per candidate (and fore_scale_d063), then `.venv/bin/python benchmarks/readouts.py score`.
- G15 done and read (figure opened 2026-12-08): d061/d063 split lineages into 5.8-7.5 effective ADT clusters vs 3.2-3.4 for raw CLR and dsb; d038/d100/d101 about 3.6-3.7; kNN purity 0.853-0.862. Mule, 3 seeds, one Leiden resolution. Cite `$T/ws/G_latent_umap/figures/top5/adt_fragmentation.png` as a possible cost of the scPDA-style arm.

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
- z mixing (user question, decisions Z1-Z3): done. docs/reviews/2026-12-08-default-benchmark/{z_mixing.tsv,figures/z_mixing.png}. u matches totalVI donor key (within .015); z does not match totalVI run key (.08-.18 vs .49-.69); residual makes the separation; halves mix. Goes into report limits; guide updated.
- z search (tuso_z) STOPPED by the user on 2026-12-09 ("Don't depart from mrvi then"): iteration 19/50, hard_blocker=user. No default or graph change. Jobs cancelled. Job 26251231: sample distances of the default only (descriptive, for the guide limit). Redesign clones and benchmarks/z_search stay as a record.
- 2026-12-09: development and held-out verdicts committed (negative result, totalvi stays). Report, ADR-0014, CHANGELOG, guide written. GPU 45.4 h of 60. Open: skeptic review (agent), full pytest job 26251238, ruff, strict docs build, R10 line in release_readiness, HANDOFF.md, final message.
- 2026-12-09 FINISHED: skeptic review applied, R10 closed (955 passed; GPU/README skips ran separately, 12 passed), strict docs build ok. Only the user's release questions remain.
