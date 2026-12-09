# Goal: choose HDProVI's default on three axes, with evidence

<!-- How to launch (for the human):
1. Start Claude Code in the repo, in auto permission mode.
2. /effort ultracode   (repeat after every --continue or --resume)
   The docs do not say how ultracode behaves inside /goal.
3. Paste:
/goal Follow plans/GOAL_PROMPT_2026-12-08.md. Read it first. Met only when your final message shows, for each of its 8 "Done" items, the proof (file path, command output or commit hash), plus the chosen default or an explicit negative result, each verdict.json printed with cat, and pytest, ruff and docs-build results. An item blocked by an outside limit counts only if you show the error and what you tried. Running jobs do not count as done. Never ask me questions. Do not push, tag, merge or publish.
-->

Work autonomously until every item under “Done” is true. I ask you to use workflows for this task. If the Workflow tool is unavailable, use Agent subagents.

## Read first

- Repo: `/exports/para-lipg-hpc/mdmanurung/mrtotalvi`, branch `release/1.0.0-hdprovi` (db18ad6 when this was written).
- `HANDOFF.md`
- `plans/UNIFIED_EVALUATION_PLAN_2026-12-07.md` (section 4 is the starting design)
- `docs/release_readiness.md`
- `B=/exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench`, `T=$B/tuso_dsb_20261202`, `J=$T/ws/J_joint_umap_20261205`
- `$B/default_choice_20261207/` (PLAN.md, PLAN_Z.md; check whether a job is still running)

Change the section 4 design only with a logged reason.

## Autonomy

I delegate every open impactful choice to you, as in G392. This covers D1 to D11 of the unified plan.

- Never call AskUserQuestion and never wait for plan approval.
- Decide from the package default first, then papers, GitHub repos or a sensitivity run.
- Log each choice in `benchmarks/decisions.tsv`: id, choice, evidence, source `lead (G392)`, how to reverse.
- If one route is blocked, log it and continue with the others.

You may create a branch from `release/1.0.0-hdprovi` and commit to it locally.
You may not push, open or merge a PR, tag, release, upload to PyPI or Zenodo, or sign a prespec.
Do not delete existing results. Leave the existing uncommitted changes alone.

## Question to answer

Which HDProVI configuration should ship as default, judged on three axes?

  | Axis                 | Output scored          | Primary                                                                           |
  | -------------------- | ---------------------- | --------------------------------------------------------------------------------- |
  | Batch correction     | `u`                    | scIB batch score, plus capture mixing within donor where donors repeat            |
  | Biology conservation | `u`                    | scIB bio score; planted cell types in simulation, RNA-derived labels on real data |
  | Protein denoising    | decomposition `native` | pair: removal on negatives (NRC) and Positive Score on positives                  |

Guards: dead proteins = 0, lineage AUROC at least raw, no collapsed fit.

Also report whether `z` keeps the planted donor program, as in ADR-0012.

## Arms

- No droplets: package default `totalvi`; scPDA-style constrained mixture (`protein_fore_scale`, branches `exp/scpda-*`, commit 5ed5489).
- Droplets: `ambient`, `ambient_isotype`, DecontPro form (`exp/decontpro-vae`).
- Baselines: raw, dsb, totalVI 1.5.2, scVI (`u` only), scAR.

Do not restart the fixed-GMM scPDA port (stopped 2026-12-03). Do not score the 64 unscored candidates.

## Data

- Simulation with known truth for native protein, cell type, batch and donor. Check that the simulator plants batch effects; add them if not.
- Real: Mulè (773 unstained cells), PDC101 (sorted lineages), 10x with raw droplets.
- Do not use the private schisto data for any release claim.

If a real data set cannot test an axis, say so. Do not substitute a proxy silently.

## Rules for the comparison

1. Write `benchmarks/frozen.yaml` and commit it before reading any new score. It holds arms, seeds, data hashes, metric definitions, floors, the tolerable loss per axis and the rule that picks the default.
2. Use 5 training seeds. Compare paired differences, never "SDs of the reference".
3. Give each arm the same tuning budget. Tune on simulation seeds that are not used for scoring.
4. Earlier results were seen on Mulè, PDC101 and 10x. Look for one public CITE-seq set with raw droplets that no earlier run touched. Hold it out and score it once. If none exists, state that real-data results are exploratory.
5. A droplet arm becomes default only if it beats the best no-droplet arm on denoising beyond the floor, and loses no more than the tolerable loss on the other axes.
6. Otherwise the default stays droplet-free, and the guide says why.
7. If no arm is non-dominated by a clear margin, report that. A negative result completes the goal.
8. Never change a metric, floor or data set after seeing results to make an arm win. A real bug fix gets a new run id and a log row.

## Engineering

- Code lives in `benchmarks/`, outside the wheel.
- One `metrics.py` defines each metric once, with unit tests: seed SD ddof=1, one pooled-SD form, one dead-protein definition, one hidden-isotype definition, explicit isotype names per data set.
- One long results TSV: `run_id, task, dataset, arm, config_sha, package_sha, train_seed, data_seed, metric, value, unit, n_cells, scorer_sha`.
- Rescore existing fits before launching new ones.
- Submit GPU jobs with `$T/tools/submit_gpu.sh`, using `--constraint gpu-mig-24g`.
- While jobs run, do other planned work. When none is left, wait with a bounded Monitor loop on `squeue`. Do not end turns without a tool call.
- Record job ids in `STATE.md`. After a restart, re-attach to them; do not resubmit.
- `frozen.yaml` also holds the `train()` arguments per arm. Log epochs reached and final KL weight for each fit.
- Cap: 60 GPU-hours. At the cap, finish with what exists and list what is missing.
- Smoke-test on whole donors or batches before any full run.
- Keep `benchmarks/STATE.md` current: done, running (job ids), next. Read it first after any restart.
- A new method that wins goes into `src/hdprovi` with tests, behind an explicit argument.

## Use of agents

Use workflows for independent work: metric audit, simulator check, arm implementation, adversarial review. Keep each under 10 agents.

Before the final report, run a fresh-context skeptic. It looks for leakage, unequal tuning, metric gaming, seed cherry-picking and claims above their evidence. Fix or record every finding.

## Evidence

- Every conclusion cites a figure you opened, by path. Without one, write `unsupported: no inspected figure`.
- Show seeds as points. Check every figure for overlapping text.
- Word claims at their evidence level. Simulation shows behaviour in simulation only.
- Do not write "Pareto optimal" unless it means non-dominated among the tested arms on the tested data.

## Done

1. `benchmarks/` has code, `frozen.yaml`, `decisions.tsv`, the results TSV and a `verdict.json` per task.
2. A Pareto figure shows every arm on the three axes, per data set.
3. `docs/reviews/<date>/report.md` states the default, the evidence, the negative results and the limits.
4. A new ADR records the default decision.
5. The package default and user guide match the ADR. CHANGELOG is updated.
6. The guide states the DA power (C6) and known-biology (C7) failures.
7. R10 and R13 of `docs/release_readiness.md` are closed. `pytest`, `ruff check`, `ruff format --check src tests` and the strict docs build pass.
8. All work is committed locally, added by explicit path. Never `git add -A`. Do not stage or restore the changes that were already uncommitted.

Your final message prints: the chosen default, each `verdict.json` value, the figure paths, the test output summary, and the release steps left for me as yes/no questions.
