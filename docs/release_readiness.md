# Release readiness

**Historical record.** `v1.0.0` was tagged and released on GitHub on 2026-12-09. The PyPI upload failed (the trusted publishing token request was refused), so the package is not on PyPI. The list below is as checked on 2026-12-06.

Checked 2026-12-06 on branch `release/1.0.0-hdprovi` (from `chore/rename-hdprovi`, plus the commits below). Sources: `plans/PUBLICATION_READINESS_REVIEW_2026-11-26.md` (the review), `CHANGELOG.md`, the code and the tests.

## Yours (the agent does not do these)

- Merge or open the PR for `release/1.0.0-hdprovi`. Nothing was pushed, merged or tagged.
- Set the date in the CHANGELOG heading `## 1.0.0 (DATE: set when the tag is cut)`.
- Tag `v1.0.0` (only `v1.0.0rc1` and `v1.0.0rc2` exist). The wheel then takes its version from the tag; today it builds as `1.0.0rc3.dev31+...`.
- GitHub release, PyPI upload, Read the Docs project, Zenodo deposit.
- Put the Zenodo DOI into the "Archived at" line of `docs/adr/0012-latent-and-ambient-simulation-benchmark.md`.
- Decide whether the `lamin` extra stays in `pyproject.toml` (the datamodule refuses a lamindb backend; the install guide no longer lists it).
- Approve `results_gates_r1.md`. The file is not in this repo.
- Decisions D1 to D8 in the decision artifact.

## Closed on this branch

  | ID  | Item (review row)                                                                                                                                           | Commit               | Evidence                                                                                                                                                                                                                                                                                |
  | --- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
  | R1  | `include_protein_background=True` had no documented count scale (row 1).                                                                                    | `78f0fc1`            | New test with non-unit efficiencies, both ambient modes: equals `native + ambient + nonspecific` from the decomposition; doubling the efficiencies doubles it. Failed before the fix.                                                                                                   |
  | R2  | Seed combiner accepted a swapped sample-to-group assignment (row 2).                                                                                        | `55ef9a6`            | `test_combine_hdprovi_seed_results_rejects_changed_sample_assignment`, failed before the fix.                                                                                                                                                                                           |
  | R3  | Draw-corrected SD read 0 for shared draw streams (row 3).                                                                                                   | `74cecea`            | Draws [1, 3] and [2, 4], same `random_state`: ordinary SD 0.7071, corrected SD NaN with a warning; independent streams give the hand-computed value.                                                                                                                                    |
  | R4  | Caption, schematic and CHANGELOG said the `h` encoder reads isotypes only (row 4).                                                                          | `ebadff1`, `3488989` | Rendered schematic opened, label fits its box. The encoder reads isotypes plus the log total ADT count (`nuisance_h_input`).                                                                                                                                                            |
  | R5  | `estimate_adt_ambient` accepted `500.002` as a count (row 5).                                                                                               | `6d2ba4b`            | Test failed before the fix. `iterations`, `background_mixing_reg` and `n_nuisance` were already guarded.                                                                                                                                                                                |
  | R6  | README had no runnable first example (documentation item 1).                                                                                                | `3918d58`            | `docs/examples/first_fit.py` ran on the 10x 5k PBMC protein data (100 epochs, CPU, 2 minutes): native CD3 median 529 in CD3E-positive cells against 5.6 in the others; native CD19 median 500 against 0.001. Opt-in test `tests/test_readme_example.py` (set `HDPROVI_10X_DIR`) passed. |
  | R7  | Strict docs build (verification section).                                                                                                                   | none needed          | `sphinx -W --keep-going` on a clean archive of HEAD: build succeeded, no warnings.                                                                                                                                                                                                      |
  | R8  | ADR-0012 named a cluster path (documentation item 3).                                                                                                       | `fa0d91b`            | Line now says “Archived at: set when the release is archived”. The DOI is yours.                                                                                                                                                                                                        |
  | R9  | `setup_mudata` and `get_likelihood_parameters` failed obscurely; the install guide listed LaminDB (review table “Recognize unsupported calls”).             | `c9ba8b2`            | Two new tests; the lamin row is removed from `docs/installation.md`.                                                                                                                                                                                                                    |
  | R11 | Old checkpoints with an ambient profile did not load: `ModuleNotFoundError` for the old module name` (found while replaying the review’s checkpoint check). | `403b048`            | Test failed before the fix. `HDProVI.load` maps the old module path while it unpickles and removes it; no alias package ships.                                                                                                                                                          |
  | R12 | Wheel and checkpoint replay (verification section).                                                                                                         | none needed          | Wheel and sdist pass `twine check`; the wheel imports outside the checkout; replay of the seed-101 `L_I` checkpoint with the wheel gives native log1p RMSE 0.9264298697 against 0.9264298687 archived, and absent-target native share 0.62272727 in both.                               |

## Still open

  | ID  | Item                                                                                                                                     | Owner                  | Check that can fail                                                                                                          | Status                       |
  | --- | ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ---------------------------- |
  | R10 | Full test suite on the final head.                                                                                                       | agent                  | `pytest` passes with only the CUDA skips; `ruff check` and `ruff format --check src tests` clean.                            | closed 2026-12-09, see below |
  | R13 | Guide and API text for output scales (review documentation item 2): one output table per getter, units and draws.                        | agent, done 2026-12-08 | Section “Output scales” of `docs/user_guide.md` lists every public getter once. Other sections still mention units in prose. | closed                       |
  | R14 | `docs/reviews/2026-11-26T11-05-observed-adt/scripts/*.py` fail `ruff format --check`. They are untracked files, not part of the package. | you                    | none                                                                                                                         | open                         |

R10 result, 2026-12-09, `src` and `tests` as at `e9acefa` (unchanged since): full suite 955 passed, 6 skipped. The GPU, CUDA and README skips then ran on a GPU node with the 10x files: 12 passed in those three files. The three remaining skips are pinned hashes that hold only on the recording machine. `ruff format --check src tests` is clean. `ruff check` is clean on tracked files; it reports errors only in the untracked `plans/` and `docs/reviews/2026-11-26T11-05-observed-adt/` folders (R14). The strict docs build succeeded.

## Code issues found while writing the output table (fixed 2026-12-09)

Found 2026-12-08 in inherited scvi-tools methods or their wrappers; fixed on the owner’s decision.
Each has a test in `tests/test_getters_1_0.py` that failed before the fix.

1. `get_latent_library_size()` returned an encoder output the loss never uses.
2. `get_normalized_expression(library_size=None)` raised `TypeError`.
3. `get_feature_correlation_matrix` kept ambient and nonspecific counts under the ambient models, and `n_samples=1` raised.
4. `get_protein_background_mean` returned one sampled rate.
5. `differential_abundance(sample_cov_keys=[<sample_key>])` raised `AttributeError`.

## Outside this package

The empirical plan v3 (in `plans/`) is exploratory and supports no paper claim (PLAN.md section 1). Its gates do not block a software release.

## v2.0.0 (released 2026-12-25; file date 2026-12-24)

Commit `50a6795` is tagged `v2.0.0` and published on GitHub (`https://github.com/mdmanurung/hdprovi/releases/tag/v2.0.0`). The GitHub `Release` workflow (`427092084`) was disabled prior to publishing, so PyPI upload remains on hold.

### Deferred

- Register the PyPI trusted publisher (project `hdprovi`, workflow `release.yaml`, environment `pypi`) and re-enable the `Release` workflow when ready to publish to PyPI.
- Enable the Zenodo webhook on `mdmanurung/hdprovi`, archive a release, and add the minted DOI to `CITATION.cff` and ADR-0012.

### Verified on `50a6795` (2026-12-25)

| Item | Check | Result |
| --- | --- | --- |
| Full CPU test suite | `.venv/bin/pytest -q tests` (SLURM `26405429`) | 909 passed, 0 failed, 4 skipped, 1 xfailed (26m29s) |
| Lint and format | `ruff check src tests`, `ruff format --check src tests` | clean (99 files) |
| Runnable examples | `docs/examples/v2_multidonor_workflow.py`, `docs/examples/first_fit.py` (10 epochs) | both exit 0 |
| Strict docs build | `sphinx-build -M html docs /tmp/hdprovi_docs_e2e -W` | exit 0, 0 warnings |
| GPU test | `tests/test_standalone_regressions.py -k gpu` (SLURM `26405452`, `res-hpc-gpu18`) | 1 passed, 0 failed (20.65s) |
| Wheel, sdist & clean install | `uv build`, `twine check --strict`, clean venv import | all PASSED (`hdprovi==2.0.0`) |

## v2.1.0 (ready to tag on local `main`)

`main` is ahead of `v2.0.0` (`50a6795`), incorporating `feat/rna-posterior`, `feat/v2.1-model-fixes`, the Tier A + B upgrades, the `load_query_data()` `n_obs_per_sample` expansion fix (`37ce1b7`), and the post-review statistical fixes (`2a751ca`: `populate_adata(..., impute_unmeasured=True)` prior fill, exact `BetaBinomial` count draws + `estimand="count"|"rate"` in `protein_native_intervals()`, `obsm["protein_background"]` + pseudobulk DE covariate warning, `AMBIENT_PROFILE_WEAK_ALIGNMENT` warning band at `< 0.20`, and `CHANGELOG.md`/docs sync).

`v2.0.0` is published on GitHub (`isDraft: false`). The Zenodo webhook is not yet enabled (`hooks: []`), and PyPI publishing remains on hold.

### Yours (to publish `v2.1.0`)

- Push `main`, tag `v2.1.0`, and publish the GitHub release (keep the PyPI `Release` workflow disabled until the PyPI trusted publisher is registered; enable the Zenodo webhook first if you want a Zenodo DOI minted on release).

### Verified on `2a751ca` (2026-12-28)

| Item | Check | Result |
| --- | --- | --- |
| Full CPU test suite | `.venv/bin/pytest -q tests` (SLURM `26415856`, `short`) | 944 passed, 0 failed, 4 skipped, 1 xfailed (20m42s, MaxRSS 4.76 GiB) |
| Lint and format | `ruff check src tests`, `ruff format --check src tests` | clean (108 files) |
| Runnable example | `docs/examples/v2_multidonor_workflow.py` (SLURM `26415856`) | exit 0 (`n_cells=40`, mean kNN dist `0.065`) |
| Wheel, sdist & `twine` | `uv build --offline`, `twine check --strict` (SLURM `26415856`) | both PASSED (`hdprovi-2.0.1.dev17+g2a751ca41`) |
| `docs/api.md` imports | autosummary symbol import check (SLURM `26415856` + local) | 58/58 imported cleanly *(job script exit 1 was solely a hardcoded `>=60` count assert after all steps passed)* |
| GPU test suite | `pytest -k gpu` across 3 GPU test modules (SLURM `26415857`, `gpu-short`) | 3 passed, 0 failed (70.9s; job 9m59s incl. 5-seed `BetaBinomial`/`Gamma-Beta` interval verification, MaxRSS 2.65 GiB, `ExitCode 0:0`) |
| Docs path & parameter tests | `.venv/bin/pytest -q tests/test_docs_paths.py tests/test_parameter_docs.py` | passed |
| Strict docs build | `sphinx-build -M html docs /tmp/hdprovi_docs_v21_final -W` | 0 warnings in repo files |
| `CITATION.cff` | YAML + CFF 1.2.0 required fields & references check | valid (`version: 2.1.0`, `date-released: 2026-12-28`; DOI slot commented pending Zenodo) |

## v3.0.0 (ready to tag on local `main`)

`main` (`4b920d4` + release metadata) integrates the full `v3.0` statistical overhaul and scverse-compliance pass (`04004f1`, `4b920d4`) on top of the `v2.1.0` work (`8caf5a5`): Hamidi et al. (2019) / Alekseyenko (2014) heteroscedastic `Wd_star` PERMANOVA (omnibus & pairwise), smooth `rna_dispersion_floor` + per-draw `betainc` MC mixture RNA tail checks, hierarchical batch efficiency prior + `fore_scale_min_margin`, scverse-native `unstained_key` (`AnnData` & `MuData`, no in-place `obs` mutation, `transfer_fields`/`load`/`load_query_data` safe), `n_nuisance > 1` orthogonality regularization with symmetry-breaking init, `compute_lane_rna_profiles()` + `missing_lane_fallback="rna_weighted"`, joint ambient-collapse `FAIL` escalation, 0-isotype `softplus(nuisance_eta)` batch baseline, and `populate_adata(copy=True)` / `export_pseudobulk(as_mudata=True)` scverse fixes.

### Yours (to publish `v3.0.0`)

- Push `main`, tag `v3.0.0`, and publish the GitHub release (keep the PyPI `Release` workflow disabled until the PyPI trusted publisher is registered; enable the Zenodo webhook first if you want a Zenodo DOI minted on release).

### Verified on `4b920d4` (2026-12-28)

| Item | Check | Result |
| --- | --- | --- |
| Full CPU test suite | `.venv/bin/pytest -q tests` (SLURM `26416188`, `short`) | 958 passed, 0 failed, 4 skipped, 1 xfailed (11m59s, MaxRSS 4.5 GiB) |
| Lint and format | `ruff check src tests`, `ruff format --check src tests` | clean (109 files) |
| Wheel, sdist & `twine` | `uv build --offline`, `twine check --strict` (SLURM `26416188`) | both PASSED |
| 5-seed GPU Phase 3/4 gate | `03_v3_phase3_phase4_gate.py` + `v3_gate.py --smoke` (SLURM `26416189`, GPU) | COMPLETED (`ExitCode 0:0`, 38m36s, MaxRSS 9.89 GiB; Mulè `unstained_key` `0.000` unstained native / `1.000` removal / `0.955` stained AUROC; visual `u` UMAPs verified) |
| Docs path & parameter tests | `.venv/bin/pytest -q tests/test_docs_paths.py tests/test_parameter_docs.py` | 82 passed (37.95s) |
| Strict docs build | `sphinx-build -M html docs /tmp/hdprovi_docs_v3_final -W` | build succeeded, exit 0, 0 warnings across all 76 pages |
| `CITATION.cff` | YAML + CFF 1.2.0 schema check | valid (`version: 3.0.0`, `date-released: 2026-12-28`; DOI slot commented pending Zenodo) |
