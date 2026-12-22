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

## v2.0.0 (checked 2026-12-20)

Nothing is committed, pushed or tagged yet.

### Yours

- Commit and push the working tree, then open the PR.
- Set the date in `CHANGELOG.md` (`## 2.0.0 (Unreleased)`) and `date-released` in `CITATION.cff`.
- Register the PyPI trusted publisher (project `hdprovi`, workflow `release.yaml`, environment `pypi`). The 1.0.0 upload failed for this reason.
- Tag `v2.0.0`. `docs/installation.md` installs `@v2.0.0` and fails until the tag exists.
- Zenodo deposit and the DOI line in `CITATION.cff`.

### Checked

| Item | Check | Result |
| --- | --- | --- |
| Full test suite | `pytest -q tests` on CPU, live tree | 786 passed, 4 skipped. Clean `HEAD` before the API rename: 781 passed, 7 skipped. |
| Lint and format | `ruff check src tests benchmarks docs/examples`, `ruff format --check src tests` | clean |
| Release review blockers 1, 2, 15 | read in code, see `V2_RELEASE_REVIEW.md` | fixed in commits 180b55b, 6f874b7; the converter test now loads the converted folder |
| Declared dependencies | `scikit-learn`, `tqdm`, `threadpoolctl` added to `pyproject.toml` | declared; imported in `_cohort.py` |
| Example | `docs/examples/v2_multidonor_workflow.py --epochs 2` | runs (previous fork) |
| Wheel and sdist | `uv build`, `uvx twine check` on the dirty tree | both PASSED; version reads `1.0.1.dev87+ga7c1b9391` until the tag is cut |

### Still open

| Item | Check that can fail |
| --- | --- |
| Strict docs build | `sphinx -W --keep-going`; `scverse_doc` is not installed in the dev environment, so it has not run for 2.0.0 |
| GPU path | no GPU job in CI; run one `HDProVI.train` on GPU by hand |
| Stress case: ambient leaking into native protein DE at 400 epochs | rerun after `55b4ed4`; guard test `tests/test_counterfactual_and_de.py` |
| `uv.lock` | `uv lock` resolved, but the tracked file did not change |
