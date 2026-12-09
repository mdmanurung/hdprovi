# Handoff: default-choice benchmark

Committed copy of the section this run added to the owner’s untracked HANDOFF.md. The rest of that file is the owner’s and stays uncommitted.

## Default-choice benchmark (finished 2026-12-09)

Branch `bench/default-choice-20261208`, committed locally, not pushed. Report: `docs/reviews/2026-12-08-default-benchmark/report.md`. ADR-0014. State: `benchmarks/STATE.md`; choices: `benchmarks/decisions.tsv`.

- Result: negative; `protein_noise_model="totalvi"` stays. Sensitivity: without the dead and flat guards `fore_scale` would have been chosen.
- `z` separates donors as in MrVI. The user chose not to depart from MrVI; the z search stopped at 19/50 (`benchmarks/z_search/`).
- Open, the user's: the release yes/no questions of the final message, including whether `get_latent_representation()` should return `u` by default.
- The sections below predate this run; where they disagree, the report wins.
