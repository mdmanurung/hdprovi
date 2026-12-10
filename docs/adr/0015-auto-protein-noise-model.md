# ADR-0015: Default `protein_noise_model="auto"`

## Status

Superseded by ADR-0016 on 2026-12-10. Accepted on 2026-12-09. This is the owner's decision. It overrides the negative verdict of the frozen benchmark rule (ADR-0014) for one argument.

## Context

The benchmark `default-20261208-c` found no candidate eligible under its frozen rules, so ADR-0014 kept `protein_noise_model="totalvi"`.
`"ambient_isotype"` was close: it removed more background (+0.07 on the development average; higher on 4 of 6 real sets, level on 10x MALT, lower on 10x 3') and zeroed no protein where the default zeroed 6 to 50.
The owner asked for a held-out test before deciding (decision H1). On the held-out set (13 captures, five seeds, package settings, same scorer):

| | `"totalvi"` | `"ambient_isotype"` |
|---|---|---|
| removal | 0.50 | 0.76 |
| Positive Score | 0.96 | 0.93 |
| scIB biology | 0.62 | 0.63 |
| scIB batch | 0.65 | 0.64 |
| proteins zeroed | 1.0 | 0.0 |
| proteins flat | 1.0 | 3.2 |

The flat count fails the frozen flat-protein guard, as CD56 did on 10x MALT. `"ambient_isotype"` also needs `ambient_profile` and `isotype_names`, so it cannot be a plain default.

## Decision

`protein_noise_model` defaults to `"auto"`.

- With `ambient_profile` and `isotype_names` both given, `"auto"` is `"ambient_isotype"`.
- Otherwise `"auto"` is `"totalvi"`, with a `UserWarning` that names the missing input.
- The resolved mode is saved in `init_params_`; a loaded model does not decide again. Old checkpoints saved `"totalvi"` and load as before.
- An explicit `"totalvi"`, `"ambient"` or `"ambient_isotype"` is never changed and never warns.

## Consequences

- Users without empty droplets or isotype controls see one warning per call site. `protein_noise_model="totalvi"` silences it.
- A call that passed both inputs and left the mode at its old default now fits `"ambient_isotype"`. Before, it fit `"totalvi"`.
- The ambient models stay EXPERIMENTAL and are not shown to beat dsb. Check proteins with low counts.
- The frozen verdict stands as a fact (`benchmarks/verdicts/default/verdict.json`); this ADR records the owner's reason for departing from it. Decision log: `benchmarks/decisions.tsv`, row D1.
