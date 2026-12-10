# ADR-0016: Default `protein_noise_model="ambient_isotype"`

## Status

Accepted on 2026-12-10. This is the owner's decision. It supersedes ADR-0015.

## Context

ADR-0015 made `protein_noise_model="auto"` the default: `"ambient_isotype"` when `ambient_profile` and `isotype_names` were both given, otherwise `"totalvi"` with a warning.
The owner asked that `"ambient_isotype"` be the default itself, with an error when its inputs are missing. The held-out result of ADR-0015 is unchanged: removal 0.76 against 0.50, and 3.2 flat proteins per fit against 1.0.

## Decision

`protein_noise_model` defaults to `"ambient_isotype"`. The value `"auto"` is removed.

- Without `ambient_profile`, or without isotype names that match a protein column, the constructor raises `ValueError`. The message says to pass `protein_noise_model="totalvi"` to fit without them.
- An explicit `"totalvi"` or `"ambient"` is never changed.
- A checkpoint that has no saved `protein_noise_model` (saved before the argument existed) and no ambient profile loads as `"totalvi"`. Newer checkpoints save the value and load as saved.

## Consequences

- Code that fitted `HDProVI(adata, sample_key=...)` with no empty droplets now raises. Add `protein_noise_model="totalvi"` to keep the old model.
- The flat-protein guard that `"ambient_isotype"` failed in ADR-0014 still applies. The ambient models stay EXPERIMENTAL; check proteins with low counts.
