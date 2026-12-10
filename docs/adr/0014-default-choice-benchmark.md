# ADR-0014: Keep the protein and hierarchy defaults after the three-axis benchmark

## Status

Accepted on 2026-12-09. The `protein_noise_model` decision below was overridden by the owner the same day; see ADR-0015 and ADR-0016. The run delegated open choices to the agent; the choice to
keep MrVI's `u`-to-`z` design is the owner's.

## Context

The benchmark `default-20261208-c` compared protein models and settings on batch
correction, biology conservation and protein denoising, with rules frozen before
any score was read. It also found that `z` separates donors far more than totalVI
with the run as batch key does, as upstream MrVI does.

## Decision

- `protein_noise_model="totalvi"` and the package's model and training defaults stay. (ADR-0015 changed it to `"auto"`; ADR-0016 changed it to `"ambient_isotype"`.)
- No new protein model enters the package.
- The `u`-to-`z` graph and the prior on the donor residual (`z_u_prior_scale=0.0`)
  stay as in MrVI.
- The user guide states that `u` is the representation for cell maps and that `z`
  and sample distances do not by themselves show a donor difference.

## Evidence

`docs/reviews/2026-12-08-default-benchmark/report.md`, with the rules in
`benchmarks/frozen.yaml` and the verdicts in `benchmarks/verdicts/`.

No candidate was eligible. Two arms removed more background than the default and
failed narrow guards. The current default fails the dead-protein guard on three
data sets. Without both the dead and flat guards, `fore_scale` would have been
chosen.

## Consequences

- The result may change under different guards. A new test needs rules fixed in
  advance and data not used here.
- On the owner's decision of 2026-12-09, `get_latent_representation()` returns `u`
  by default, as upstream MrVI does.
- Users who need donor mixing in `z` can set `z_u_prior_scale`; the tested value
  -2.0 passed one screening seed only.
