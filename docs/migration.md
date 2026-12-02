# Renamed from mrtotalvi

The method and model class are HDProVI (Hierarchical Denoising of Proteins via Variational Inference).
The package was called `mrtotalvi` and the class `MrTotalVI` before 1.0.0.
The model, its defaults and its numerics did not change. Only names did.

  | Thing                 | Old                               | New                            |
  | --------------------- | --------------------------------- | ------------------------------ |
  | PyPI distribution     | `mrtotalvi`                       | `hdprovi`                      |
  | Import                | `from mrtotalvi import MrTotalVI` | `from hdprovi import HDProVI`  |
  | Module class          | `MrTotalVAE`                      | `HDProVAE`                     |
  | Seed-combine function | `combine_mrtotalvi_seed_results`  | `combine_hdprovi_seed_results` |
  | Repository            | `mdmanurung/mrtotalvi`            | `mdmanurung/hdprovi`           |
  | Docs site             | `mrtotalvi.readthedocs.io`        | `hdprovi.readthedocs.io`       |

- There is no `mrtotalvi` alias package. Change `pip install mrtotalvi` to `pip install hdprovi` and update every import.
- Models saved as `MrTotalVI` load with `hdprovi.HDProVI.load` and need no extra argument.
  The load step accepts the old class name. A re-save records `HDProVI`.
- The counterfactual result attribute `schema_version` keeps the value `mrtotalvi-counterfactual-v1`.
  It is a format id, so results written before and after the rename still combine.
- The environment variable `MRTOTALVI_PINNED_HASH` is now `HDPROVI_PINNED_HASH`.

# Migrating from the scvi-tools fork

MrTotalVI used to live in the `mdmanurung/scvi-tools` fork as `scvi.external.MrTotalVI`.
That class name is the fork’s own and stays in fork code and in old scripts.

- Change `from scvi.external import MrTotalVI` to `from hdprovi import HDProVI`.
- MrMultiVI and CytoANVI are not included; they stay in the fork.
- Checkpoints saved by the fork store only the class name `MrTotalVI`, so they load with
  `hdprovi.HDProVI.load`. The test suite loads the fork's oracle checkpoint this way.
- `tests/legacy_oracle/` holds a frozen regression oracle produced by the fork (commit `d8c8e997`).
  The test suite replays it under upstream scvi-tools on CPU. Its generator script
  (`generate_legacy_oracle.py`) imports the fork and is kept, checksum-sealed, as provenance only.
  The oracle directory `tests/legacy_oracle/d8c8e997/mrtotalvi` keeps its name because the checksums seal it.
- `tests/engineering/run_bounded_human_comparator.py` needs private study data and a git checkout; it
  is not collected by pytest.
