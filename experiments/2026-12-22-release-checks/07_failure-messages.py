"""Purpose: trigger the common failures on a small simulated cohort and record what the package says.

Run:     PYTHONPATH=src:docs/examples python 07_failure-messages.py   (CPU, about 2 minutes)
Inputs:  the simulated cohort of docs/examples/v2_multidonor_workflow.py (6 donors measured in full, 60 cells each)
Outputs: runs/failure-messages.tsv  one row per message: case, warning, error or flag, and its text
"""

import dataclasses
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scvi
from v2_multidonor_workflow import _build_synthetic_cohort

from hdprovi import HDProVI, check_design, estimate_adt_ambient_per_sample
from hdprovi.diagnostics import check_donor_ppc

SEED = 20261107
DONORS = [f"D_{i}" for i in range(6)]
ISOTYPES = ["IgG1_control", "IgG2a_control"]
OUT = Path(__file__).parent / "runs" / "failure-messages.tsv"
rows = []


def record(case, call):
    """Run ``call`` and keep each UserWarning and the error, if any."""
    result = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call()
        except (ValueError, RuntimeError) as error:  # the message is the result here
            rows.append((case, type(error).__name__, str(error)))
    rows.extend((case, "warning", str(w.message)) for w in caught if w.category is UserWarning)
    return result


def fit(mdata, profile, max_epochs=100):
    """Small model on one ambient profile."""
    scvi.settings.seed = SEED
    HDProVI.setup_mudata(mdata, rna_layer="counts", protein_layer="counts", sample_key="sample", batch_key="batch",
                         modalities={"rna_layer": "rna", "protein_layer": "prot"})
    model = HDProVI(mdata, sample_key="sample", ambient_profile=profile, isotype_names=ISOTYPES,
                    n_latent=8, n_latent_u=6, n_latent_sample=4)
    model.train(max_epochs=max_epochs, accelerator="cpu", batch_size=64, enable_progress_bar=False)
    return model


def main():
    """One block per failure."""
    mdata, lanes, *_ = _build_synthetic_cohort(seed=SEED)
    mdata = mdata[mdata.obs["sample"].isin(DONORS).to_numpy()].copy()
    number = mdata.obs["sample"].astype(str).str[2:].astype(int).to_numpy()
    mdata.obs["disease"] = np.where(number < 3, "healthy", "patient")
    mdata.obs["site"] = np.where(number < 3, "site1", "site2")
    mdata.obs["visit"] = np.where(number % 2, "week4", "day0")
    mdata.obs["donor"] = [f"P_{n // 2}" for n in number]
    profile = estimate_adt_ambient_per_sample(
        {s: lanes[s] for s in DONORS}, adt_features=list(mdata.mod["prot"].var_names), method="umi_window")

    # Donors dropped by subsetting, but still listed as categories
    record("dropped donors", lambda: fit(mdata.copy(), profile, max_epochs=1))
    for frame in (mdata.obs, mdata["rna"].obs):
        frame["sample"] = frame["sample"].cat.remove_unused_categories()

    # Too few cells for the default schedule
    model = record("too few cells", lambda: fit(mdata, profile, max_epochs=None))

    if model is None:
        raise RuntimeError(rows[-1][2])

    # A technical batch that equals the group
    design = check_design(mdata.obs, sample_key="sample", covariate_keys="disease", batch_key="site")
    rows.append(("batch equals group", "check_design", f"batch_aliased={design['batch_aliased'].iloc[0]}"))
    divergence = model.get_sample_divergence(mdata, k=10)
    record("batch equals group", lambda: model.sample_group_test(
        "disease", divergence=divergence, batch_key="site", min_samples_per_group=3))

    # Two samples per donor, tested as if independent
    record("repeated donors", lambda: model.sample_group_test("visit", divergence=divergence, min_samples_per_group=3))

    # A donor check with no stratum large enough
    for flag in check_donor_ppc(model, group_key="cell_type", min_cells=1000).flags:
        rows.append(("nothing to test", flag.code, flag.message))

    # An ambient profile whose proteins are in the wrong order
    flip = {name: np.asarray(getattr(profile, name))[..., ::-1].copy() for name in ("profile", "droplet_counts")}
    wrong = record("wrong ambient profile", lambda: fit(mdata.copy(), dataclasses.replace(profile, **flip)))
    for case, fitted in (("right ambient profile", model), ("wrong ambient profile", wrong)):
        report = fitted.run_diagnostics(n_draws=5)
        rows.extend((case, flag.code, f"{flag.target}: {flag.message}") for flag in report.flags)

    pd.DataFrame(rows, columns=["case", "kind", "message"]).to_csv(OUT, sep="\t", index=False)


if __name__ == "__main__":
    main()
