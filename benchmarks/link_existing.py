"""link_existing.py

Purpose: reuse the finished db18ad6 fits of default_choice_20261207 that match arm, data and seed (decisions.tsv R1). A fit is
         linked only if the arguments stored in its model equal those of a model built with fit.py's arguments on the same data.
Run:     PYTHONPATH=<mrtotalvi_pkg/db18ad6>/src <mrtotalvi .venv>/bin/python benchmarks/link_existing.py      (CPU)
         A folder that already exists in <work>/fits/ is left as it is.
Inputs:  <bench>/default_choice_20261207/fits/<arm>/<set>/s<seed>/    finished fits                     [01_fit.py there]
         <bench>/default_choice_20261207/01_fit.py                    train() arguments of the old arms
         the h5ad and pooled ambient profiles of fit.py               checked against frozen.yaml
Outputs: <work>/fits/<arm>/<set>/s<seed>/
           native.parquet, latent_u.parquet, history.tsv, model/    symlinks to the old fit
           fit_info.json                                            new file with the keys of fit.py
         one printed line per old fit: linked, exists, or skipped with the arguments that differ
"""

import dataclasses
import importlib.util
import json
import pickle
import subprocess
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch
from fit import AMBIENT, BENCH, FROZEN, PKG, WORK, candidate_kwargs, config_sha, sha256

import hdprovi
import hdprovi._ambient

OLD = BENCH / "default_choice_20261207"
ARM_MAP = {  # old arm -> arm of frozen.yaml; the atlas arm is left out (decisions.tsv B4)
    "pkg_totalvi": "totalvi_pkg",
    "pkg_ambient": "ambient_pkg",
    "pkg_ambient_isotype": "ambient_isotype_pkg",
    "tuned_totalvi": "totalvi_tuned",
}
# The old pkg_ambient fits were built without isotype_names. "ambient" does not use them in training (patch_check/result.tsv);
# its native.parquet keeps the isotype columns. Set True to link those fits all the same.
ACCEPT_MISSING_ISOTYPE_NAMES = False


def same(a, b):
    """Equality of two stored model arguments, ambient profiles included."""
    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        return all(same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def main():
    """Check and link every old fit."""
    clone = PKG / FROZEN["package_sha"]
    if subprocess.check_output(["git", "-C", clone, "status", "--porcelain", "src"]):
        raise ValueError(f"{clone} is not clean")
    sys.modules["mrtotalvi"], sys.modules["mrtotalvi._ambient"] = (
        hdprovi,
        hdprovi._ambient,
    )
    spec = importlib.util.spec_from_file_location("old_fit", OLD / "01_fit.py")
    old_fit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_fit)

    for key, ambient_path in AMBIENT.items():
        data_path = BENCH / FROZEN["data"][key]["path"]
        data_sha, ambient_sha = sha256(data_path), sha256(ambient_path)
        frozen = (FROZEN["data"][key]["sha256"], FROZEN["data"][key]["ambient_sha256"])
        if (data_sha, ambient_sha) != frozen:
            raise ValueError(f"{key}: data or ambient file differs from frozen.yaml")
        adata = ad.read_h5ad(data_path)
        hdprovi.HDProVI.setup_anndata(adata, **FROZEN["setup_anndata"])
        for old_arm, arm in ARM_MAP.items():
            fits = sorted((OLD / "fits" / old_arm / key).glob("s*/fit_info.json"))
            if not fits:
                continue
            # the arguments a new fit of this arm would store
            _, init = candidate_kwargs(arm, key, ambient_sha)
            model_kwargs = dict(init)
            if "ambient_profile" in init:
                model_kwargs["ambient_profile"] = pickle.loads(ambient_path.read_bytes())
            expected = hdprovi.HDProVI(adata, sample_key="sample", **model_kwargs).init_params_
            for info_path in fits:
                source = info_path.parent
                old = json.loads(info_path.read_text())
                label = f"{old_arm}/{key}/{source.name} -> {arm}"
                stored = torch.load(source / "model/model.pt", map_location="cpu", weights_only=False)["attr_dict"]
                differ = []
                for part in ("non_kwargs", "kwargs"):
                    now, then = expected[part], stored["init_params_"][part]
                    for name in now.keys() | then.keys():
                        a, b = now.get(name), then.get(name)
                        # the model builds a mask from isotype_names: order is free
                        if name == "isotype_names" and a and b:
                            a, b = sorted(a), sorted(b)
                        if not same(a, b):
                            differ.append(name)
                setup = stored["registry_"]["setup_args"]
                differ += [f"setup {k}" for k, v in FROZEN["setup_anndata"].items() if setup[k] != v]
                if old_fit.ARMS[old_arm][2] != FROZEN["train_kwargs"]:
                    differ.append("train_kwargs")
                if old["hdprovi_file"] != str(clone / "src/hdprovi/__init__.py"):
                    differ.append("package")
                if old["n_cells"] != adata.n_obs:
                    differ.append("n_cells")
                accepted = ACCEPT_MISSING_ISOTYPE_NAMES and old_arm == "pkg_ambient" and differ == ["isotype_names"]
                if differ and not accepted:
                    print(f"skipped  {label}: differs in {sorted(differ)}")
                    continue

                out = WORK / "fits" / arm / key / source.name
                if out.exists():
                    print(f"exists   {label}")
                    continue
                if accepted:  # record what was fitted, not what fit.py would pass
                    del init["isotype_names"]
                history = pd.read_csv(source / "history.tsv", sep="\t", index_col=0)
                out.mkdir(parents=True)
                for name in ("native.parquet", "latent_u.parquet", "history.tsv"):
                    (out / name).symlink_to(source / name)
                (out / "model").symlink_to(source / "model", target_is_directory=True)
                info = {
                    "run_id": FROZEN["run_id"],
                    "arm": arm,
                    "dataset": key,
                    "seed": old["seed"],
                    "package_sha": FROZEN["package_sha"],
                    "config_sha": config_sha(init, FROZEN["train_kwargs"]),
                    "patch_sha256": None,
                    "init_kwargs": init,
                    "train_kwargs": FROZEN["train_kwargs"],
                    "epochs": old["epochs"],
                    "final_kl_weight": old["final_kl_weight"],
                    "minutes": old["minutes"],
                    "n_cells": old["n_cells"],
                    "z_donor_slope": None,
                    "residual_share": float(history["residual_share_validation"].dropna().iloc[-1]),
                    "package_file": old["hdprovi_file"],
                    "data_sha256": data_sha,
                    "ambient_sha256": ambient_sha if "ambient_profile" in init else None,
                    "linked_from": str(source),
                    "smoke": False,
                }
                (out / "fit_info.json").write_text(json.dumps(info, indent=1))
                print(f"linked   {label}")


if __name__ == "__main__":
    main()
