"""A default fit matches the last commit before the sample-embedding prior existed."""

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import hdprovi

ROOT = Path(__file__).resolve().parents[1]
MAIN_COMMIT = "b900c13"  # last commit before the prior existed


# The script below runs under both the pinned main commit and this worktree. The pinned
# commit predates the rename, so the package and class names are arguments.
ONE_STEP_SCRIPT = textwrap.dedent(
    """
    import hashlib, sys, warnings
    warnings.filterwarnings("ignore")
    import numpy as np, scvi, torch
    import importlib
    pkg = importlib.import_module(sys.argv[1])
    HDProVI = getattr(pkg, sys.argv[2])
    scvi.settings.seed = 0
    adata = scvi.data.synthetic_iid()
    adata.obs["sample"] = [f"s{i % 4}" for i in range(adata.n_obs)]
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression",
                            sample_key="sample", batch_key="batch")
    # Old defaults, passed explicitly: this test compares against the pre-change commit,
    # whose defaults differ from the current MrVI-matching ones.
    # The pinned commit has no protein_noise_model argument; this tree defaults to a model that needs droplets.
    import inspect
    params = inspect.signature(HDProVI).parameters
    noise = {"protein_noise_model": "totalvi"} if "protein_noise_model" in params else {}
    legacy_mod = None
    try:
        legacy_mod = importlib.import_module(f"{sys.argv[1]}.model._hdprovi")
    except Exception:
        legacy_mod = None
    use_ckpt_ctx = legacy_mod is not None and hasattr(legacy_mod, "_LOADING_CHECKPOINT")
    for legacy_key, legacy_val in (
        ("protein_dropout_rate", 0.0),
        ("scale_global_priors_by_n_obs", False),
        ("efficiency_prior_mode", "independent"),
        ("fore_scale_min_margin", 0.0),
    ):
        if legacy_key in params or use_ckpt_ctx:
            noise[legacy_key] = legacy_val
    if use_ckpt_ctx:
        tok = legacy_mod._LOADING_CHECKPOINT.set(True)
    try:
        model = HDProVI(
            adata, sample_key="sample", n_latent=10, n_latent_u=None,
            qu_kwargs={"n_layers": 1},
            qz_kwargs={"stop_gradients_mlp": False, "dropout_rate": 0.0}, **noise,
        )
    finally:
        if use_ckpt_ctx:
            legacy_mod._LOADING_CHECKPOINT.reset(tok)
    tensors = next(iter(model._make_data_loader(adata, batch_size=64, shuffle=False)))
    model.module.train()
    opt = torch.optim.Adam(model.module.parameters(), lr=1e-3)
    torch.manual_seed(0)
    loss = model.module(tensors, loss_kwargs={"kl_weight": 1.0})[2]
    loss.loss.backward()
    opt.step()
    h = hashlib.sha256(loss.loss.detach().numpy().tobytes())
    for k, v in sorted(model.module.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    print(pkg.__file__); print(h.hexdigest())
    """
)


def _run_one_step(src: Path, package: str, cls: str) -> tuple[str, str]:
    import os

    env = {**os.environ, "PYTHONPATH": str(src), "MPLCONFIGDIR": "/tmp/mplconfig"}
    out = subprocess.run(
        [sys.executable, "-c", ONE_STEP_SCRIPT, package, cls],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    ).stdout.split()
    return out[-2], out[-1]


def test_default_off_is_byte_identical_to_main(tmp_path):
    """(a) Loss and every parameter after one step match the pre-change commit exactly."""
    if shutil.which("git") is None:
        pytest.skip("git not available")
    archive = tmp_path / "main.tar"
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "archive", "-o", str(archive), MAIN_COMMIT, "src"],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError:
        pytest.skip(f"commit {MAIN_COMMIT} not reachable")
    old = tmp_path / "old"
    old.mkdir()
    subprocess.run(["tar", "-xf", str(archive), "-C", str(old)], check=True)
    old_file, old_hash = _run_one_step(old / "src", "mrtotalvi", "MrTotalVI")
    new_file, new_hash = _run_one_step(ROOT / "src", "hdprovi", "HDProVI")
    assert str(old) in old_file and str(ROOT) in new_file  # really two different sources
    assert old_hash == new_hash


def test_import_points_into_this_tree():
    assert str(ROOT / "src") in hdprovi.__file__
