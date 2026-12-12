"""Legacy checkpoint unpickle aliases and v2.0 sidecar serialization helpers."""

from __future__ import annotations

import importlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from hdprovi._constants import CHECKPOINT_VERSION
from hdprovi._exceptions import CheckpointMigrationError, FeatureMismatchError
from hdprovi.preprocessing._ambient import AmbientProfile
from hdprovi.preprocessing._digest import feature_digest

# Checkpoints written before the package rename record this class name.
_LEGACY_MODEL_NAMES: tuple[str, ...] = ("MrTotalVI",)
# Checkpoints written before the package rename pickle classes under this root package.
_LEGACY_MODULE_NAMES: tuple[str, ...] = ("mrtotalvi",)

META_FILENAME = "hdprovi_meta.json"
AMBIENT_FILENAME = "ambient_profile.json"
MASK_FILENAME = "sample_protein_mask.npz"

_FLAT_V1_SUBMODULE_MAP: dict[str, str] = {
    "_ambient": "hdprovi.preprocessing._ambient",
    "_components": "hdprovi.module._components",
    "_counterfactual": "hdprovi.model._counterfactual",
    "_gloscope": "hdprovi.model._cohort",
    "_model": "hdprovi.model._hdprovi",
    "_module": "hdprovi.module._hdprovae",
    "_seed": "hdprovi._ensemble",
    "_stats": "hdprovi.model._cohort",
}


@contextmanager
def _legacy_module_aliases():
    """Temporarily map pre-rename (``mrtotalvi.*``) and v1.0 flat module paths during unpickling.

    Every alias injected into ``sys.modules`` is removed cleanly on exit so no stale
    namespace entries remain after :meth:`~hdprovi.HDProVI.load`.
    """
    added: list[str] = []

    def _register(alias: str, target_module: Any) -> None:
        if alias not in sys.modules:
            sys.modules[alias] = target_module
            added.append(alias)

    # 1. Alias v1.0 flat module paths under both hdprovi.* and mrtotalvi.*
    for flat_name, v2_path in _FLAT_V1_SUBMODULE_MAP.items():
        mod = sys.modules.get(v2_path)
        if mod is None:
            mod = importlib.import_module(v2_path)
        _register(f"hdprovi.{flat_name}", mod)
        for legacy in _LEGACY_MODULE_NAMES:
            _register(f"{legacy}.{flat_name}", mod)

    # 2. Alias all currently loaded hdprovi.* modules under mrtotalvi.*
    for legacy in _LEGACY_MODULE_NAMES:
        for name, module in list(sys.modules.items()):
            if name == "hdprovi" or name.startswith("hdprovi."):
                alias = legacy + name[len("hdprovi") :]
                _register(alias, module)

    try:
        yield
    finally:
        for alias in added:
            sys.modules.pop(alias, None)


def _prefixed_path(dir_path: str | Path, filename: str, prefix: str | None = None) -> Path:
    base = Path(dir_path)
    return base / f"{prefix or ''}{filename}"


def write_v2_sidecars(
    dir_path: str | Path,
    *,
    prefix: str | None = None,
    protein_names: list[str],
    gene_names: list[str],
    sample_names: list[str],
    protein_noise_model: str,
    isotype_names: list[str] | None,
    ambient_profile: AmbientProfile | None,
    sample_protein_mask: np.ndarray,
) -> None:
    """Write v2.0 checkpoint metadata, ambient profile JSON, and sample-protein mask NPZ."""
    meta_path = _prefixed_path(dir_path, META_FILENAME, prefix)
    meta = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "protein_names": list(protein_names),
        "protein_feature_digest": feature_digest(protein_names),
        "gene_names": list(gene_names),
        "gene_feature_digest": feature_digest(gene_names),
        "sample_names": list(sample_names),
        "protein_noise_model": str(protein_noise_model),
        "isotype_names": None if isotype_names is None else list(isotype_names),
        "has_ambient_profile": ambient_profile is not None,
        "ambient_index_key": None if ambient_profile is None else ambient_profile.index_key,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    ambient_path = _prefixed_path(dir_path, AMBIENT_FILENAME, prefix)
    if ambient_profile is not None:
        ambient_path.write_text(
            json.dumps(ambient_profile.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    elif ambient_path.exists():
        ambient_path.unlink()

    mask_path = _prefixed_path(dir_path, MASK_FILENAME, prefix)
    mask_arr = np.asarray(sample_protein_mask, dtype=bool)
    np.savez_compressed(
        mask_path,
        mask=mask_arr,
        sample_names=np.asarray(sample_names, dtype=object),
        protein_names=np.asarray(protein_names, dtype=object),
    )


def read_v2_sidecars(
    dir_path: str | Path,
    *,
    prefix: str | None = None,
) -> tuple[dict[str, Any] | None, AmbientProfile | None, np.ndarray | None]:
    """Read v2.0 sidecar files if present; returns ``(None, None, None)`` for legacy v1.0 saves."""
    meta_path = _prefixed_path(dir_path, META_FILENAME, prefix)
    if not meta_path.exists():
        return None, None, None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    version = str(meta.get("checkpoint_version", ""))
    if not version.startswith("2."):
        raise CheckpointMigrationError(f"Unsupported HDProVI checkpoint_version={version!r} in {meta_path}.")

    protein_names = [str(n) for n in meta.get("protein_names", [])]
    expected_digest = meta.get("protein_feature_digest")
    if expected_digest is not None and feature_digest(protein_names) != expected_digest:
        raise FeatureMismatchError("Corrupted hdprovi_meta.json: protein_feature_digest disagrees with protein_names.")

    ambient_profile: AmbientProfile | None = None
    ambient_path = _prefixed_path(dir_path, AMBIENT_FILENAME, prefix)
    if ambient_path.exists():
        ambient_profile = AmbientProfile.from_dict(json.loads(ambient_path.read_text(encoding="utf-8")))

    mask: np.ndarray | None = None
    mask_path = _prefixed_path(dir_path, MASK_FILENAME, prefix)
    if mask_path.exists():
        with np.load(mask_path, allow_pickle=True) as npz:
            mask = np.asarray(npz["mask"], dtype=bool)

    return meta, ambient_profile, mask


__all__ = [
    "AMBIENT_FILENAME",
    "MASK_FILENAME",
    "META_FILENAME",
    "_LEGACY_MODEL_NAMES",
    "_LEGACY_MODULE_NAMES",
    "_legacy_module_aliases",
    "read_v2_sidecars",
    "write_v2_sidecars",
]
