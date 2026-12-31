"""Checkpoint sidecar serialization and v2.x default-checkpoint compatibility helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from hdprovi._constants import CHECKPOINT_VERSION
from hdprovi._exceptions import FeatureMismatchError
from hdprovi.preprocessing._ambient import AmbientProfile
from hdprovi.preprocessing._digest import feature_digest
from hdprovi.preprocessing._rna_ambient import RnaAmbientProfile

META_FILENAME = "hdprovi_meta.json"
AMBIENT_FILENAME = "ambient_profile.json"
RNA_AMBIENT_FILENAME = "rna_ambient_profile.json"
MASK_FILENAME = "sample_protein_mask.npz"
REF_U_FILENAME = "ref_u_posterior.npy"
HUB_SIDECAR_ATTR = "hdprovi_hub_sidecars_"

# Constructor kwargs removed in v3.0.0 and their accepted v2.x default values.
# When loading a v2.x checkpoint, entries whose saved value matches one of these
# defaults are stripped cleanly so v2.x default checkpoints load seamlessly.
# Non-default values raise an informative ValueError.
REMOVED_V2_INIT_DEFAULTS: dict[str, tuple[Any, ...]] = {
    "u_prior_mixture": (None, True, False),
    "spec_defaults": (None, True),
    "hierarchy_mode": ("legacy",),
    "u_encoder_mode": ("sample_conditioned",),
    "residual_prior_mode": ("raw_mean",),
    "z_u_prior": (True,),
    "z_u_prior_scale": (0.0,),
    "u_prior_scale": (0.0,),
    "learn_z_u_prior_scale": (False,),
    "use_map": (True,),
    "scale_observations": (False,),
    "kl_u_weight": (1.0,),
    "kl_z_weight": (1.0,),
    "anneal_protein_likelihood": (True,),
    "protein_likelihood_weight": (1.0,),
    "u_prior_supervision": (None, "none"),
    "u_prior_label_weight": (0.0,),
    "u_prior_init_seed": (0,),
    "init_prior_from_data": (False,),
    "freeze_prior_after_init": (False,),
    "protein_background_source": ("z",),
    "ambient_efficiency": (None, "scaled"),
    "u_invariance_weight": (0.0,),
    "u_invariance_mode": ("counterfactual",),
}

# Settled internal architecture/prior/regularization hyperparameters locked in HDProVI v3.0+.
# Direct callers of HDProVI(...) cannot override these; HDProVI.load() and load_query_data()
# restore any saved values from v2.x/v3.0 checkpoints cleanly while _LOADING_CHECKPOINT is True.
LOCKED_INTERNAL_INIT_DEFAULTS: dict[str, Any] = {
    "u_prior": "mog",
    "u_prior_mixture_k": 20,
    "qz_kwargs": None,
    "qu_kwargs": None,
    "use_batch_norm": "none",
    "use_layer_norm": "both",
    "ambient_burden_prior": None,
    "background_mixing_reg": 1e-3,
    "nonspecific_nonnegative": False,
    "nonspecific_isotype_reg": 0.0,
    "protein_dropout_rate": 0.15,
    "scale_global_priors_by_n_obs": True,
    "efficiency_prior_mode": "hierarchical",
    "fore_scale_min_margin": 0.3,
    "nuisance_ortho_reg": None,
    "rna_ambient_prior_sd": 0.5,
}


def extract_locked_init_params(
    kwargs: dict[str, Any],
    *,
    loading_checkpoint: bool,
) -> dict[str, Any]:
    """Extract settled internal init parameters during checkpoint load, or reject direct callers."""
    present = [k for k in LOCKED_INTERNAL_INIT_DEFAULTS if k in kwargs]
    if present and not loading_checkpoint:
        raise TypeError(
            f"HDProVI.__init__() got internal locked keyword argument(s) {sorted(present)}. "
            "These hyperparameters are locked to their benchmarked defaults in HDProVI."
        )
    resolved = dict(LOCKED_INTERNAL_INIT_DEFAULTS)
    for k in present:
        resolved[k] = kwargs.pop(k)
    return resolved


def _matches_default(val: Any, allowed: tuple[Any, ...]) -> bool:
    """Compare a saved kwarg against allowed defaults without Python's bool/int equality trap."""
    for candidate in allowed:
        if isinstance(val, bool) != isinstance(candidate, bool):
            continue
        if val == candidate:
            return True
    return False


def _parse_checkpoint_version(version: Any, *, path: Path | None = None) -> tuple[int, ...]:
    """Parse dotted numeric checkpoint versions such as ``'2.0'``, ``'3.0'``, or ``'4.1'``."""
    if not isinstance(version, str) or not version.strip():
        loc = f" in {path}" if path is not None else ""
        raise ValueError(f"Unsupported HDProVI checkpoint_version={version!r}{loc}.")
    parts = version.strip().split(".")
    if len(parts) < 2 or not all(p.isdigit() for p in parts):
        loc = f" in {path}" if path is not None else ""
        raise ValueError(f"Unsupported HDProVI checkpoint_version={version!r}{loc}.")
    return tuple(int(p) for p in parts)


def strip_removed_v2_init_params(
    kwargs: dict[str, Any],
    *,
    loading_checkpoint: bool,
    u_prior: str = "mog",
) -> list[str]:
    """Validate and strip v2.x init kwargs removed in v3.0.0.

    Outside checkpoint loading, any removed parameter raises :class:`TypeError`.
    During checkpoint loading, default-valued v2.x parameters are removed cleanly;
    non-default removed modes (such as ``hierarchy_mode='centered_v2'``) raise
    :class:`ValueError`.
    """
    present = [k for k in REMOVED_V2_INIT_DEFAULTS if k in kwargs]
    if not present:
        return []
    if not loading_checkpoint:
        raise TypeError(
            f"HDProVI.__init__() got removed v2.x keyword argument(s) {sorted(present)}. "
            "These options were removed in HDProVI v3.0.0."
        )
    incompatible: list[str] = []
    for k in present:
        val = kwargs.pop(k)
        if k == "u_prior_mixture" and val is not None:
            if not isinstance(val, bool) or val != (u_prior != "standard"):
                incompatible.append(f"{k}={val!r} (with u_prior={u_prior!r})")
            continue
        if not _matches_default(val, REMOVED_V2_INIT_DEFAULTS[k]):
            incompatible.append(f"{k}={val!r}")
    if incompatible:
        raise ValueError(
            "This v2.x checkpoint used non-default option(s) removed in HDProVI v3.0.0: "
            f"{', '.join(incompatible)}. Train a new model with v3.0.0 or load with v2.x."
        )
    return present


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
    sample_protein_mask: np.ndarray | None,
    query_surgery: dict[str, Any] | None = None,
    rna_ambient_profile: RnaAmbientProfile | None = None,
) -> None:
    """Write checkpoint metadata, ambient profile JSON(s), and sample-protein mask NPZ."""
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
        "has_rna_ambient_profile": rna_ambient_profile is not None,
        "rna_ambient_index_key": None if rna_ambient_profile is None else rna_ambient_profile.index_key,
        "query_surgery": query_surgery,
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

    rna_ambient_path = _prefixed_path(dir_path, RNA_AMBIENT_FILENAME, prefix)
    if rna_ambient_profile is not None:
        rna_ambient_path.write_text(
            json.dumps(rna_ambient_profile.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
    elif rna_ambient_path.exists():
        rna_ambient_path.unlink()

    mask_path = _prefixed_path(dir_path, MASK_FILENAME, prefix)
    if sample_protein_mask is None:
        mask_path.unlink(missing_ok=True)
        return
    mask_arr = np.asarray(sample_protein_mask, dtype=bool)
    np.savez_compressed(
        mask_path,
        mask=mask_arr,
        sample_names=np.asarray([str(s) for s in sample_names], dtype=str),
        protein_names=np.asarray([str(p) for p in protein_names], dtype=str),
    )


def read_v2_sidecars(
    dir_path: str | Path,
    *,
    prefix: str | None = None,
) -> tuple[dict[str, Any] | None, AmbientProfile | None, np.ndarray | None]:
    """Read checkpoint sidecar files if present; returns ``(None, None, None)`` if absent."""
    meta_path = _prefixed_path(dir_path, META_FILENAME, prefix)
    if not meta_path.exists():
        return None, None, None

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Corrupted {meta_path}: expected a JSON object, got {type(meta).__name__}.")
    ver_tuple = _parse_checkpoint_version(meta.get("checkpoint_version"), path=meta_path)
    if ver_tuple[0] not in (2, 3, 4):
        raise ValueError(f"Unsupported HDProVI checkpoint_version={meta.get('checkpoint_version')!r} in {meta_path}.")

    protein_names = [str(n) for n in meta.get("protein_names", [])]
    expected_digest = meta.get("protein_feature_digest")
    if expected_digest is not None and feature_digest(protein_names) != expected_digest:
        raise FeatureMismatchError("Corrupted hdprovi_meta.json: protein_feature_digest disagrees with protein_names.")
    gene_names = [str(n) for n in meta.get("gene_names", [])]
    expected_gene_digest = meta.get("gene_feature_digest")
    if expected_gene_digest is not None and feature_digest(gene_names) != expected_gene_digest:
        raise FeatureMismatchError("Corrupted hdprovi_meta.json: gene_feature_digest disagrees with gene_names.")

    ambient_profile: AmbientProfile | None = None
    ambient_path = _prefixed_path(dir_path, AMBIENT_FILENAME, prefix)
    has_amb_flag = meta.get("has_ambient_profile")
    if has_amb_flag is True and not ambient_path.exists():
        raise FileNotFoundError(
            f"{meta_path.name} declares has_ambient_profile=True, but {ambient_path.name} is missing."
        )
    if has_amb_flag is False and ambient_path.exists():
        raise ValueError(f"{meta_path.name} declares has_ambient_profile=False, but stale {ambient_path.name} exists.")
    if ambient_path.exists():
        raw_amb = json.loads(ambient_path.read_text(encoding="utf-8"))
        if not isinstance(raw_amb, dict):
            raise ValueError(f"Corrupted {ambient_path}: expected a JSON object, got {type(raw_amb).__name__}.")
        ambient_profile = AmbientProfile.from_dict(raw_amb)

    mask: np.ndarray | None = None
    mask_path = _prefixed_path(dir_path, MASK_FILENAME, prefix)
    if mask_path.exists():
        meta_samples = [str(s) for s in meta.get("sample_names", [])]
        expected_shape = (len(meta_samples), len(protein_names))
        with np.load(mask_path, allow_pickle=False) as npz:
            mask = np.asarray(npz["mask"], dtype=bool)
            if mask.ndim != 2 or mask.shape != expected_shape:
                raise FeatureMismatchError(
                    f"Corrupted {mask_path.name}: mask shape {mask.shape} disagrees with "
                    f"{meta_path.name} expected shape {expected_shape}."
                )
            if "sample_names" in npz.files:
                npz_samples = [str(s) for s in npz["sample_names"].tolist()]
                if npz_samples != meta_samples:
                    raise FeatureMismatchError(
                        f"Corrupted {mask_path.name}: sample_names disagree with {meta_path.name}."
                    )
            if "protein_names" in npz.files:
                npz_prots = [str(p) for p in npz["protein_names"].tolist()]
                if npz_prots != protein_names:
                    raise FeatureMismatchError(
                        f"Corrupted {mask_path.name}: protein_names disagree with {meta_path.name}."
                    )

    return meta, ambient_profile, mask


def read_rna_ambient_sidecar(
    dir_path: str | Path,
    *,
    prefix: str | None = None,
) -> RnaAmbientProfile | None:
    """Read optional RNA ambient profile sidecar if present; returns ``None`` otherwise."""
    meta_path = _prefixed_path(dir_path, META_FILENAME, prefix)
    rna_ambient_path = _prefixed_path(dir_path, RNA_AMBIENT_FILENAME, prefix)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Corrupted {meta_path}: expected a JSON object, got {type(meta).__name__}.")
        has_rna_flag = meta.get("has_rna_ambient_profile")
        if has_rna_flag is True and not rna_ambient_path.exists():
            raise FileNotFoundError(
                f"{meta_path.name} declares has_rna_ambient_profile=True, but {rna_ambient_path.name} is missing."
            )
        if has_rna_flag is False and rna_ambient_path.exists():
            raise ValueError(
                f"{meta_path.name} declares has_rna_ambient_profile=False, but stale {rna_ambient_path.name} exists."
            )
    if not rna_ambient_path.exists():
        return None
    raw_rna = json.loads(rna_ambient_path.read_text(encoding="utf-8"))
    if not isinstance(raw_rna, dict):
        raise ValueError(f"Corrupted {rna_ambient_path}: expected a JSON object, got {type(raw_rna).__name__}.")
    return RnaAmbientProfile.from_dict(raw_rna)


def build_hub_sidecar_bundle(
    *,
    protein_names: list[str],
    gene_names: list[str],
    sample_names: list[str],
    protein_noise_model: str,
    isotype_names: list[str] | None,
    ambient_profile: AmbientProfile | None,
    sample_protein_mask: np.ndarray | None,
    query_surgery: dict[str, Any] | None = None,
    rna_ambient_profile: RnaAmbientProfile | None = None,
) -> dict[str, Any]:
    """Build an in-checkpoint sidecar mirror stored inside ``model.pt`` for ``scvi.hub`` safety."""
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
        "has_rna_ambient_profile": rna_ambient_profile is not None,
        "rna_ambient_index_key": None if rna_ambient_profile is None else rna_ambient_profile.index_key,
        "query_surgery": query_surgery,
    }
    return {
        "meta": meta,
        "ambient_profile": None if ambient_profile is None else ambient_profile.to_dict(),
        "rna_ambient_profile": None if rna_ambient_profile is None else rna_ambient_profile.to_dict(),
        "sample_protein_mask": (
            None if sample_protein_mask is None else np.asarray(sample_protein_mask, dtype=bool).copy()
        ),
    }


def unpack_hub_sidecar_bundle(
    bundle: Any,
) -> tuple[dict[str, Any] | None, AmbientProfile | None, np.ndarray | None, RnaAmbientProfile | None]:
    """Unpack and validate an in-checkpoint sidecar mirror created by :func:`build_hub_sidecar_bundle`."""
    if not isinstance(bundle, dict) or not isinstance(bundle.get("meta"), dict):
        return None, None, None, None
    meta = dict(bundle["meta"])
    ver_tuple = _parse_checkpoint_version(meta.get("checkpoint_version"))
    if ver_tuple[0] not in (2, 3, 4):
        raise ValueError(f"Unsupported embedded HDProVI checkpoint_version={meta.get('checkpoint_version')!r}.")
    protein_names = [str(n) for n in meta.get("protein_names", [])]
    expected_digest = meta.get("protein_feature_digest")
    if expected_digest is not None and feature_digest(protein_names) != expected_digest:
        raise FeatureMismatchError("Corrupted embedded sidecar: protein_feature_digest disagrees with protein_names.")
    gene_names = [str(n) for n in meta.get("gene_names", [])]
    expected_gene_digest = meta.get("gene_feature_digest")
    if expected_gene_digest is not None and feature_digest(gene_names) != expected_gene_digest:
        raise FeatureMismatchError("Corrupted embedded sidecar: gene_feature_digest disagrees with gene_names.")

    raw_amb = bundle.get("ambient_profile")
    ambient_profile = AmbientProfile.from_dict(raw_amb) if isinstance(raw_amb, dict) else None
    raw_rna = bundle.get("rna_ambient_profile")
    rna_ambient_profile = RnaAmbientProfile.from_dict(raw_rna) if isinstance(raw_rna, dict) else None

    raw_mask = bundle.get("sample_protein_mask")
    mask: np.ndarray | None = None
    if raw_mask is not None:
        meta_samples = [str(s) for s in meta.get("sample_names", [])]
        expected_shape = (len(meta_samples), len(protein_names))
        mask = np.asarray(raw_mask, dtype=bool)
        if mask.ndim != 2 or mask.shape != expected_shape:
            raise FeatureMismatchError(
                f"Corrupted embedded sidecar mask shape {mask.shape}; expected {expected_shape}."
            )
    return meta, ambient_profile, mask, rna_ambient_profile


__all__ = [
    "AMBIENT_FILENAME",
    "HUB_SIDECAR_ATTR",
    "LOCKED_INTERNAL_INIT_DEFAULTS",
    "MASK_FILENAME",
    "META_FILENAME",
    "REF_U_FILENAME",
    "REMOVED_V2_INIT_DEFAULTS",
    "RNA_AMBIENT_FILENAME",
    "build_hub_sidecar_bundle",
    "extract_locked_init_params",
    "read_rna_ambient_sidecar",
    "read_v2_sidecars",
    "strip_removed_v2_init_params",
    "unpack_hub_sidecar_bundle",
    "write_v2_sidecars",
]
