"""Legacy checkpoint unpickle aliases and v2.0 sidecar serialization helpers."""

from __future__ import annotations

import importlib
import json
import shutil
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
REF_U_FILENAME = "ref_u_posterior.npy"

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


def _unknown_init_options(init_params: Any) -> list[str]:
    """Saved constructor options that no HDProVI, TOTALVI, HDProVAE or TOTALVAE constructor accepts any more."""
    import inspect

    from scvi.model import TOTALVI
    from scvi.module import TOTALVAE

    from hdprovi.model._hdprovi import HDProVI
    from hdprovi.module._hdprovae import HDProVAE

    if not isinstance(init_params, dict):
        return []
    owners = (HDProVI, TOTALVI, HDProVAE, TOTALVAE)
    accepted = {name for cls in owners for name in inspect.signature(cls.__init__).parameters}
    saved = list(init_params.get("non_kwargs") or {})
    for group in (init_params.get("kwargs") or {}).values():
        if isinstance(group, dict):
            saved.extend(group)
    return sorted(set(saved) - accepted)


def _removed_options_message(removed: list[str]) -> str:
    return (
        f"This checkpoint was saved with options this version no longer has: {removed}. It comes from a "
        "pre-release build (for example 1.0.0rc1); 1.0.0 removed these options, so the model cannot be "
        "loaded or converted. Train it again with this version."
    )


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
    gene_names = [str(n) for n in meta.get("gene_names", [])]
    expected_gene_digest = meta.get("gene_feature_digest")
    if expected_gene_digest is not None and feature_digest(gene_names) != expected_gene_digest:
        raise FeatureMismatchError("Corrupted hdprovi_meta.json: gene_feature_digest disagrees with gene_names.")

    ambient_profile: AmbientProfile | None = None
    ambient_path = _prefixed_path(dir_path, AMBIENT_FILENAME, prefix)
    if ambient_path.exists():
        ambient_profile = AmbientProfile.from_dict(json.loads(ambient_path.read_text(encoding="utf-8")))

    mask: np.ndarray | None = None
    mask_path = _prefixed_path(dir_path, MASK_FILENAME, prefix)
    if mask_path.exists():
        with np.load(mask_path, allow_pickle=False) as npz:
            mask = np.asarray(npz["mask"], dtype=bool)

    return meta, ambient_profile, mask


def _check_profile_matches_buffer(
    profile: AmbientProfile, buffer: Any, protein_names: list[str], sample_names: list[str], sample_key: str
) -> None:
    """Raise unless ``profile`` gives the ambient rows the checkpoint's weights were trained with."""
    saved = np.atleast_2d(np.asarray(buffer.detach().cpu().numpy() if hasattr(buffer, "detach") else buffer))
    try:
        aligned = profile.align_to_features(protein_names)
        if aligned.index_key in ("sample", sample_key) and aligned.index is not None:
            rows = aligned.align_to_samples(sample_names)
        else:
            rows = np.atleast_2d(aligned.profile)
    except (ValueError, KeyError) as exc:
        raise CheckpointMigrationError(
            f"The supplied ambient_profile does not fit this checkpoint ({exc}); the model was trained with the "
            "ambient profile saved in its weights. Convert without ambient_profile= to keep it."
        ) from exc
    rows = rows / np.clip(rows.sum(axis=1, keepdims=True), 1e-12, None)
    if rows.shape != saved.shape or not np.allclose(rows, saved, rtol=1e-5, atol=1e-6):
        raise CheckpointMigrationError(
            f"The supplied ambient_profile (rows {rows.shape}) differs from the one the model was trained with "
            f"(saved in its weights, rows {saved.shape}). Replacing it would make the weights and the profile "
            "disagree, so the folder could not load or would decode with the old profile. Convert without "
            "ambient_profile= to keep the trained one; ambient_profile= only fills a checkpoint that lacks one."
        )


def convert_legacy_save(
    legacy_dir: str | Path,
    output_dir: str | Path,
    *,
    prefix: str | None = None,
    ambient_profile: AmbientProfile | None = None,
    sample_protein_mask: np.ndarray | None = None,
    overwrite: bool = False,
) -> Path:
    """Migrate a ``v1.0`` or pre-rename ``MrTotalVI`` checkpoint folder into ``v2.0`` format.

    Reads the legacy ``model.pt`` under :func:`_legacy_module_aliases`, validates that the
    checkpoint contains compatible ``HDProVI``/``MrTotalVI`` state, normalizes class/module
    metadata, and writes a clean ``v2.0`` folder with ``model.pt``, ``hdprovi_meta.json``,
    ``sample_protein_mask.npz``, and optional ``ambient_profile.json``.

    ``ambient_profile`` only fills a checkpoint whose weights hold no ambient profile. A
    profile that differs from the one saved in the weights raises, because the weights were
    trained with it and the folder would decode with the old one or fail to load.

    Raises :class:`~hdprovi.CheckpointMigrationError` if the source directory is missing,
    corrupt, belongs to an incompatible model class, or stores constructor options that
    1.0.0 removed (pre-release builds such as 1.0.0rc1), which no version can load.
    """
    import torch

    src_dir = Path(legacy_dir)
    dst_dir = Path(output_dir)
    src_pt = _prefixed_path(src_dir, "model.pt", prefix)
    if not src_pt.exists():
        raise CheckpointMigrationError(f"Legacy checkpoint file not found: {src_pt}.")
    if dst_dir.exists() and any(dst_dir.iterdir()) and not overwrite:
        raise CheckpointMigrationError(
            f"Output directory {dst_dir} already exists and is non-empty; pass overwrite=True to replace."
        )

    try:
        with _legacy_module_aliases():
            payload = torch.load(src_pt, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise CheckpointMigrationError(f"Failed to load legacy checkpoint {src_pt}: {exc}") from exc

    if not isinstance(payload, dict) or "model_state_dict" not in payload or "attr_dict" not in payload:
        raise CheckpointMigrationError(
            f"Legacy checkpoint {src_pt} is missing required keys ('model_state_dict', 'attr_dict')."
        )

    attr_dict = payload["attr_dict"]
    registry = attr_dict.get("registry_")
    init_params = attr_dict.get("init_params_")
    if not isinstance(registry, dict) or not isinstance(init_params, dict):
        raise CheckpointMigrationError("Legacy checkpoint attr_dict is missing valid registry_ or init_params_.")

    model_name = str(registry.get("model_name", ""))
    allowed_names = {"HDProVI", *_LEGACY_MODEL_NAMES}
    if model_name and model_name not in allowed_names:
        raise CheckpointMigrationError(
            f"Unsupported legacy checkpoint model_name={model_name!r}; expected one of {sorted(allowed_names)}."
        )

    field_regs = registry.get("field_registries", {})
    if "proteins" not in field_regs or "sample" not in field_regs:
        raise CheckpointMigrationError(
            "Legacy checkpoint registry lacks required 'proteins' or 'sample' field registries."
        )
    removed = _unknown_init_options(init_params)
    if removed:
        raise CheckpointMigrationError(_removed_options_message(removed))

    protein_names = [str(n) for n in field_regs["proteins"]["state_registry"]["column_names"]]
    sample_names = [str(s) for s in field_regs["sample"]["state_registry"]["categorical_mapping"]]
    # the registry names the genes; a MuData checkpoint's var_names is keyed by modality
    var_names = field_regs.get("X", {}).get("state_registry", {}).get("column_names")
    if var_names is None:
        var_names = payload.get("var_names")
    gene_names = [str(g) for g in var_names] if var_names is not None else []

    non_kwargs = init_params.get("non_kwargs", {})
    protein_noise_model = str(non_kwargs.get("protein_noise_model", "totalvi"))
    isotype_names = non_kwargs.get("isotype_names")
    if isotype_names is not None:
        isotype_names = [str(x) for x in isotype_names]

    saved_buffer = payload["model_state_dict"].get("ambient_profile")
    _, src_sidecar_profile, _ = read_v2_sidecars(src_dir, prefix=prefix)
    same_as_saved = ambient_profile is not None and any(
        isinstance(saved, AmbientProfile) and ambient_profile == saved
        for saved in (src_sidecar_profile, (init_params.get("non_kwargs") or {}).get("ambient_profile"))
    )
    if ambient_profile is not None and saved_buffer is not None and not same_as_saved:
        sample_key = str(registry.get("setup_args", {}).get("sample_key") or "sample")
        _check_profile_matches_buffer(ambient_profile, saved_buffer, protein_names, sample_names, sample_key)

    resolved_ambient = ambient_profile
    if resolved_ambient is None:
        saved_amb = non_kwargs.get("ambient_profile")
        if isinstance(saved_amb, AmbientProfile):
            resolved_ambient = saved_amb
        elif (
            isinstance(saved_amb, dict) and saved_amb and all(isinstance(v, AmbientProfile) for v in saved_amb.values())
        ):
            # Convert per-batch dict to single multi-row AmbientProfile
            keys = sorted(saved_amb.keys(), key=str)
            parts = [saved_amb[k].align_to_features(protein_names) for k in keys]
            droplet_counts = (
                None
                if any(p.droplet_counts is None for p in parts)
                else np.stack([np.asarray(p.droplet_counts, dtype=np.float64) for p in parts])
            )
            n_empty_droplets = {str(k): int(p.n_cell_free) for k, p in zip(keys, parts, strict=True)}
            resolved_ambient = AmbientProfile(
                feature_names=protein_names,
                profile=np.stack([p.profile for p in parts]),
                log1p_mean=np.stack([p.log1p_mean for p in parts]),
                log1p_sd=np.stack([p.log1p_sd for p in parts]),
                dsb_log_mean=np.stack([p.dsb_log_mean for p in parts]),
                dsb_log_sd=np.stack([p.dsb_log_sd for p in parts]),
                n_cell_free=sum(p.n_cell_free for p in parts),
                settings={"migrated_from": str(src_dir)},
                droplet_counts=droplet_counts,
                index=tuple(str(k) for k in keys),
                index_key="batch",
                n_empty_droplets=n_empty_droplets,
            )

    src_meta, _, src_mask = read_v2_sidecars(src_dir, prefix=prefix)
    if sample_protein_mask is None:
        sample_protein_mask = src_mask
    if sample_protein_mask is not None:
        mask_arr = np.asarray(sample_protein_mask, dtype=bool)
        if mask_arr.shape != (len(sample_names), len(protein_names)):
            raise CheckpointMigrationError(
                f"sample_protein_mask shape {mask_arr.shape} does not match ({len(sample_names)}, {len(protein_names)})."
            )
    elif registry.get("setup_args", {}).get("modalities"):
        mask_arr = None  # a 1.0.0 MuData folder: load() reads the mask from the data, as for the source folder
    else:
        mask_arr = np.ones((len(sample_names), len(protein_names)), dtype=bool)

    # Normalize registry model_name to canonical HDProVI and sync resolved ambient profile
    migrated_payload = dict(payload)
    migrated_attr = dict(attr_dict)
    migrated_reg = dict(registry)
    migrated_reg["model_name"] = "HDProVI"
    # MuData folders re-saved by 2.0.0 stored scvi's transfer argument, which makes load() raise
    migrated_reg["setup_args"] = {k: v for k, v in registry.get("setup_args", {}).items() if k != "source_registry"}
    migrated_attr["registry_"] = migrated_reg
    # A per-batch dict stays in the checkpoint: __init__ indexes it by batch, a stacked profile it maps by sample.
    saved_per_batch = ambient_profile is None and isinstance(non_kwargs.get("ambient_profile"), dict)
    if resolved_ambient is not None and not saved_per_batch:
        migrated_init = dict(init_params)
        migrated_non_kwargs = dict(migrated_init.get("non_kwargs", {}))
        migrated_non_kwargs["ambient_profile"] = resolved_ambient
        migrated_init["non_kwargs"] = migrated_non_kwargs
        migrated_attr["init_params_"] = migrated_init
    migrated_payload["attr_dict"] = migrated_attr

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_pt = _prefixed_path(dst_dir, "model.pt", prefix)
    # the reference u belongs to the source model: carry it over, or remove another model's from dst_dir
    src_ref_u = _prefixed_path(src_dir, REF_U_FILENAME, prefix)
    dst_ref_u = _prefixed_path(dst_dir, REF_U_FILENAME, prefix)
    if not src_ref_u.exists():
        dst_ref_u.unlink(missing_ok=True)
    elif src_ref_u.resolve() != dst_ref_u.resolve():
        shutil.copy2(src_ref_u, dst_ref_u)
    torch.save(migrated_payload, dst_pt)

    for adata_name in ("adata.h5ad", "mdata.h5mu"):
        src_ad = _prefixed_path(src_dir, adata_name, prefix)
        dst_ad = _prefixed_path(dst_dir, adata_name, prefix)
        if src_ad.exists() and src_ad.resolve() != dst_ad.resolve():
            shutil.copy2(src_ad, dst_ad)

    write_v2_sidecars(
        dst_dir,
        prefix=prefix,
        protein_names=protein_names,
        gene_names=gene_names,
        sample_names=sample_names,
        protein_noise_model=protein_noise_model,
        isotype_names=isotype_names,
        ambient_profile=resolved_ambient,
        sample_protein_mask=mask_arr,
        query_surgery=(src_meta or {}).get("query_surgery"),
    )
    return dst_dir


__all__ = [
    "AMBIENT_FILENAME",
    "MASK_FILENAME",
    "REF_U_FILENAME",
    "META_FILENAME",
    "_LEGACY_MODEL_NAMES",
    "_LEGACY_MODULE_NAMES",
    "_legacy_module_aliases",
    "convert_legacy_save",
    "read_v2_sidecars",
    "write_v2_sidecars",
]
