"""Compatibility shim centralizing private ``scvi-tools`` imports.

``hdprovi`` currently pins ``scvi-tools>=1.5.2,<1.6`` because several model,
module, training-plan, and dataloader helpers rely on private ``scvi-tools``
internals. Centralizing those imports here gives us a single place to update
when upgrading to ``scvi-tools`` 1.6+ and surfaces clear diagnostics if an
upstream private symbol moves or is removed.
"""

from __future__ import annotations

import importlib
from typing import Any

import scvi

#: Mapping from re-exported symbol name to ordered ``(module_path, attr_name)``
#: candidates. Public locations are listed first where one already exists.
SCVI_COMPAT_CANDIDATES: dict[str, tuple[tuple[str, str], ...]] = {
    "TOTALVI": (
        ("scvi.model", "TOTALVI"),
        ("scvi.model._totalvi", "TOTALVI"),
    ),
    "TOTALVAE": (
        ("scvi.module", "TOTALVAE"),
        ("scvi.module._totalvae", "TOTALVAE"),
    ),
    "MODULE_KEYS": (
        ("scvi.module._constants", "MODULE_KEYS"),
        ("scvi.module", "MODULE_KEYS"),
    ),
    "MIN_VAR_NAME_RATIO": (
        ("scvi.model.base._archesmixin", "MIN_VAR_NAME_RATIO"),
        ("scvi.model.base", "MIN_VAR_NAME_RATIO"),
    ),
    "_load_saved_files": (
        ("scvi.model.base._save_load", "_load_saved_files"),
        ("scvi.model.base", "_load_saved_files"),
    ),
    "_check_if_view": (
        ("scvi.data._utils", "_check_if_view"),
        ("scvi.data", "_check_if_view"),
    ),
    "_get_batch_code_from_category": (
        ("scvi.model._utils", "_get_batch_code_from_category"),
        ("scvi.model", "_get_batch_code_from_category"),
    ),
    "_get_var_names_from_manager": (
        ("scvi.model._utils", "_get_var_names_from_manager"),
        ("scvi.model", "_get_var_names_from_manager"),
    ),
    "get_max_epochs_heuristic": (
        ("scvi.model._utils", "get_max_epochs_heuristic"),
        ("scvi.model", "get_max_epochs_heuristic"),
    ),
    "parse_device_args": (
        ("scvi.model._utils", "parse_device_args"),
        ("scvi.model", "parse_device_args"),
    ),
    "log_mixture_nb": (
        ("scvi.distributions._negative_binomial", "log_mixture_nb"),
        ("scvi.distributions", "log_mixture_nb"),
    ),
    "SimpleExperiment": (
        ("scvi.train._logger", "SimpleExperiment"),
        ("scvi.train", "SimpleExperiment"),
    ),
    "SimpleLogger": (
        ("scvi.train._logger", "SimpleLogger"),
        ("scvi.train", "SimpleLogger"),
    ),
    "_compute_kl_weight": (
        ("scvi.train._trainingplans", "_compute_kl_weight"),
        ("scvi.train", "_compute_kl_weight"),
    ),
}


def _resolve_scvi_symbol(
    symbol_name: str,
    candidates: tuple[tuple[str, str], ...],
) -> Any:
    """Resolve an ``scvi-tools`` symbol across candidate ``(module, attr)`` paths.

    Raises an informative :class:`ImportError` naming the installed
    ``scvi-tools`` version and attempted paths if none of the candidates exist.
    """
    errors: list[str] = []
    for module_path, attr_name in candidates:
        try:
            module = importlib.import_module(module_path)
            return getattr(module, attr_name)
        except (ImportError, AttributeError) as exc:
            errors.append(f"{module_path}.{attr_name} ({type(exc).__name__}: {exc})")

    scvi_version = getattr(scvi, "__version__", "unknown")
    attempted = "; ".join(errors)
    raise ImportError(
        f"Could not resolve required scvi-tools symbol {symbol_name!r} "
        f"with scvi-tools=={scvi_version}. "
        f"hdprovi supports scvi-tools>=1.5.2,<1.6; this private symbol may have "
        f"moved or been removed in a newer release. Attempted: {attempted}."
    )


TOTALVI = _resolve_scvi_symbol("TOTALVI", SCVI_COMPAT_CANDIDATES["TOTALVI"])
TOTALVAE = _resolve_scvi_symbol("TOTALVAE", SCVI_COMPAT_CANDIDATES["TOTALVAE"])
MODULE_KEYS = _resolve_scvi_symbol("MODULE_KEYS", SCVI_COMPAT_CANDIDATES["MODULE_KEYS"])
MIN_VAR_NAME_RATIO = _resolve_scvi_symbol("MIN_VAR_NAME_RATIO", SCVI_COMPAT_CANDIDATES["MIN_VAR_NAME_RATIO"])
_load_saved_files = _resolve_scvi_symbol("_load_saved_files", SCVI_COMPAT_CANDIDATES["_load_saved_files"])
_check_if_view = _resolve_scvi_symbol("_check_if_view", SCVI_COMPAT_CANDIDATES["_check_if_view"])
_get_batch_code_from_category = _resolve_scvi_symbol(
    "_get_batch_code_from_category",
    SCVI_COMPAT_CANDIDATES["_get_batch_code_from_category"],
)
_get_var_names_from_manager = _resolve_scvi_symbol(
    "_get_var_names_from_manager",
    SCVI_COMPAT_CANDIDATES["_get_var_names_from_manager"],
)
get_max_epochs_heuristic = _resolve_scvi_symbol(
    "get_max_epochs_heuristic",
    SCVI_COMPAT_CANDIDATES["get_max_epochs_heuristic"],
)
parse_device_args = _resolve_scvi_symbol("parse_device_args", SCVI_COMPAT_CANDIDATES["parse_device_args"])
log_mixture_nb = _resolve_scvi_symbol("log_mixture_nb", SCVI_COMPAT_CANDIDATES["log_mixture_nb"])
SimpleExperiment = _resolve_scvi_symbol("SimpleExperiment", SCVI_COMPAT_CANDIDATES["SimpleExperiment"])
SimpleLogger = _resolve_scvi_symbol("SimpleLogger", SCVI_COMPAT_CANDIDATES["SimpleLogger"])
_compute_kl_weight = _resolve_scvi_symbol("_compute_kl_weight", SCVI_COMPAT_CANDIDATES["_compute_kl_weight"])

__all__ = [
    "MIN_VAR_NAME_RATIO",
    "MODULE_KEYS",
    "SCVI_COMPAT_CANDIDATES",
    "SimpleExperiment",
    "SimpleLogger",
    "TOTALVAE",
    "TOTALVI",
    "_check_if_view",
    "_compute_kl_weight",
    "_get_batch_code_from_category",
    "_get_var_names_from_manager",
    "_load_saved_files",
    "get_max_epochs_heuristic",
    "log_mixture_nb",
    "parse_device_args",
]
