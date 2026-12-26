"""Tests for the centralized scvi-tools compatibility shim."""

from __future__ import annotations

import pytest

from hdprovi import _scvi_compat


def test_all_scvi_compat_symbols_resolve():
    """Every registered scvi-tools symbol is exported and non-None."""
    for name in _scvi_compat.SCVI_COMPAT_CANDIDATES:
        assert name in _scvi_compat.__all__
        assert hasattr(_scvi_compat, name)
        assert getattr(_scvi_compat, name) is not None


def test_scvi_compat_symbol_kinds():
    """Re-exported symbols have the expected callable/class/constant kinds."""
    assert isinstance(_scvi_compat.TOTALVI, type)
    assert isinstance(_scvi_compat.TOTALVAE, type)
    assert isinstance(_scvi_compat.SimpleExperiment, type)
    assert isinstance(_scvi_compat.SimpleLogger, type)
    assert isinstance(_scvi_compat.MIN_VAR_NAME_RATIO, float)
    assert hasattr(_scvi_compat.MODULE_KEYS, "Z_KEY")
    for fn_name in (
        "_load_saved_files",
        "_check_if_view",
        "_get_batch_code_from_category",
        "_get_var_names_from_manager",
        "get_max_epochs_heuristic",
        "parse_device_args",
        "log_mixture_nb",
        "_compute_kl_weight",
    ):
        assert callable(getattr(_scvi_compat, fn_name)), f"{fn_name} should be callable"


def test_resolve_scvi_symbol_falls_back_to_second_candidate():
    """Fallback succeeds when an earlier candidate path does not exist."""
    resolved = _scvi_compat._resolve_scvi_symbol(
        "TOTALVI",
        (
            ("scvi._nonexistent_module_16", "TOTALVI"),
            ("scvi.model", "TOTALVI"),
        ),
    )
    assert resolved is _scvi_compat.TOTALVI


def test_resolve_scvi_symbol_raises_clear_importerror_when_missing():
    """Missing private symbols raise an actionable ImportError naming scvi-tools version."""
    with pytest.raises(ImportError, match="Could not resolve required scvi-tools symbol '_missing_sym'"):
        _scvi_compat._resolve_scvi_symbol(
            "_missing_sym",
            (
                ("scvi._nonexistent_module_16", "_missing_sym"),
                ("scvi.model", "_missing_sym"),
            ),
        )


def test_private_scvi_imports_are_centralized_in_scvi_compat():
    """No source file outside _scvi_compat.py imports a private scvi.* submodule directly."""
    import re
    from pathlib import Path

    src_root = Path(__file__).resolve().parents[1] / "src" / "hdprovi"
    pattern = re.compile(r"^\s*(?:from|import)\s+scvi\.[A-Za-z0-9_.]*_")
    offenders: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        if path.name == "_scvi_compat.py":
            continue
        for lineno, line in enumerate(path.read_text().splitlines(), start=1):
            if pattern.match(line):
                offenders.append(f"{path.relative_to(src_root)}:{lineno}: {line.strip()}")
    assert not offenders, "Direct private scvi imports found outside _scvi_compat.py:\n" + "\n".join(offenders)
