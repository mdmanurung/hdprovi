"""Protein-level diagnostics: collapse, ambient/isotype calibration, and RNA-protein concordance."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from scvi import REGISTRY_KEYS

from hdprovi._contracts import _as_dense_block

from ._report import DiagnosticFlag, DiagnosticReport, DiagnosticThresholds

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    xv = x[mask]
    yv = y[mask]
    if np.nanstd(xv) <= 1e-12 or np.nanstd(yv) <= 1e-12:
        return float("nan")
    res = spearmanr(xv, yv)
    return float(res.statistic)


def _lookup_col(df: pd.DataFrame, col: Any) -> Any:
    """Resolve a column key in ``df`` matching either exact dtype or string representation."""
    if col in df.columns:
        return col
    target_str = str(col)
    for c in df.columns:
        if str(c) == target_str:
            return c
    raise KeyError(f"Column {col!r} not found in DataFrame columns.")


def _raw_protein_frame(model: HDProVI, adata: Any, *, row_index: pd.Index | None = None) -> pd.DataFrame:
    target = model._validate_anndata(adata)
    manager = model.get_anndata_manager(target, required=True)
    prot_mat = manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
    names = list(manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names)
    df = pd.DataFrame(_as_dense_block(prot_mat, dtype=np.float64), index=target.obs_names, columns=names)
    if row_index is not None and not df.index.equals(row_index):
        df = df.loc[row_index]
    return df


def _measured_native(model: HDProVI, target: Any, native_df: pd.DataFrame) -> np.ndarray:
    """Native counts as an array, ``NaN`` where the cell's sample never measured the protein.

    A caller-supplied ``decomp`` may have been built with ``impute_unmeasured=True``.
    """
    nat = native_df.to_numpy(dtype=np.float64)
    rows = target.obs_names.get_indexer_for(native_df.index)
    available = model._protein_available(target, rows)
    if available is None:
        return nat
    manager = model.get_anndata_manager(target, required=True)
    names = [str(n) for n in manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
    cols = [names.index(str(p)) for p in native_df.columns]
    return np.where(available[:, cols], nat, np.nan)


def _raw_rna_column(model: HDProVI, adata: Any, gene: str, *, row_index: pd.Index | None = None) -> np.ndarray:
    target = model._validate_anndata(adata)
    manager = model.get_anndata_manager(target, required=True)
    x_reg = manager.get_state_registry(REGISTRY_KEYS.X_KEY)
    genes = [str(g) for g in x_reg.column_names]
    if str(gene) not in genes:
        raise KeyError(f"Gene {gene!r} is absent from the registered RNA axis.")
    idx = genes.index(str(gene))
    x_mat = manager.get_from_registry(REGISTRY_KEYS.X_KEY)
    col = x_mat[:, idx]
    arr = (
        np.asarray(col.toarray(), dtype=np.float64).reshape(-1)
        if sparse.issparse(col)
        else np.asarray(col, dtype=np.float64).reshape(-1)
    )
    if row_index is not None and not target.obs_names.equals(row_index):
        return pd.Series(arr, index=target.obs_names).loc[row_index].to_numpy(dtype=np.float64)
    return arr


def check_protein_collapse(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    thresholds: DiagnosticThresholds | None = None,
    n_draws: int = 10,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Detect switched-off or low-signal proteins across measured cells.

    Evaluates each non-isotype protein exclusively on cells where it is measured
    (finite entries in ``decomp["native"]``), flagging:

    - ``PROTEIN_SWITCHED_OFF`` (``FAIL``) when raw expression is non-trivial
      (``mean_raw >= min_raw_mean_for_collapse``) but ``p95_fg_prob < switched_off_fg_p95``
      or ``native_fraction < switched_off_native_fraction``. The flag's ``value`` and
      ``threshold`` belong to the rule that fired (the native-fraction rule when both did).
    - ``PROTEIN_LOW_SIGNAL`` (``WARN``) when ``native_fraction < low_signal_native_fraction``.

    The p95 rule is computed over all measured cells. For a marker carried by fewer than
    5% of cells the 95th percentile falls on a negative cell, so the rule can fire although
    the model separates the positive population well (for example CD303 on pDC). Check such
    proteins before excluding them; :meth:`~hdprovi.HDProVI.differential_expression` warns
    with the names it excludes.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` model.
    adata
        AnnData or MuData to use. Defaults to the object the model was set up with.
    decomp
        Output of :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`. ``None`` computes it.
    thresholds
        Limits for the flags. ``None`` uses the defaults of :class:`~hdprovi.DiagnosticThresholds`.
    n_draws
        Posterior draws for the noise decomposition, when it is computed here.
    batch_size
        Cells per minibatch. It changes speed and memory only.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model._validate_anndata(adata)
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )

    native_df = decomp["native"]
    nat_post_df = decomp.get("native_posterior", native_df)
    raw_df = _raw_protein_frame(model, target, row_index=native_df.index)
    ambient_df = decomp["ambient"]
    nsp_df = decomp["nonspecific"]
    obs_df = decomp["observed"]
    fg_df = decomp["foreground_probability"]
    pos_df = decomp["positive_probability"]

    # Exclude known unstained controls and isotype columns from target-protein collapse checks.
    isotype_set = {str(x) for x in (getattr(model, "isotype_names", None) or ())}
    stained_mask = _stained_cell_mask(model, target, native_df.index)
    rows_idx = target.obs_names.get_indexer_for(native_df.index)
    avail = model._protein_available(target, rows_idx)
    mgr = model.get_anndata_manager(target, required=True)
    reg_prots = [str(n) for n in mgr.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]

    rows: list[dict[str, Any]] = []
    flags: list[DiagnosticFlag] = []

    for prot in native_df.columns:
        if str(prot) in isotype_set:
            continue
        nat = native_df[prot].to_numpy(dtype=np.float64)
        amb = ambient_df[prot].to_numpy(dtype=np.float64)
        nsp = nsp_df[prot].to_numpy(dtype=np.float64)
        obs = obs_df[prot].to_numpy(dtype=np.float64)
        fg = fg_df[prot].to_numpy(dtype=np.float64)
        pos = pos_df[prot].to_numpy(dtype=np.float64)

        if avail is not None:
            prot_avail = avail[:, reg_prots.index(str(prot))]
            measured_mask = stained_mask & prot_avail
        else:
            measured_mask = stained_mask

        nonfinite_mask = measured_mask & (
            ~np.isfinite(nat) | ~np.isfinite(obs) | ~np.isfinite(amb) | ~np.isfinite(nsp) | ~np.isfinite(fg)
        )
        n_nonfinite = int(nonfinite_mask.sum())
        if n_nonfinite > 0:
            flags.append(
                DiagnosticFlag(
                    code="NUMERICAL_NONFINITE",
                    severity="FAIL",
                    scope="protein",
                    target=str(prot),
                    value=float(n_nonfinite),
                    threshold=0.0,
                    message=(
                        f"Protein {prot!r} has {n_nonfinite} measured cell(s) with non-finite "
                        "decomposition outputs (native/ambient/nonspecific/observed/foreground_probability)."
                    ),
                )
            )

        valid = measured_mask & ~nonfinite_mask
        n_measured = int(valid.sum())
        if n_measured == 0:
            rows.append(
                {
                    "protein": prot,
                    "n_measured_cells": 0,
                    "mean_raw": float("nan"),
                    "mean_native": float("nan"),
                    "mean_ambient": float("nan"),
                    "mean_nonspecific": float("nan"),
                    "native_fraction": float("nan"),
                    "ambient_fraction": float("nan"),
                    "mean_fg_prob": float("nan"),
                    "p95_fg_prob": float("nan"),
                    "p995_fg_prob": float("nan"),
                    "mean_pos_prob": float("nan"),
                    "p95_pos_prob": float("nan"),
                    "p995_pos_prob": float("nan"),
                    "spearman_raw_native": float("nan"),
                    "status": "FAIL" if n_nonfinite > 0 else "UNMEASURED",
                }
            )
            continue

        raw_col = _lookup_col(raw_df, prot)
        raw_v = raw_df[raw_col].to_numpy(dtype=np.float64)[valid]
        nat_v = nat[valid]
        amb_v = amb[valid]
        nsp_v = nsp[valid]
        obs_v = obs[valid]
        fg_v = fg[valid]
        pos_v = pos[valid]

        mean_raw = float(np.mean(raw_v))
        mean_nat = float(np.mean(nat_v))
        mean_amb = float(np.mean(amb_v))
        mean_nsp = float(np.mean(nsp_v))
        mean_obs = float(np.mean(obs_v))
        denom = float(np.fmax(mean_obs, 1e-12))
        native_fraction = mean_nat / denom
        ambient_fraction = mean_amb / denom
        finite_fg = fg_v[np.isfinite(fg_v)]
        mean_fg = float(np.mean(finite_fg)) if finite_fg.size else float("nan")
        p95_fg = float(np.percentile(finite_fg, 95)) if finite_fg.size else float("nan")
        p995_fg = float(np.percentile(finite_fg, 99.5)) if finite_fg.size else float("nan")
        finite_pos = pos_v[np.isfinite(pos_v)]
        mean_pos = float(np.mean(finite_pos)) if finite_pos.size else float("nan")
        p95_pos = float(np.percentile(finite_pos, 95)) if finite_pos.size else float("nan")
        p995_pos = float(np.percentile(finite_pos, 99.5)) if finite_pos.size else float("nan")
        nat_post_v = nat_post_df[prot].to_numpy(dtype=np.float64)[valid] if prot in nat_post_df.columns else nat_v
        finite_nat_post = nat_post_v[np.isfinite(nat_post_v)]
        p995_nat = float(np.percentile(finite_nat_post, 99.5)) if finite_nat_post.size else float("nan")
        n_pos_cells = int(np.sum(finite_pos >= 0.5))
        rho = _safe_spearman(raw_v, nat_v)

        status = "FAIL" if n_nonfinite > 0 else "OK"
        low_native = native_fraction < thr.switched_off_native_fraction
        # Exempt true rare-population markers (e.g. pDC CD303 at ~0.5% of cells) whose
        # 99.5th-percentile posterior positivity AND denoised native counts clearly separate
        # a coherent cluster of foreground cells (not a 1-cell artifact).
        min_rare_cells = max(3, int(0.001 * n_measured)) if n_measured >= 100 else max(2, int(0.01 * n_measured))
        is_rare_marker = (
            np.isfinite(p995_pos)
            and p995_pos >= thr.rare_marker_fg_p995
            and n_pos_cells >= min_rare_cells
            and np.isfinite(p995_nat)
            and p995_nat >= 1.0
        )
        low_p95 = (p95_fg < thr.switched_off_fg_p95) and not is_rare_marker
        # The exemption covers both rules: a population under 5% of cells has a low mean native
        # share by construction, so a rare marker with low native share is a WARN, not a FAIL.
        low_native_fail = low_native and not is_rare_marker
        if mean_raw >= thr.min_raw_mean_for_collapse and (low_p95 or low_native_fail):
            status = "FAIL"
            if low_native_fail:
                value, threshold = native_fraction, thr.switched_off_native_fraction
                reason = f"native_fraction={native_fraction:.3f} < {thr.switched_off_native_fraction:.3g}"
            else:
                value, threshold = p95_fg, thr.switched_off_fg_p95
                reason = (
                    f"p95 foreground probability {p95_fg:.3f} < {thr.switched_off_fg_p95:.3g}; expected for a "
                    "marker of a population under 5% of measured cells, so check it before excluding it"
                )
            flags.append(
                DiagnosticFlag(
                    code="PROTEIN_SWITCHED_OFF",
                    severity="FAIL",
                    scope="protein",
                    target=str(prot),
                    value=float(value),
                    threshold=float(threshold),
                    message=(
                        f"Protein {prot!r} looks collapsed to background: {reason} "
                        f"(mean_raw={mean_raw:.2f}, native_fraction={native_fraction:.3f}, "
                        f"p95_fg_prob={p95_fg:.3f})."
                    ),
                )
            )
        elif mean_raw >= thr.min_raw_mean_for_collapse and native_fraction < thr.low_signal_native_fraction:
            if status == "OK":
                status = "WARN"
            flags.append(
                DiagnosticFlag(
                    code="PROTEIN_LOW_SIGNAL",
                    severity="WARN",
                    scope="protein",
                    target=str(prot),
                    value=float(native_fraction),
                    threshold=float(thr.low_signal_native_fraction),
                    message=(
                        f"Protein {prot!r} has low native share "
                        f"(native_fraction={native_fraction:.3f} < {thr.low_signal_native_fraction:.2f})"
                        + (
                            f"; its 99.5th-percentile positivity {p995_pos:.2f} marks a rare positive population, "
                            "so it is not flagged as switched off."
                            if is_rare_marker and low_native
                            else "."
                        )
                    ),
                )
            )

        rows.append(
            {
                "protein": prot,
                "n_measured_cells": n_measured,
                "mean_raw": mean_raw,
                "mean_native": mean_nat,
                "mean_ambient": mean_amb,
                "mean_nonspecific": mean_nsp,
                "native_fraction": native_fraction,
                "ambient_fraction": ambient_fraction,
                "mean_fg_prob": mean_fg,
                "p95_fg_prob": p95_fg,
                "p995_fg_prob": p995_fg,
                "mean_pos_prob": mean_pos,
                "p95_pos_prob": p95_pos,
                "p995_pos_prob": p995_pos,
                "spearman_raw_native": rho,
                "status": status,
            }
        )

    table = pd.DataFrame(rows).set_index("protein") if rows else pd.DataFrame()
    n_switched_off = sum(f.code == "PROTEIN_SWITCHED_OFF" for f in flags)
    n_measured_proteins = sum(r["status"] != "UNMEASURED" for r in rows)
    if n_measured_proteins == 0:
        flags.append(
            DiagnosticFlag(
                code="NO_MEASURED_PROTEINS",
                severity="WARN",
                scope="global",
                target="protein",
                value=0.0,
                threshold=1.0,
                message=(
                    "No non-isotype proteins are measured in any stained cell of adata; "
                    "protein collapse diagnostics could not be evaluated."
                ),
            )
        )
    switched_off_fraction = float(n_switched_off / n_measured_proteins) if n_measured_proteins > 0 else float("nan")
    return DiagnosticReport(
        flags=flags,
        tables={"protein_collapse": table},
        metrics={
            "n_proteins_checked": int(len(rows)),
            "n_proteins_measured": int(n_measured_proteins),
            "n_proteins_switched_off": int(n_switched_off),
            "switched_off_fraction": switched_off_fraction,
        },
        thresholds=thr,
    )


def _stained_cell_mask(model: HDProVI, target: Any, row_index: pd.Index) -> np.ndarray:
    """Boolean mask selecting stained (non-unstained-control) cells aligned to ``row_index``."""
    mgr = model.get_anndata_manager(target, required=True)
    if "unstained_mask" not in mgr.data_registry:
        return np.ones(len(row_index), dtype=bool)
    u_all = np.asarray(mgr.get_from_registry("unstained_mask"), dtype=np.float32).reshape(-1) > 0.5
    if target.obs_names.equals(row_index):
        return ~u_all
    return ~pd.Series(u_all, index=target.obs_names).loc[row_index].to_numpy(dtype=bool)


def _ambient_profile_observed_spearman(model: HDProVI, target: Any) -> float:
    """Spearman rank correlation between empty-droplet ambient profile and mean observed cell protein counts."""
    amb_buf = getattr(model.module, "ambient_profile", None)
    if amb_buf is None:
        return float("nan")
    manager = model.get_anndata_manager(target, required=True)
    raw_full = _raw_protein_frame(model, target)
    raw_arr = raw_full.to_numpy(dtype=np.float64)
    n_obs, n_prot = raw_arr.shape
    if n_obs == 0 or n_prot < 3:
        return float("nan")

    if (
        getattr(model.module, "ambient_indexing", "batch") == "sample"
        and getattr(model.module, "sample_ambient_rates", None) is not None
    ):
        rates = np.atleast_2d(model.module.sample_ambient_rates.detach().cpu().numpy().astype(np.float64))
        codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=int).reshape(-1)
    else:
        rates = np.atleast_2d(amb_buf.detach().cpu().numpy().astype(np.float64))
        if rates.shape[0] == 1:
            codes = np.zeros(n_obs, dtype=int)
        else:
            codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.BATCH_KEY), dtype=int).reshape(-1)

    if rates.shape[1] != n_prot:
        return float("nan")

    available = model._protein_available(target, np.arange(n_obs))
    stained_all = _stained_cell_mask(model, target, target.obs_names)
    valid_code = (codes >= 0) & (codes < rates.shape[0]) & stained_all
    mean_raw = np.full(n_prot, np.nan, dtype=np.float64)
    mean_amb = np.full(n_prot, np.nan, dtype=np.float64)
    for j in range(n_prot):
        mask = valid_code if available is None else (valid_code & available[:, j])
        if mask.any():
            mean_raw[j] = float(np.mean(raw_arr[mask, j]))
            mean_amb[j] = float(np.mean(rates[codes[mask], j]))
    return _safe_spearman(mean_amb, mean_raw)


def check_ambient_isotype_calibration(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    thresholds: DiagnosticThresholds | None = None,
    n_draws: int = 10,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Audit isotype control leakage and ambient calibration drift.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` model.
    adata
        AnnData or MuData to use. Defaults to the object the model was set up with.
    decomp
        Output of :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`. ``None`` computes it.
    thresholds
        Limits for the flags. ``None`` uses the defaults of :class:`~hdprovi.DiagnosticThresholds`.
    n_draws
        Posterior draws for the noise decomposition, when it is computed here.
    batch_size
        Cells per minibatch. It changes speed and memory only.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model._validate_anndata(adata)
    mode = getattr(model.module, "protein_noise_model", "totalvi")
    flags: list[DiagnosticFlag] = []
    metrics: dict[str, Any] = {}

    isotypes = list(getattr(model, "isotype_names", None) or [])
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target,
            n_draws=n_draws,
            batch_size=batch_size,
            impute_unmeasured=False,
            drop_isotypes=False,
        )

    raw_df = _raw_protein_frame(model, target, row_index=decomp["ambient"].index)
    stained_mask = _stained_cell_mask(model, target, decomp["ambient"].index)
    decomp_rows_idx = target.obs_names.get_indexer_for(decomp["ambient"].index)
    if np.any(decomp_rows_idx < 0):
        raise ValueError("decomp cell index contains obs_names not present in adata.")
    avail_decomp = model._protein_available(target, decomp_rows_idx)
    mgr_cal = model.get_anndata_manager(target, required=True)
    reg_prots_cal = [str(n) for n in mgr_cal.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
    rows: list[dict[str, Any]] = []

    # 1. Isotype leakage check (only when isotypes are configured)
    if mode == "ambient_isotype" and isotypes:
        decomp_cols_str = {str(c) for c in decomp["native"].columns}
        if all(str(iso) in decomp_cols_str for iso in isotypes):
            full_decomp = decomp
            full_raw_df = raw_df
            full_stained_mask = stained_mask
            full_avail = avail_decomp
        else:
            full_decomp = model._protein_decomposition(
                target, decomp_rows_idx, n_draws, batch_size, drop_isotypes=False, impute_unmeasured=False
            )
            full_raw_df = _raw_protein_frame(model, target, row_index=full_decomp["native"].index)
            full_stained_mask = _stained_cell_mask(model, target, full_decomp["native"].index)
            full_avail = model._protein_available(target, decomp_rows_idx)
        max_iso_native = float("nan")
        for iso in isotypes:
            try:
                iso_col = _lookup_col(full_decomp["native"], iso)
            except KeyError:
                continue
            nat_iso = full_decomp["native"][iso_col].to_numpy(dtype=np.float64)
            obs_iso = full_decomp["observed"][iso_col].to_numpy(dtype=np.float64)
            amb_iso = full_decomp["ambient"][iso_col].to_numpy(dtype=np.float64)
            nsp_iso = full_decomp["nonspecific"][iso_col].to_numpy(dtype=np.float64)
            iso_measured = (
                full_stained_mask & full_avail[:, reg_prots_cal.index(str(iso_col))]
                if full_avail is not None
                else full_stained_mask
            )
            iso_nonfinite = iso_measured & (
                ~np.isfinite(nat_iso) | ~np.isfinite(obs_iso) | ~np.isfinite(amb_iso) | ~np.isfinite(nsp_iso)
            )
            if iso_nonfinite.any():
                flags.append(
                    DiagnosticFlag(
                        code="NUMERICAL_NONFINITE",
                        severity="FAIL",
                        scope="protein",
                        target=str(iso),
                        value=float(iso_nonfinite.sum()),
                        threshold=0.0,
                        message=f"Isotype control {iso!r} has {int(iso_nonfinite.sum())} measured cell(s) with non-finite outputs.",
                    )
                )
            valid = iso_measured & ~iso_nonfinite
            if not valid.any():
                continue
            iso_nat_mean = float(np.mean(np.abs(nat_iso[valid])))
            iso_obs_mean = float(np.mean(obs_iso[valid]))
            iso_raw_mean = float(
                np.mean(full_raw_df[_lookup_col(full_raw_df, iso_col)].to_numpy(dtype=np.float64)[valid])
            )
            iso_log2_ratio = float(np.log2((iso_obs_mean + 1e-6) / (iso_raw_mean + 1e-6)))
            max_iso_native = float(np.fmax(max_iso_native, iso_nat_mean))
            if iso_nat_mean > thr.isotype_native_leak_tol:
                flags.append(
                    DiagnosticFlag(
                        code="ISOTYPE_LEAKAGE",
                        severity="FAIL",
                        scope="protein",
                        target=str(iso),
                        value=iso_nat_mean,
                        threshold=thr.isotype_native_leak_tol,
                        message=f"Isotype control {iso!r} has non-zero native signal ({iso_nat_mean:.4g}).",
                    )
                )
            if iso_raw_mean >= thr.min_raw_mean_for_collapse and abs(iso_log2_ratio) > thr.isotype_drift_log2_warn:
                flags.append(
                    DiagnosticFlag(
                        code="ISOTYPE_CALIBRATION_DRIFT",
                        severity="WARN",
                        scope="protein",
                        target=str(iso),
                        value=iso_log2_ratio,
                        threshold=thr.isotype_drift_log2_warn,
                        message=(
                            f"Isotype control {iso!r} fitted total mean drifts from raw mean "
                            f"(log2(fitted/raw)={iso_log2_ratio:+.2f}, threshold +/-{thr.isotype_drift_log2_warn:.2f})."
                        ),
                    )
                )
            rows.append(
                {
                    "feature": str(iso),
                    "role": "isotype",
                    "mean_raw": iso_raw_mean,
                    "mean_ambient": float(np.mean(amb_iso[valid])),
                    "mean_nonspecific": float(np.mean(nsp_iso[valid])),
                    "mean_observed": iso_obs_mean,
                    "log2_obs_over_raw": iso_log2_ratio,
                }
            )
        metrics["max_isotype_native_mean"] = max_iso_native

    # 2. Ambient calibration drift & ambient dominance across biological proteins (stained cells only)
    isotype_set = {str(x) for x in isotypes}
    amb_fracs: list[float] = []
    for prot in decomp["ambient"].columns:
        if str(prot) in isotype_set:
            continue
        amb = decomp["ambient"][prot].to_numpy(dtype=np.float64)
        obs = decomp["observed"][prot].to_numpy(dtype=np.float64)
        nsp = decomp["nonspecific"][prot].to_numpy(dtype=np.float64)
        measured_prot = (
            stained_mask & avail_decomp[:, reg_prots_cal.index(str(prot))] if avail_decomp is not None else stained_mask
        )
        nonfinite_prot = measured_prot & (~np.isfinite(amb) | ~np.isfinite(obs) | ~np.isfinite(nsp))
        if nonfinite_prot.any():
            flags.append(
                DiagnosticFlag(
                    code="NUMERICAL_NONFINITE",
                    severity="FAIL",
                    scope="protein",
                    target=str(prot),
                    value=float(nonfinite_prot.sum()),
                    threshold=0.0,
                    message=f"Protein {prot!r} has {int(nonfinite_prot.sum())} measured cell(s) with non-finite calibration outputs.",
                )
            )
        valid = measured_prot & ~nonfinite_prot
        if not valid.any():
            continue
        mean_raw = float(np.mean(raw_df[_lookup_col(raw_df, prot)].to_numpy(dtype=np.float64)[valid]))
        mean_amb = float(np.mean(amb[valid]))
        mean_obs = float(np.mean(obs[valid]))
        amb_share = mean_amb / float(np.fmax(mean_obs, 1e-12))
        amb_fracs.append(amb_share)
        log2_ratio = float(np.log2((mean_obs + 1e-6) / (mean_raw + 1e-6)))

        if mode != "totalvi" and mean_raw >= thr.min_raw_mean_for_collapse and amb_share > thr.ambient_dominance_warn:
            flags.append(
                DiagnosticFlag(
                    code="AMBIENT_DOMINANCE",
                    severity="WARN",
                    scope="protein",
                    target=str(prot),
                    value=amb_share,
                    threshold=thr.ambient_dominance_warn,
                    message=(
                        f"Ambient term explains {100.0 * amb_share:.1f}% of fitted counts for {prot!r} "
                        f"(threshold {100.0 * thr.ambient_dominance_warn:.0f}%)."
                    ),
                )
            )
        if mean_raw >= thr.min_raw_mean_for_collapse and abs(log2_ratio) > thr.ambient_drift_log2_warn:
            flags.append(
                DiagnosticFlag(
                    code="AMBIENT_CALIBRATION_DRIFT",
                    severity="WARN",
                    scope="protein",
                    target=str(prot),
                    value=log2_ratio,
                    threshold=thr.ambient_drift_log2_warn,
                    message=(
                        f"Fitted total mean drifts from raw mean for {prot!r} (log2(fitted/raw)={log2_ratio:+.2f})."
                    ),
                )
            )
        rows.append(
            {
                "feature": prot,
                "role": "target",
                "mean_raw": mean_raw,
                "mean_ambient": mean_amb,
                "mean_nonspecific": float(np.mean(nsp[valid])),
                "mean_observed": mean_obs,
                "log2_obs_over_raw": log2_ratio,
            }
        )

    # 3. Ambient profile ordering sanity check & independent ambient-collapse check
    med_amb_frac = float(np.median(amb_fracs)) if amb_fracs else float("nan")
    metrics["median_ambient_fraction"] = med_amb_frac
    if mode != "totalvi" and getattr(model.module, "ambient_profile", None) is not None:
        amb_order_rho = _ambient_profile_observed_spearman(model, target)
        metrics["ambient_profile_spearman"] = amb_order_rho
        amb_collapsed = np.isfinite(med_amb_frac) and med_amb_frac < thr.ambient_collapse_min_fraction
        collapse_escalated = False
        if np.isfinite(amb_order_rho):
            if amb_order_rho < thr.ambient_order_min_spearman:
                flags.append(
                    DiagnosticFlag(
                        code="AMBIENT_PROFILE_MISALIGNED",
                        severity="FAIL",
                        scope="global",
                        target="ambient_profile",
                        value=amb_order_rho,
                        threshold=thr.ambient_order_min_spearman,
                        message=(
                            "Empty-droplet ambient profile has near-zero or negative rank correlation with "
                            f"mean observed cell protein counts (Spearman rho={amb_order_rho:.3f} < "
                            f"{thr.ambient_order_min_spearman:.2f}); check that ambient_profile protein "
                            "ordering matches the registered protein axis."
                        ),
                    )
                )
            elif amb_order_rho < thr.ambient_order_warn_spearman:
                if amb_collapsed:
                    collapse_escalated = True
                    flags.append(
                        DiagnosticFlag(
                            code="AMBIENT_PROFILE_MISALIGNED",
                            severity="FAIL",
                            scope="global",
                            target="ambient_profile",
                            value=amb_order_rho,
                            threshold=thr.ambient_order_warn_spearman,
                            message=(
                                "Empty-droplet ambient profile has weak rank correlation with mean observed "
                                f"cell protein counts (Spearman rho={amb_order_rho:.3f} < "
                                f"{thr.ambient_order_warn_spearman:.2f}) AND collapsed median ambient fraction "
                                f"({med_amb_frac:.3f} < {thr.ambient_collapse_min_fraction:.2f}); verify "
                                "ambient_profile protein ordering and empty-droplet quality."
                            ),
                        )
                    )
                else:
                    flags.append(
                        DiagnosticFlag(
                            code="AMBIENT_PROFILE_WEAK_ALIGNMENT",
                            severity="WARN",
                            scope="global",
                            target="ambient_profile",
                            value=amb_order_rho,
                            threshold=thr.ambient_order_warn_spearman,
                            message=(
                                "Empty-droplet ambient profile has weak rank correlation with mean observed "
                                f"cell protein counts (Spearman rho={amb_order_rho:.3f} < "
                                f"{thr.ambient_order_warn_spearman:.2f}); verify ambient_profile protein "
                                "ordering and empty-droplet quality."
                            ),
                        )
                    )
        # Check ambient fraction collapse independently of ambient_profile rank ordering.
        if amb_collapsed and not collapse_escalated:
            severe_collapse = med_amb_frac < 0.2 * thr.ambient_collapse_min_fraction
            flags.append(
                DiagnosticFlag(
                    code="AMBIENT_COLLAPSE",
                    severity="FAIL" if severe_collapse else "WARN",
                    scope="global",
                    target="ambient_profile",
                    value=med_amb_frac,
                    threshold=thr.ambient_collapse_min_fraction,
                    message=(
                        f"Median ambient protein fraction collapsed ({med_amb_frac:.4f} < "
                        f"{thr.ambient_collapse_min_fraction:.3f}); check ambient burden scale and empty-droplet profile."
                    ),
                )
            )

    table = pd.DataFrame(rows).set_index("feature") if rows else pd.DataFrame()
    return DiagnosticReport(
        flags=flags,
        tables={"ambient_calibration": table},
        metrics=metrics,
        thresholds=thr,
    )


def check_rna_protein_concordance(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    marker_pairs: Mapping[str, str],
    decomp: Mapping[str, pd.DataFrame] | None = None,
    component: str = "native",
    thresholds: DiagnosticThresholds | None = None,
    n_draws: int = 10,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Compare raw vs denoised native protein correlation with cognate RNA markers.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` model.
    adata
        AnnData or MuData to use. Defaults to the object the model was set up with.
    marker_pairs
        Mapping of protein name to gene name.
    decomp
        Output of :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`. ``None`` computes it.
    component
        ``"native"`` or ``"native_posterior"``.
    thresholds
        Limits for the flags. ``None`` uses the defaults of :class:`~hdprovi.DiagnosticThresholds`.
    n_draws
        Posterior draws for the noise decomposition, when it is computed here.
    batch_size
        Cells per minibatch. It changes speed and memory only.
    """
    if component not in {"native", "native_posterior"}:
        raise ValueError(f"component must be 'native' or 'native_posterior'; got {component!r}.")
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model._validate_anndata(adata)
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )

    native_df = (
        decomp["native_posterior"]
        if (component == "native_posterior" and "native_posterior" in decomp)
        else decomp["native"]
    )
    post_df = decomp.get("native_posterior")
    raw_df = _raw_protein_frame(model, target, row_index=native_df.index)
    stained_mask = _stained_cell_mask(model, target, native_df.index)
    nat_measured_mat = _measured_native(model, target, native_df)
    rows_idx = target.obs_names.get_indexer_for(native_df.index)
    avail = model._protein_available(target, rows_idx)
    manager = model.get_anndata_manager(target, required=True)
    reg_genes = {str(g) for g in manager.get_state_registry(REGISTRY_KEYS.X_KEY).column_names}
    reg_prots = [str(n) for n in manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
    col_pos_map = {c: idx for idx, c in enumerate(native_df.columns)}
    rows: list[dict[str, Any]] = []
    flags: list[DiagnosticFlag] = []
    skipped_genes: list[tuple[str, str]] = []

    for prot, gene in marker_pairs.items():
        if str(gene) not in reg_genes:
            skipped_genes.append((str(prot), str(gene)))
            continue
        try:
            prot_col = _lookup_col(native_df, prot)
        except KeyError as exc:
            raise KeyError(f"Marker protein {prot!r} is absent from protein decomposition columns.") from exc
        rna_log1p = np.log1p(_raw_rna_column(model, target, gene, row_index=native_df.index))
        nat = nat_measured_mat[:, col_pos_map[prot_col]]
        measured_prot = stained_mask & avail[:, reg_prots.index(str(prot_col))] if avail is not None else stained_mask
        nonfinite_nat = measured_prot & ~np.isfinite(nat)
        if nonfinite_nat.any():
            flags.append(
                DiagnosticFlag(
                    code="NUMERICAL_NONFINITE",
                    severity="FAIL",
                    scope="protein",
                    target=str(prot),
                    value=float(nonfinite_nat.sum()),
                    threshold=0.0,
                    message=f"Marker protein {prot!r} has {int(nonfinite_nat.sum())} measured cell(s) with non-finite native estimates.",
                )
            )
        valid = measured_prot & np.isfinite(nat)
        raw_log1p = np.log1p(raw_df[_lookup_col(raw_df, prot_col)].to_numpy(dtype=np.float64))
        rho_raw = _safe_spearman(raw_log1p[valid], rna_log1p[valid])
        rho_native = _safe_spearman(np.log1p(np.clip(nat[valid], 0.0, None)), rna_log1p[valid])
        delta = rho_native - rho_raw
        rho_post = float("nan")
        if post_df is not None and prot_col in post_df.columns:
            nat_p = post_df[prot_col].to_numpy(dtype=np.float64)
            rho_post = _safe_spearman(np.log1p(np.clip(nat_p[valid], 0.0, None)), rna_log1p[valid])

        improved_or_equal = bool(np.isfinite(rho_raw) and np.isfinite(rho_native) and rho_native >= rho_raw)
        dropped = bool(
            np.isfinite(rho_raw) and np.isfinite(rho_native) and rho_native < rho_raw - thr.concordance_drop_tol
        )
        low = bool(np.isfinite(rho_native) and rho_native < thr.min_concordance_rho and not improved_or_equal)
        collapsed_const = bool(
            not np.isfinite(rho_native) and np.isfinite(rho_raw) and rho_raw >= thr.min_concordance_rho
        )
        if collapsed_const:
            flags.append(
                DiagnosticFlag(
                    code="MARKER_CONCORDANCE_DROP",
                    severity="WARN",
                    scope="protein",
                    target=f"{prot}:{gene}",
                    value=0.0,
                    threshold=float(thr.min_concordance_rho),
                    message=(
                        f"RNA-protein concordance for {prot}/{gene} is undefined due to constant/collapsed "
                        f"native predictions (rho_raw={rho_raw:.3f} >= {thr.min_concordance_rho:.3g})."
                    ),
                )
            )
        elif dropped or low:
            # Report the stricter rule that fired, so value < threshold always holds.
            fired = []
            if dropped:
                fired.append(
                    (rho_raw - thr.concordance_drop_tol, f"dropped by more than {thr.concordance_drop_tol:.3g}")
                )
            if low:
                fired.append((thr.min_concordance_rho, f"below min_concordance_rho={thr.min_concordance_rho:.3g}"))
            threshold, reason = max(fired)
            flags.append(
                DiagnosticFlag(
                    code="MARKER_CONCORDANCE_DROP",
                    severity="WARN",
                    scope="protein",
                    target=f"{prot}:{gene}",
                    value=rho_native,
                    threshold=float(threshold),
                    message=(
                        f"RNA-protein concordance for {prot}/{gene} {reason} "
                        f"(rho_raw={rho_raw:.3f}, rho_native={rho_native:.3f})."
                    ),
                )
            )
        row_rec: dict[str, Any] = {
            "protein": prot,
            "gene": gene,
            "n_measured_cells": int(valid.sum()),
            "rho_raw": rho_raw,
            "rho_native": rho_native,
            "delta_rho": delta,
        }
        if post_df is not None:
            row_rec["rho_native_posterior"] = rho_post
            row_rec["delta_rho_posterior"] = rho_post - rho_raw
        rows.append(row_rec)

    if skipped_genes:
        skipped_desc = [f"{p}:{g}" for p, g in skipped_genes]
        if marker_pairs and not rows:
            raise KeyError(f"None of the marker_pairs genes are in the registered RNA axis: {skipped_desc}.")
        warnings.warn(
            f"Skipping {len(skipped_genes)} marker_pair(s) whose cognate gene is absent from the "
            f"registered RNA axis (e.g., filtered out of HVGs): {skipped_desc}.",
            UserWarning,
            stacklevel=2,
        )

    table = pd.DataFrame(rows).set_index("protein") if rows else pd.DataFrame()
    finite_rhos = table["rho_native"].dropna() if len(table) else pd.Series(dtype=float)
    median_rho_native = float(finite_rhos.median()) if len(finite_rhos) else float("nan")
    out_metrics: dict[str, Any] = {"median_marker_rho_native": median_rho_native}
    if len(table) and "rho_native_posterior" in table.columns:
        finite_post = table["rho_native_posterior"].dropna()
        out_metrics["median_marker_rho_native_posterior"] = (
            float(finite_post.median()) if len(finite_post) else float("nan")
        )
    return DiagnosticReport(
        flags=flags,
        tables={"rna_protein_concordance": table},
        metrics=out_metrics,
        thresholds=thr,
    )


def _sample_labels_for_obs(model: HDProVI, target: Any, *, row_index: pd.Index | None = None) -> np.ndarray:
    """Resolve string sample labels aligned to ``row_index`` (or ``target.obs_names``) for AnnData or MuData."""
    validated = model._validate_anndata(target)
    manager = model.get_anndata_manager(validated, required=True)
    codes = np.asarray(manager.get_from_registry(REGISTRY_KEYS.SAMPLE_KEY), dtype=int).reshape(-1)
    mapping = [str(s) for s in manager.get_state_registry(REGISTRY_KEYS.SAMPLE_KEY).categorical_mapping]
    labels = np.asarray([mapping[c] for c in codes], dtype=object)
    if row_index is not None and not validated.obs_names.equals(row_index):
        return pd.Series(labels, index=validated.obs_names).loc[row_index].to_numpy(dtype=object)
    return labels


def _positive_probability_matrix(decomp: Mapping[str, pd.DataFrame]) -> np.ndarray:
    """Return posterior positivity probability array, preserving NaN on flat or unmeasured proteins.

    Matches :meth:`~hdprovi.HDProVI.gate_proteins`: when ``positive_probability`` is present in
    ``decomp``, its ``NaN`` entries (unmeasured or flat proteins) stay ``NaN`` rather than
    falling back to ``foreground_probability``. Falls back to ``foreground_probability`` only
    when ``positive_probability`` is absent from ``decomp``.
    """
    prots = list(decomp["native"].columns)
    nat = decomp["native"].to_numpy(dtype=np.float64)
    measured = np.isfinite(nat)
    if "positive_probability" in decomp:
        pos = decomp["positive_probability"][prots].to_numpy(dtype=np.float64)
        return np.where(measured, pos, np.nan)
    fg = decomp["foreground_probability"][prots].to_numpy(dtype=np.float64)
    fallback = np.where(nat > 1e-8, fg, 0.0)
    return np.where(measured, fallback, np.nan)


def _validate_gate_args(
    threshold: float,
    min_native_counts: float,
    min_fold_over_background: float | None,
    raw_min_count: float = 1.0,
) -> None:
    if isinstance(threshold, (bool, np.bool_)) or not np.isfinite(threshold) or not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1]; got {threshold!r}.")
    if (
        isinstance(min_native_counts, (bool, np.bool_))
        or not np.isfinite(min_native_counts)
        or float(min_native_counts) < 0.0
    ):
        raise ValueError(f"min_native_counts must be finite and >= 0; got {min_native_counts!r}.")
    if min_fold_over_background is not None and (
        isinstance(min_fold_over_background, (bool, np.bool_))
        or not np.isfinite(min_fold_over_background)
        or float(min_fold_over_background) <= 0.0
    ):
        raise ValueError(f"min_fold_over_background must be finite and > 0 when set; got {min_fold_over_background!r}.")
    if (
        isinstance(raw_min_count, (bool, np.bool_))
        or not isinstance(raw_min_count, (int, float, np.integer, np.floating))
        or not np.isfinite(raw_min_count)
        or float(raw_min_count) < 0.0
    ):
        raise ValueError(f"raw_min_count must be finite and >= 0; got {raw_min_count!r}.")


def _compound_positive_mask(
    decomp: Mapping[str, pd.DataFrame],
    prots: list[Any],
    measured: np.ndarray,
    *,
    threshold: float,
    min_native_counts: float = 0.0,
    min_fold_over_background: float | None = None,
) -> np.ndarray:
    pos = _positive_probability_matrix(decomp)
    passed = measured & np.isfinite(pos) & (pos >= float(threshold))
    nat_post_df = decomp.get("native_posterior", decomp["native"])
    nat_post = nat_post_df[prots].to_numpy(dtype=np.float64)
    if float(min_native_counts) > 0.0:
        passed = passed & np.isfinite(nat_post) & (nat_post >= float(min_native_counts))
    if min_fold_over_background is not None:
        bg = decomp["ambient"][prots].to_numpy(dtype=np.float64) + decomp["nonspecific"][prots].to_numpy(
            dtype=np.float64
        )
        bg_ok = np.isfinite(nat_post) & np.isfinite(bg)
        with np.errstate(divide="ignore", invalid="ignore"):
            fold = np.where(bg_ok, (nat_post + bg) / np.fmax(bg, 1e-6), np.nan)
        passed = passed & bg_ok & (fold >= float(min_fold_over_background))
    return passed


def protein_cell_diff(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    threshold: float = 0.5,
    min_native_counts: float = 0.0,
    min_fold_over_background: float | None = None,
    raw_min_count: float = 1.0,
    inplace: bool = False,
    key_prefix: str = "hdprovi_",
    n_draws: int = 10,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Compute per-cell pre/post decontamination count and feature diffs.

    Modeled after ``scCustomize::Add_CellBender_Diff`` and extended for HDProVI's
    decomposed protein noise model (splitting removed signal into ambient soup and
    nonspecific binding) and partial-panel / RNA-only sample masks.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` instance.
    adata
        Optional AnnData or MuData (defaults to ``model.adata``).
    decomp
        Optional pre-computed output from :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`.
    threshold
        Posterior positivity threshold for calling a protein detected post-denoising.
    raw_min_count
        Minimum raw ADT count to count a protein as detected pre-denoising.
    inplace
        If ``True``, also write columns prefixed by ``key_prefix`` into ``adata.obs``.
    key_prefix
        Prefix applied to column names when ``inplace=True`` (default ``"hdprovi_"``).
    n_draws
        Posterior MC draws if ``decomp`` is not supplied.
    batch_size
        Minibatch size if ``decomp`` is not supplied.
    min_native_counts
        A positive call also needs at least this many native counts.
    min_fold_over_background
        A positive call also needs this ratio of native plus background to background. ``None`` skips the rule.

    Returns
    -------
    :class:`pandas.DataFrame`
        Cell-indexed table with columns ``n_proteins_measured``, ``raw_adt_total``,
        ``native_adt_total``, ``ambient_adt_total``, ``nonspecific_adt_total``,
        ``adt_removed``, ``pct_adt_removed``, ``ambient_pct_of_observed``,
        ``nonspecific_pct_of_observed``, ``n_proteins_raw``, ``n_proteins_positive``,
        ``n_proteins_diff``, and ``pct_proteins_diff``. RNA-only cells (zero measured
        proteins) receive ``NaN`` for count and percentage metrics.
    """
    target = model._validate_anndata(adata)
    _validate_gate_args(threshold, min_native_counts, min_fold_over_background, raw_min_count=raw_min_count)
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )

    native_df = decomp["native"]
    prots = list(native_df.columns)
    raw_full = _raw_protein_frame(model, target, row_index=native_df.index)
    raw_df = raw_full[[_lookup_col(raw_full, p) for p in prots]]

    raw = raw_df.to_numpy(dtype=np.float64)
    nat = _measured_native(model, target, native_df)
    amb = decomp["ambient"][prots].to_numpy(dtype=np.float64)
    nsp = decomp["nonspecific"][prots].to_numpy(dtype=np.float64)
    obs = decomp["observed"][prots].to_numpy(dtype=np.float64)

    measured = np.isfinite(nat)
    n_meas = measured.sum(axis=1)
    has_meas = n_meas > 0

    def _masked_sum(arr: np.ndarray) -> np.ndarray:
        vals = np.where(measured & np.isfinite(arr), arr, 0.0).sum(axis=1)
        return np.where(has_meas, vals, np.nan)

    raw_tot = _masked_sum(raw)
    nat_tot = _masked_sum(nat)
    amb_tot = _masked_sum(amb)
    nsp_tot = _masked_sum(nsp)
    obs_tot = _masked_sum(obs)

    adt_removed = raw_tot - nat_tot
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_removed = np.where(
            ~has_meas,
            np.nan,
            np.where(raw_tot > 0.0, 100.0 * adt_removed / raw_tot, np.where(adt_removed == 0.0, 0.0, np.nan)),
        )
        amb_pct = np.where(
            ~has_meas,
            np.nan,
            np.where(obs_tot > 0.0, 100.0 * amb_tot / obs_tot, np.where(amb_tot == 0.0, 0.0, np.nan)),
        )
        nsp_pct = np.where(
            ~has_meas,
            np.nan,
            np.where(obs_tot > 0.0, 100.0 * nsp_tot / obs_tot, np.where(nsp_tot == 0.0, 0.0, np.nan)),
        )

    n_prot_raw = np.where(has_meas, (measured & (raw >= float(raw_min_count))).sum(axis=1).astype(float), np.nan)
    pos_passed = _compound_positive_mask(
        decomp,
        prots,
        measured,
        threshold=threshold,
        min_native_counts=min_native_counts,
        min_fold_over_background=min_fold_over_background,
    )
    n_prot_pos = np.where(has_meas, pos_passed.sum(axis=1).astype(float), np.nan)
    n_prot_diff = n_prot_raw - n_prot_pos
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_prot_diff = np.where(
            ~has_meas,
            np.nan,
            np.where(n_prot_raw > 0.0, 100.0 * n_prot_diff / n_prot_raw, np.where(n_prot_diff == 0.0, 0.0, np.nan)),
        )

    out = pd.DataFrame(
        {
            "n_proteins_measured": n_meas.astype(int),
            "raw_adt_total": raw_tot,
            "native_adt_total": nat_tot,
            "ambient_adt_total": amb_tot,
            "nonspecific_adt_total": nsp_tot,
            "adt_removed": adt_removed,
            "pct_adt_removed": pct_removed,
            "ambient_pct_of_observed": amb_pct,
            "nonspecific_pct_of_observed": nsp_pct,
            "n_proteins_raw": n_prot_raw,
            "n_proteins_positive": n_prot_pos,
            "n_proteins_diff": n_prot_diff,
            "pct_proteins_diff": pct_prot_diff,
        },
        index=native_df.index,
    )

    if inplace:
        if target.obs_names.equals(out.index):
            for col in out.columns:
                target.obs[f"{key_prefix}{col}"] = out[col].to_numpy()
        else:
            for col in out.columns:
                target.obs[f"{key_prefix}{col}"] = pd.Series(out[col].to_numpy(), index=out.index).reindex(
                    target.obs_names
                )

    return out


def summarize_cell_diff_by_sample(
    model: HDProVI,
    cell_diff: pd.DataFrame,
    adata: AnnData | Any | None = None,
) -> pd.DataFrame:
    """Aggregate per-cell decontamination diffs into a compact per-sample summary table.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` model.
    cell_diff
        Output of :func:`protein_cell_diff`.
    adata
        AnnData or MuData to use. Defaults to the object the model was set up with.
    """
    target = model._validate_anndata(adata)
    samples = _sample_labels_for_obs(model, target, row_index=cell_diff.index)
    df = cell_diff.copy()
    df["_sample"] = samples

    rows: list[dict[str, Any]] = []
    for sid in [str(s) for s in model.sample_order]:
        sub = df[df["_sample"] == sid]
        if len(sub) == 0:
            continue
        meas = sub[sub["n_proteins_measured"] > 0]
        rows.append(
            {
                "sample": sid,
                "n_cells": int(len(sub)),
                "n_measured_cells": int(len(meas)),
                "median_raw_adt_total": float(np.nanmedian(meas["raw_adt_total"])) if len(meas) else float("nan"),
                "median_native_adt_total": float(np.nanmedian(meas["native_adt_total"])) if len(meas) else float("nan"),
                "median_pct_adt_removed": float(np.nanmedian(meas["pct_adt_removed"])) if len(meas) else float("nan"),
                "median_ambient_pct": float(np.nanmedian(meas["ambient_pct_of_observed"]))
                if len(meas)
                else float("nan"),
                "median_nonspecific_pct": float(np.nanmedian(meas["nonspecific_pct_of_observed"]))
                if len(meas)
                else float("nan"),
                "median_n_proteins_diff": float(np.nanmedian(meas["n_proteins_diff"])) if len(meas) else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("sample") if rows else pd.DataFrame()


def protein_feature_diff(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    group_key: str | None = None,
    threshold: float = 0.5,
    min_native_counts: float = 0.0,
    min_fold_over_background: float | None = None,
    raw_min_count: float = 1.0,
    n_draws: int = 10,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Compute per-protein summed count diffs before vs. after HDProVI denoising.

    Modeled after ``scCustomize::CellBender_Feature_Diff`` and extended with
    explicit ``ambient_sum`` / ``nonspecific_sum`` attribution, positivity-call
    shifts, partial-panel masking, and optional per-group (e.g., sample or
    cell-type) stratification.

    Parameters
    ----------
    model
        A trained :class:`~hdprovi.HDProVI` instance.
    adata
        Optional AnnData or MuData (defaults to ``model.adata``).
    decomp
        Optional pre-computed output from :meth:`~hdprovi.HDProVI.get_protein_noise_decomposition`.
    group_key
        Optional ``obs`` column name (or ``model.sample_key``) to stratify feature
        diffs by group (e.g., sample or cell type). When ``None``, summarizes
        cohort-wide indexed by protein name.
    threshold
        Posterior positivity threshold for denoised cell-level detection counts.
    raw_min_count
        Minimum raw ADT count for pre-denoising detection counts.
    n_draws
        Posterior MC draws if ``decomp`` is not supplied.
    batch_size
        Minibatch size if ``decomp`` is not supplied.
    min_native_counts
        A positive call also needs at least this many native counts.
    min_fold_over_background
        A positive call also needs this ratio of native plus background to background. ``None`` skips the rule.

    Returns
    -------
    :class:`pandas.DataFrame`
        Sorted descending by ``pct_diff``. Columns: ``n_measured_cells``, ``raw_sum``,
        ``native_sum``, ``ambient_sum``, ``nonspecific_sum``, ``observed_sum``,
        ``count_diff``, ``pct_diff``, ``ambient_pct``, ``nonspecific_pct``,
        ``n_cells_raw_pos``, ``n_cells_denoised_pos``, ``pct_cells_diff`` (plus
        ``group`` and ``protein`` columns when ``group_key`` is provided).
    """
    target = model._validate_anndata(adata)
    _validate_gate_args(threshold, min_native_counts, min_fold_over_background, raw_min_count=raw_min_count)
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_draws=n_draws, batch_size=batch_size, impute_unmeasured=False
        )

    native_df = decomp["native"]
    prots = list(native_df.columns)
    raw_full = _raw_protein_frame(model, target, row_index=native_df.index)
    raw_df = raw_full[[_lookup_col(raw_full, p) for p in prots]]
    stained_mask = _stained_cell_mask(model, target, native_df.index)
    nat_arr = _measured_native(model, target, native_df)
    pos_passed_mat = _compound_positive_mask(
        decomp,
        prots,
        np.isfinite(nat_arr),
        threshold=threshold,
        min_native_counts=min_native_counts,
        min_fold_over_background=min_fold_over_background,
    )

    raw_arr = raw_df.to_numpy(dtype=np.float64)
    amb_arr = decomp["ambient"][prots].to_numpy(dtype=np.float64)
    nsp_arr = decomp["nonspecific"][prots].to_numpy(dtype=np.float64)
    obs_arr = decomp["observed"][prots].to_numpy(dtype=np.float64)

    def _summarize_slice(mask_rows: np.ndarray, group_label: str | None) -> list[dict[str, Any]]:
        eff_rows = mask_rows & stained_mask
        out_rows: list[dict[str, Any]] = []
        for j, prot in enumerate(prots):
            nat_col = nat_arr[eff_rows, j]
            valid = np.isfinite(nat_col)
            n_meas = int(valid.sum())
            if n_meas == 0:
                rec: dict[str, Any] = {
                    "protein": prot,
                    "n_measured_cells": 0,
                    "raw_sum": float("nan"),
                    "native_sum": float("nan"),
                    "ambient_sum": float("nan"),
                    "nonspecific_sum": float("nan"),
                    "observed_sum": float("nan"),
                    "count_diff": float("nan"),
                    "pct_diff": float("nan"),
                    "ambient_pct": float("nan"),
                    "nonspecific_pct": float("nan"),
                    "n_cells_raw_pos": 0,
                    "n_cells_denoised_pos": 0,
                    "pct_cells_diff": float("nan"),
                }
            else:
                raw_v = raw_arr[eff_rows, j][valid]
                nat_v = nat_col[valid]
                amb_v = amb_arr[eff_rows, j][valid]
                nsp_v = nsp_arr[eff_rows, j][valid]
                obs_v = obs_arr[eff_rows, j][valid]
                pos_ok_v = pos_passed_mat[eff_rows, j][valid]

                raw_sum = float(np.sum(raw_v))
                nat_sum = float(np.sum(nat_v))
                amb_sum = float(np.sum(amb_v))
                nsp_sum = float(np.sum(nsp_v))
                obs_sum = float(np.sum(obs_v))
                count_diff = raw_sum - nat_sum
                pct_diff = (
                    100.0 * count_diff / raw_sum if raw_sum > 0.0 else (0.0 if count_diff == 0.0 else float("nan"))
                )
                amb_pct = 100.0 * amb_sum / obs_sum if obs_sum > 0.0 else (0.0 if amb_sum == 0.0 else float("nan"))
                nsp_pct = 100.0 * nsp_sum / obs_sum if obs_sum > 0.0 else (0.0 if nsp_sum == 0.0 else float("nan"))
                n_raw_pos = int(np.sum(raw_v >= float(raw_min_count)))
                n_den_pos = int(np.sum(pos_ok_v))
                pct_cells_diff = (
                    100.0 * (n_raw_pos - n_den_pos) / n_raw_pos
                    if n_raw_pos > 0
                    else (0.0 if n_den_pos == 0 else float("nan"))
                )
                rec = {
                    "protein": prot,
                    "n_measured_cells": n_meas,
                    "raw_sum": raw_sum,
                    "native_sum": nat_sum,
                    "ambient_sum": amb_sum,
                    "nonspecific_sum": nsp_sum,
                    "observed_sum": obs_sum,
                    "count_diff": count_diff,
                    "pct_diff": pct_diff,
                    "ambient_pct": amb_pct,
                    "nonspecific_pct": nsp_pct,
                    "n_cells_raw_pos": n_raw_pos,
                    "n_cells_denoised_pos": n_den_pos,
                    "pct_cells_diff": pct_cells_diff,
                }
            if group_label is not None:
                rec = {"group": group_label, **rec}
            out_rows.append(rec)
        return out_rows

    if group_key is None:
        all_rows = _summarize_slice(np.ones(len(native_df), dtype=bool), None)
        df = pd.DataFrame(all_rows).set_index("protein") if all_rows else pd.DataFrame()
        if len(df):
            df = df.sort_values("pct_diff", ascending=False, na_position="last")
        return df

    if group_key == model.sample_key:
        group_vals = _sample_labels_for_obs(model, target, row_index=native_df.index)
    else:
        obs_df = model._get_obs_df(target)
        if not obs_df.index.equals(native_df.index):
            obs_df = obs_df.loc[native_df.index]
        if group_key not in obs_df.columns:
            raise KeyError(f"group_key={group_key!r} not found in metadata columns.")
        if obs_df[group_key].isna().any():
            raise ValueError(f"group_key={group_key!r} contains missing values.")
        group_vals = obs_df[group_key].astype(str).to_numpy()

    strat_rows: list[dict[str, Any]] = []
    for g in pd.unique(group_vals):
        strat_rows.extend(_summarize_slice(group_vals == g, str(g)))
    df_strat = pd.DataFrame(strat_rows)
    if len(df_strat):
        df_strat = df_strat.sort_values(["group", "pct_diff"], ascending=[True, False], na_position="last").reset_index(
            drop=True
        )
    return df_strat
