"""Protein-level diagnostics: collapse, ambient/isotype calibration, and RNA-protein concordance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from scvi import REGISTRY_KEYS

from ._report import DiagnosticFlag, DiagnosticReport, DiagnosticThresholds

if TYPE_CHECKING:
    from collections.abc import Mapping

    from anndata import AnnData

    from hdprovi.model._hdprovi import HDProVI


def _dense_array(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray(matrix.toarray(), dtype=np.float64)
    if isinstance(matrix, pd.DataFrame):
        return matrix.to_numpy(dtype=np.float64)
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=np.float64)
    return np.asarray(matrix, dtype=np.float64)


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


def _raw_protein_frame(model: HDProVI, adata: Any) -> pd.DataFrame:
    manager = model.get_anndata_manager(adata)
    prot_mat = manager.get_from_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY)
    names = [str(n) for n in manager.get_state_registry(REGISTRY_KEYS.PROTEIN_EXP_KEY).column_names]
    return pd.DataFrame(_dense_array(prot_mat), index=adata.obs_names, columns=names)


def _raw_rna_column(model: HDProVI, adata: Any, gene: str) -> np.ndarray:
    manager = model.get_anndata_manager(adata)
    x_reg = manager.get_state_registry(REGISTRY_KEYS.X_KEY)
    genes = [str(g) for g in x_reg.column_names]
    if gene not in genes:
        raise KeyError(f"Gene {gene!r} is absent from the registered RNA axis.")
    idx = genes.index(gene)
    x_mat = manager.get_from_registry(REGISTRY_KEYS.X_KEY)
    col = x_mat[:, idx]
    if sparse.issparse(col):
        return np.asarray(col.toarray(), dtype=np.float64).reshape(-1)
    return np.asarray(col, dtype=np.float64).reshape(-1)


def check_protein_collapse(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    thresholds: DiagnosticThresholds | None = None,
    n_samples: int = 10,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Detect switched-off or low-signal proteins across measured cells.

    Evaluates each non-isotype protein exclusively on cells where it is measured
    (finite entries in ``decomp["native"]``), flagging:
    - ``PROTEIN_SWITCHED_OFF`` (``FAIL``) when raw expression is non-trivial
      (``mean_raw >= min_raw_mean_for_collapse``) but ``p95_fg_prob < switched_off_fg_p95``
      or ``native_fraction < switched_off_native_fraction``.
    - ``PROTEIN_LOW_SIGNAL`` (``WARN``) when ``native_fraction < low_signal_native_fraction``.
    """
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model.adata if adata is None else adata
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_samples=n_samples, batch_size=batch_size, mask_unmeasured=True
        )

    raw_df = _raw_protein_frame(model, target)
    native_df = decomp["native"]
    ambient_df = decomp["ambient"]
    nsp_df = decomp["nonspecific"]
    obs_df = decomp["observed"]
    fg_df = decomp["foreground_probability"]
    pos_df = decomp["positive_probability"]

    rows: list[dict[str, Any]] = []
    flags: list[DiagnosticFlag] = []

    for prot in native_df.columns:
        nat = native_df[prot].to_numpy(dtype=np.float64)
        valid = np.isfinite(nat)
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
                    "mean_pos_prob": float("nan"),
                    "p95_pos_prob": float("nan"),
                    "spearman_raw_native": float("nan"),
                    "status": "UNMEASURED",
                }
            )
            continue

        raw_v = raw_df[prot].to_numpy(dtype=np.float64)[valid]
        nat_v = nat[valid]
        amb_v = ambient_df[prot].to_numpy(dtype=np.float64)[valid]
        nsp_v = nsp_df[prot].to_numpy(dtype=np.float64)[valid]
        obs_v = obs_df[prot].to_numpy(dtype=np.float64)[valid]
        fg_v = fg_df[prot].to_numpy(dtype=np.float64)[valid]
        pos_v = pos_df[prot].to_numpy(dtype=np.float64)[valid]

        mean_raw = float(np.mean(raw_v))
        mean_nat = float(np.mean(nat_v))
        mean_amb = float(np.mean(amb_v))
        mean_nsp = float(np.mean(nsp_v))
        mean_obs = float(np.mean(obs_v))
        denom = max(mean_obs, 1e-12)
        native_fraction = mean_nat / denom
        ambient_fraction = mean_amb / denom
        mean_fg = float(np.nanmean(fg_v))
        p95_fg = float(np.nanpercentile(fg_v, 95))
        finite_pos = pos_v[np.isfinite(pos_v)]
        mean_pos = float(np.mean(finite_pos)) if finite_pos.size else float("nan")
        p95_pos = float(np.percentile(finite_pos, 95)) if finite_pos.size else float("nan")
        rho = _safe_spearman(raw_v, nat_v)

        status = "OK"
        if mean_raw >= thr.min_raw_mean_for_collapse and (
            p95_fg < thr.switched_off_fg_p95 or native_fraction < thr.switched_off_native_fraction
        ):
            status = "FAIL"
            flags.append(
                DiagnosticFlag(
                    code="PROTEIN_SWITCHED_OFF",
                    severity="FAIL",
                    scope="protein",
                    target=str(prot),
                    value=float(native_fraction),
                    threshold=float(thr.switched_off_native_fraction),
                    message=(
                        f"Protein {prot!r} collapsed to background (mean_raw={mean_raw:.2f}, "
                        f"native_fraction={native_fraction:.3f}, p95_fg_prob={p95_fg:.3f})."
                    ),
                )
            )
        elif mean_raw >= thr.min_raw_mean_for_collapse and native_fraction < thr.low_signal_native_fraction:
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
                        f"(native_fraction={native_fraction:.3f} < {thr.low_signal_native_fraction:.2f})."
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
                "mean_pos_prob": mean_pos,
                "p95_pos_prob": p95_pos,
                "spearman_raw_native": rho,
                "status": status,
            }
        )

    table = pd.DataFrame(rows).set_index("protein") if rows else pd.DataFrame()
    n_switched_off = sum(f.code == "PROTEIN_SWITCHED_OFF" for f in flags)
    return DiagnosticReport(
        flags=flags,
        tables={"protein_collapse": table},
        metrics={
            "n_proteins_checked": int(len(rows)),
            "n_proteins_switched_off": int(n_switched_off),
        },
        thresholds=thr,
    )


def check_ambient_isotype_calibration(
    model: HDProVI,
    adata: AnnData | Any | None = None,
    *,
    decomp: Mapping[str, pd.DataFrame] | None = None,
    thresholds: DiagnosticThresholds | None = None,
    n_samples: int = 10,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Audit isotype control leakage and ambient calibration drift."""
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model.adata if adata is None else adata
    mode = getattr(model.module, "protein_noise_model", "totalvi")
    flags: list[DiagnosticFlag] = []
    metrics: dict[str, Any] = {}

    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_samples=n_samples, batch_size=batch_size, mask_unmeasured=True
        )

    raw_df = _raw_protein_frame(model, target)
    rows: list[dict[str, Any]] = []

    # 1. Isotype leakage check (only when isotypes are configured)
    isotypes = list(getattr(model, "isotype_names", None) or [])
    if mode == "ambient_isotype" and isotypes:
        full_decomp = model._protein_decomposition(
            target, None, n_samples, batch_size, drop_isotypes=False, mask_unmeasured=True
        )
        max_iso_native = 0.0
        for iso in isotypes:
            if iso not in full_decomp["native"].columns:
                continue
            nat_iso = full_decomp["native"][iso].to_numpy(dtype=np.float64)
            valid = np.isfinite(nat_iso)
            if not valid.any():
                continue
            iso_nat_mean = float(np.mean(np.abs(nat_iso[valid])))
            iso_obs_mean = float(np.mean(full_decomp["observed"][iso].to_numpy(dtype=np.float64)[valid]))
            iso_raw_mean = float(np.mean(raw_df[iso].to_numpy(dtype=np.float64)[valid]))
            max_iso_native = max(max_iso_native, iso_nat_mean)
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
            rows.append(
                {
                    "feature": iso,
                    "role": "isotype",
                    "mean_raw": iso_raw_mean,
                    "mean_ambient": float(np.mean(full_decomp["ambient"][iso].to_numpy(dtype=np.float64)[valid])),
                    "mean_nonspecific": float(
                        np.mean(full_decomp["nonspecific"][iso].to_numpy(dtype=np.float64)[valid])
                    ),
                    "mean_observed": iso_obs_mean,
                    "log2_obs_over_raw": float(np.log2((iso_obs_mean + 1e-6) / (iso_raw_mean + 1e-6))),
                }
            )
        metrics["max_isotype_native_mean"] = max_iso_native

    # 2. Ambient calibration drift & ambient dominance across biological proteins
    amb_fracs: list[float] = []
    for prot in decomp["ambient"].columns:
        amb = decomp["ambient"][prot].to_numpy(dtype=np.float64)
        obs = decomp["observed"][prot].to_numpy(dtype=np.float64)
        valid = np.isfinite(amb) & np.isfinite(obs)
        if not valid.any():
            continue
        mean_raw = float(np.mean(raw_df[prot].to_numpy(dtype=np.float64)[valid]))
        mean_amb = float(np.mean(amb[valid]))
        mean_obs = float(np.mean(obs[valid]))
        amb_share = mean_amb / max(mean_obs, 1e-12)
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
        if (
            mode != "totalvi"
            and mean_raw >= thr.min_raw_mean_for_collapse
            and abs(log2_ratio) > thr.ambient_drift_log2_warn
        ):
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
                "mean_nonspecific": float(np.mean(decomp["nonspecific"][prot].to_numpy(dtype=np.float64)[valid])),
                "mean_observed": mean_obs,
                "log2_obs_over_raw": log2_ratio,
            }
        )

    metrics["median_ambient_fraction"] = float(np.median(amb_fracs)) if amb_fracs else 0.0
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
    thresholds: DiagnosticThresholds | None = None,
    n_samples: int = 10,
    batch_size: int = 256,
) -> DiagnosticReport:
    """Compare raw vs denoised native protein correlation with cognate RNA markers."""
    thr = DiagnosticThresholds() if thresholds is None else thresholds
    target = model.adata if adata is None else adata
    if decomp is None:
        decomp = model.get_protein_noise_decomposition(
            target, n_samples=n_samples, batch_size=batch_size, mask_unmeasured=True
        )

    raw_df = _raw_protein_frame(model, target)
    native_df = decomp["native"]
    rows: list[dict[str, Any]] = []
    flags: list[DiagnosticFlag] = []

    for prot, gene in marker_pairs.items():
        if prot not in native_df.columns:
            raise KeyError(f"Marker protein {prot!r} is absent from protein decomposition columns.")
        rna_log1p = np.log1p(_raw_rna_column(model, target, gene))
        nat = native_df[prot].to_numpy(dtype=np.float64)
        valid = np.isfinite(nat)
        raw_log1p = np.log1p(raw_df[prot].to_numpy(dtype=np.float64))
        rho_raw = _safe_spearman(raw_log1p[valid], rna_log1p[valid])
        rho_native = _safe_spearman(np.log1p(np.clip(nat[valid], 0.0, None)), rna_log1p[valid])
        delta = rho_native - rho_raw

        if np.isfinite(rho_native) and (
            (np.isfinite(rho_raw) and rho_native < rho_raw - thr.concordance_drop_tol)
            or rho_native < thr.min_concordance_rho
        ):
            flags.append(
                DiagnosticFlag(
                    code="MARKER_CONCORDANCE_DROP",
                    severity="WARN",
                    scope="protein",
                    target=f"{prot}:{gene}",
                    value=rho_native,
                    threshold=thr.min_concordance_rho,
                    message=(
                        f"RNA-protein concordance low or degraded for {prot}/{gene} "
                        f"(rho_raw={rho_raw:.3f}, rho_native={rho_native:.3f})."
                    ),
                )
            )
        rows.append(
            {
                "protein": prot,
                "gene": gene,
                "n_measured_cells": int(valid.sum()),
                "rho_raw": rho_raw,
                "rho_native": rho_native,
                "delta_rho": delta,
            }
        )

    table = pd.DataFrame(rows).set_index("protein") if rows else pd.DataFrame()
    median_rho_native = float(np.nanmedian(table["rho_native"])) if len(table) else float("nan")
    return DiagnosticReport(
        flags=flags,
        tables={"rna_protein_concordance": table},
        metrics={"median_marker_rho_native": median_rho_native},
        thresholds=thr,
    )
