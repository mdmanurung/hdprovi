"""Cached 5-seed runners for HDProVI, totalVI (+ subtracted), MrVI, scVI, dsb, scAR, scPDA, and DecontPro."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .datasets import ARCHIVE_BENCH, get_empty_adt_matrix, load_dataset
from .style import CFG, MC_SAMPLES_EVAL, REPO_ROOT

CACHE_FITS_DIR = ARCHIVE_BENCH / "cache_v2" / "fits"
FALLBACK_FITS_DIR = REPO_ROOT / "experiments" / "figures" / "output" / "cache" / "fits"


def _resolve_tool(env_var: str, cfg_value: str, fallback: str) -> Path:
    val = os.environ.get(env_var) or os.path.expandvars(cfg_value)
    if "${" in val or not val:
        val = fallback
    found = shutil.which(val)
    return Path(found) if found else Path(val)


R_DSB_BIN = _resolve_tool("HDPROVI_RSCRIPT", CFG["environments"]["r_dsb_edger"], "Rscript")
SCAR_PY_BIN = _resolve_tool("HDPROVI_SCAR_PYTHON", CFG["environments"]["scar_scpda_decontpro"], "python")
DECONTX_RLIB = ARCHIVE_BENCH / "r_libs_decontx"

PRECOMP_DIR = Path(os.environ.get("HDPROVI_PRECOMP_DIR", ARCHIVE_BENCH / "precomputed"))
SCPDA_SRC = PRECOMP_DIR / "E_decontpro" / "src" / "scPDA"
PRECOMP_MULE_DSB = PRECOMP_DIR / "A_arbiter" / "arms" / "mule_unstained" / "base_unstained" / "dsb_iso__per_batch__s0" / "native.tsv.gz"
PRECOMP_MULE_SCAR = PRECOMP_DIR / "A_arbiter" / "arms" / "mule_unstained" / "base_unstained"
PRECOMP_DCP = PRECOMP_DIR / "E_decontpro" / "fits_arbiter"


_DATA_CACHE: dict[tuple[str, int], Any] = {}


def _load_cached_dataset(dataset: str, data_seed: int) -> Any:
    """``load_dataset`` once per process; every runner copies ``adata`` before it changes it."""
    if (dataset, data_seed) not in _DATA_CACHE:
        _DATA_CACHE[(dataset, data_seed)] = load_dataset(dataset, data_seed=data_seed)
    return _DATA_CACHE[(dataset, data_seed)]


def fit_dir(arm: str, dataset: str, seed: int) -> Path:
    """Return cache directory for an ``(arm, dataset, seed)`` fit."""
    base = CACHE_FITS_DIR if ARCHIVE_BENCH.exists() else FALLBACK_FITS_DIR
    return base / arm / dataset / f"s{seed}"


def has_cached_fit(arm: str, dataset: str, seed: int, *, require_latent: bool = False) -> bool:
    """Check whether cached fit outputs exist for ``(arm, dataset, seed)``."""
    d = fit_dir(arm, dataset, seed)
    if not (d / "fit_info.json").exists():
        return False
    if arm == "dsb":
        return (d / "dsb.parquet").exists()
    if arm in ("scvi", "mrvi"):
        return (d / "latent_u.parquet").exists()
    if require_latent and not (d / "latent_u.parquet").exists():
        return False
    return (d / "native.parquet").exists()


def load_cached_matrix(arm: str, dataset: str, seed: int, kind: str = "native_posterior") -> pd.DataFrame:
    """Load a cached parquet matrix (e.g., ``native_posterior``, ``native``, ``native_subtracted``, ``gate_compound``, ``dsb``, ``latent_u``)."""
    d = fit_dir(arm, dataset, seed)
    p = d / f"{kind}.parquet"
    if not p.exists() and kind == "native_posterior":
        p = d / "native.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Missing cached matrix {p}")
    return pd.read_parquet(p)


def _extract_trainer_stats(model: Any) -> dict[str, Any]:
    """Read actual trained epochs and final KL weight from a Lightning/scvi-tools model."""
    epochs = None
    final_kl = None
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        epochs = int(getattr(trainer, "current_epoch", 0))
    plan = getattr(getattr(model, "training_plan", None), "kl_weight", None)
    if plan is None and trainer is not None:
        lm = getattr(trainer, "lightning_module", None)
        plan = getattr(lm, "kl_weight", None)
    if plan is not None:
        try:
            final_kl = float(plan)
        except (TypeError, ValueError):
            final_kl = None
    return {"epochs": epochs, "final_kl_weight": final_kl}


def _compute_compound_gate_from_decomp(
    decomp: dict[str, pd.DataFrame],
    *,
    threshold: float,
    min_native_counts: float,
    min_fold_over_background: float,
) -> pd.DataFrame:
    """Exact match to ``HDProVI.gate_proteins()`` computed on the same MC ``decomp`` draw."""
    pos_prob = decomp["positive_probability"]
    cols = pos_prob.columns
    arr = pos_prob.to_numpy(dtype=np.float64)
    valid = np.isfinite(arr)
    passed = arr >= float(threshold)
    nat_df = decomp.get("native_posterior", decomp["native"])
    nat_arr = nat_df[cols].to_numpy(dtype=np.float64)
    if float(min_native_counts) > 0.0:
        passed = passed & (nat_arr >= float(min_native_counts))
    if min_fold_over_background is not None:
        bg_arr = decomp["ambient"][cols].to_numpy(dtype=np.float64) + decomp["nonspecific"][cols].to_numpy(dtype=np.float64)
        fold = (nat_arr + bg_arr) / np.maximum(bg_arr, 1e-6)
        passed = passed & (fold >= float(min_fold_over_background))
    passed = passed & valid
    return pd.DataFrame(passed, index=pos_prob.index, columns=cols, dtype=bool)


def _align_pdc101_index(df: pd.DataFrame, target_index: pd.Index) -> pd.DataFrame:
    """Map legacy ``lane0_<16bp>`` barcodes onto ``<16bp>-0.HTO*.lineage`` with strict 1-to-1 assertion."""
    if len(df.index.intersection(target_index)) == len(target_index):
        return df.reindex(target_index)
    src_bc = [str(x).split("_", 1)[1] if str(x).startswith("lane0_") else str(x) for x in df.index]
    tgt_bc = [str(x).split("-", 1)[0] for x in target_index]
    if len(set(src_bc)) != len(src_bc) or len(set(tgt_bc)) != len(tgt_bc):
        raise ValueError("Non-unique barcode prefixes when aligning pdc101 matrix.")
    if set(src_bc) != set(tgt_bc):
        missing = sorted(set(tgt_bc) - set(src_bc))[:5]
        raise ValueError(f"pdc101 barcode mismatch; missing e.g. {missing}")
    tmp = df.copy()
    tmp.index = src_bc
    out = tmp.loc[tgt_bc].copy()
    out.index = target_index
    return out


def _unstained_holdout_split(adata: Any, seed: int) -> list[np.ndarray] | None:
    """``[train, validation, test]`` positions with every ``sample == "unstained"`` cell held out of training.

    The unstained cells are the N=0 truth for background removal, so no model may fit them.
    Returns ``None`` when the data has no unstained cells.
    """
    if "sample" not in adata.obs:
        return None
    unstained = (adata.obs["sample"].astype(str) == "unstained").to_numpy()
    if not unstained.any():
        return None
    stained = np.random.default_rng(seed).permutation(np.flatnonzero(~unstained))
    n_valid = int(0.1 * len(stained))
    return [np.sort(stained[n_valid:]), np.sort(stained[:n_valid]), np.flatnonzero(unstained)]


def run_hdprovi_arm(
    arm: str,
    dataset: str,
    seed: int,
    *,
    gpu: int = 0,
    data_seed: int = 301,
    init_overrides: dict[str, Any] | None = None,
    train_overrides: dict[str, Any] | None = None,
    heldout_isotype: str | None = None,
    custom_ambient: Any = None,
    unanchored_burden: bool = False,
    blind_unstained: bool | None = None,
    holdout_unstained: bool | None = None,
    max_epochs: int = 150,
    n_epochs_kl_warmup: int = 100,
    mc_samples: int = MC_SAMPLES_EVAL,
) -> Path:
    """Fit one HDProVI arm/seed and cache decomposition, single-draw compound gating, and latents."""
    out = fit_dir(arm, dataset, seed)
    if has_cached_fit(arm, dataset, seed):
        return out

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    import hdprovi

    adata, ambient, isotypes, _ = _load_cached_dataset(dataset, data_seed)
    if custom_ambient is not None:
        ambient = custom_ambient
    if unanchored_burden and ambient is not None:
        ambient = dataclasses.replace(ambient, droplet_counts=None)
    if heldout_isotype is not None:
        isotypes = [iso for iso in isotypes if iso != heldout_isotype]

    adata = adata.copy()
    adata.uns.pop("_scvi_uuid", None)
    # Mulè: the unstained N=0 cells are the evaluation truth; hide their label and keep them out of training
    blind_unstained = (dataset == "mule") if blind_unstained is None else blind_unstained
    holdout_unstained = (dataset == "mule") if holdout_unstained is None else holdout_unstained
    # Build the holdout split before relabelling unstained cells so every unstained cell stays excluded from training.
    split = _unstained_holdout_split(adata, seed) if holdout_unstained else None
    if holdout_unstained and split is None:
        raise ValueError(f"holdout_unstained=True, but {dataset!r} has no cell labelled 'unstained'")
    if blind_unstained and "sample" in adata.obs and (adata.obs["sample"].astype(str) == "unstained").any():
        # Reassign unstained cells randomly within their true batch to stained donors for training only
        # so the sample residual eps(u, sample) cannot learn that these cells are the N=0 evaluation set.
        rng = np.random.default_rng(seed)
        s_str = adata.obs["sample"].astype(str).to_numpy().copy()
        b_str = adata.obs["batch"].astype(str).to_numpy() if "batch" in adata.obs else np.full(adata.n_obs, "b0")
        is_unst = s_str == "unstained"
        for bv in np.unique(b_str[is_unst]):
            donors_in_b = np.unique(s_str[(~is_unst) & (b_str == bv)])
            if len(donors_in_b) == 0:
                donors_in_b = np.unique(s_str[~is_unst])
            idx_u = np.flatnonzero(is_unst & (b_str == bv))
            s_str[idx_u] = rng.choice(donors_in_b, size=len(idx_u), replace=True)
        adata.obs["sample"] = pd.Categorical(s_str)

    scvi.settings.seed = seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    setup_kw: dict[str, Any] = {"protein_expression_obsm_key": "protein", "sample_key": "sample"}
    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        setup_kw["batch_key"] = "batch"
    if "counts" in adata.layers:
        setup_kw["layer"] = "counts"
    hdprovi.HDProVI.setup_anndata(adata, **setup_kw)

    init_kw: dict[str, Any] = {"sample_key": "sample"}
    if (
        arm.startswith("hdprovi_ambient_isotype")
        or arm.startswith("hdprovi_nonneg")
        or arm.startswith("hdprovi_uprior_")
        or arm.startswith("hdprovi_pdrop_")
    ):
        init_kw.update({"protein_noise_model": "ambient_isotype", "ambient_profile": ambient, "isotype_names": isotypes})
    elif arm.startswith("hdprovi_ambient"):
        init_kw.update({"protein_noise_model": "ambient", "ambient_profile": ambient})
    elif arm.startswith("hdprovi_totalvi"):
        init_kw.update({"protein_noise_model": "totalvi"})
    else:
        raise ValueError(f"Unknown HDProVI arm {arm!r}")

    if init_overrides:
        init_kw.update(init_overrides)

    t0 = time.perf_counter()
    if init_overrides:
        from hdprovi.model._hdprovi import _LOADING_CHECKPOINT

        tok = _LOADING_CHECKPOINT.set(True)
        try:
            model = hdprovi.HDProVI(adata, **init_kw)
        finally:
            _LOADING_CHECKPOINT.reset(tok)
    else:
        model = hdprovi.HDProVI(adata, **init_kw)
    train_kw: dict[str, Any] = {
        "max_epochs": max_epochs,
        "n_epochs_kl_warmup": min(n_epochs_kl_warmup, max_epochs),
        "accelerator": "gpu",
        "devices": 1,
        "batch_size": 256,
        "enable_progress_bar": False,
    }
    if split is not None:
        train_kw["external_indexing"] = split
    if train_overrides:
        train_kw.update(train_overrides)
    model.train(**train_kw)
    elapsed = time.perf_counter() - t0
    t_stats = _extract_trainer_stats(model)

    scvi.settings.seed = seed
    decomp = model.get_protein_noise_decomposition(adata, n_draws=mc_samples, batch_size=512)
    gate_cfg = CFG["coexpression"]["compound_gate"]
    calls = _compute_compound_gate_from_decomp(
        decomp,
        threshold=float(gate_cfg["threshold"]),
        min_native_counts=float(gate_cfg["min_native_counts"]),
        min_fold_over_background=float(gate_cfg["min_fold_over_background"]),
    )
    u = model.get_latent_representation(adata, give_z=False)
    z = model.get_latent_representation(adata, give_z=True)

    out.mkdir(parents=True, exist_ok=True)
    for k in ("native", "native_posterior", "ambient", "nonspecific", "positive_probability"):
        decomp[k].to_parquet(out / f"{k}.parquet")
    calls.to_parquet(out / "gate_compound.parquet")
    pd.DataFrame(u, index=adata.obs_names, columns=[f"u{i}" for i in range(u.shape[1])]).to_parquet(out / "latent_u.parquet")
    pd.DataFrame(z, index=adata.obs_names, columns=[f"z{i}" for i in range(z.shape[1])]).to_parquet(out / "latent_z.parquet")
    info = {
        "arm": arm,
        "dataset": dataset,
        "seed": seed,
        "data_seed": data_seed,
        "elapsed_sec": round(elapsed, 2),
        "n_cells": int(adata.n_obs),
        "n_proteins": int(adata.obsm["protein"].shape[1]),
        "mc_samples": int(mc_samples),
        "heldout_isotype": heldout_isotype,
        "unanchored_burden": bool(unanchored_burden),
        "blind_unstained": bool(blind_unstained),
        "holdout_unstained": bool(split is not None),
        "n_train_cells": int(len(split[0])) if split is not None else int(adata.n_obs),
        "init_overrides": init_overrides or {},
        **t_stats,
    }
    (out / "fit_info.json").write_text(json.dumps(info, indent=2))
    print(f"  [fit] {arm}/{dataset}/s{seed} done in {elapsed:.1f}s (kl={t_stats['final_kl_weight']})", flush=True)
    return out


def _totalvi_protein_readouts(model: Any, adata: Any, *, n_samples: int, batch_size: int = 256) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute efficiency-scaled stock ``totalVI`` and background-subtracted ``totalVI`` excess."""
    import torch

    scdl = model._make_data_loader(adata=adata, batch_size=batch_size, shuffle=False)
    prots = list(adata.obsm["protein"].columns)
    stock_parts = []
    sub_parts = []
    with torch.inference_mode():
        for tensors in scdl:
            _, gen = model.module.forward(
                tensors=tensors,
                inference_kwargs={"n_samples": n_samples},
                generative_kwargs={},
                compute_loss=False,
            )
            py_ = gen["py_"]
            py_rate = gen["py_norm_"]
            mix = torch.sigmoid(py_["mixing"]).detach().cpu()  # P(background)
            rf = py_rate["rate_fore"].detach().cpu()
            rb = py_rate["rate_back"].detach().cpu()
            val_stock = (1.0 - mix) * rf
            val_sub = (1.0 - mix) * torch.clamp(rf - rb, min=0.0)
            if val_stock.ndim == 3:
                val_stock = val_stock.mean(dim=0)
                val_sub = val_sub.mean(dim=0)
            stock_parts.append(val_stock.numpy())
            sub_parts.append(val_sub.numpy())
    stock_df = pd.DataFrame(np.vstack(stock_parts), index=adata.obs_names, columns=prots)
    sub_df = pd.DataFrame(np.vstack(sub_parts), index=adata.obs_names, columns=prots)
    return stock_df, sub_df


def run_totalvi_arm(
    dataset: str,
    seed: int,
    *,
    gpu: int = 0,
    data_seed: int = 301,
    max_epochs: int = 150,
    n_epochs_kl_warmup: int = 100,
    mc_samples: int = MC_SAMPLES_EVAL,
) -> Path:
    """Fit stock ``scvi.model.TOTALVI`` with matched KL warm-up and ``include_protein_efficiency=True``."""
    arm = "totalvi_scvitools"
    out = fit_dir(arm, dataset, seed)
    if has_cached_fit(arm, dataset, seed) and (out / "native_subtracted.parquet").exists():
        return out

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    adata, _, _, _ = _load_cached_dataset(dataset, data_seed)
    adata = adata.copy()
    adata.uns.pop("_scvi_uuid", None)
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    setup_kw: dict[str, Any] = {"protein_expression_obsm_key": "protein"}
    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        setup_kw["batch_key"] = "batch"
    if "counts" in adata.layers:
        setup_kw["layer"] = "counts"
    scvi.model.TOTALVI.setup_anndata(adata, **setup_kw)

    t0 = time.perf_counter()
    model = scvi.model.TOTALVI(adata)
    # Mulè: same training cells as HDProVI, the unstained N=0 evaluation cells are never fitted
    split = _unstained_holdout_split(adata, seed) if dataset == "mule" else None
    model.train(
        max_epochs=max_epochs,
        n_epochs_kl_warmup=min(n_epochs_kl_warmup, max_epochs),
        accelerator="gpu",
        devices=1,
        batch_size=256,
        enable_progress_bar=False,
        external_indexing=split,
    )
    elapsed = time.perf_counter() - t0
    t_stats = _extract_trainer_stats(model)

    scvi.settings.seed = seed
    native, native_sub = _totalvi_protein_readouts(model, adata, n_samples=mc_samples, batch_size=256)
    u = model.get_latent_representation()

    out.mkdir(parents=True, exist_ok=True)
    native.to_parquet(out / "native.parquet")
    native_sub.to_parquet(out / "native_subtracted.parquet")
    pd.DataFrame(u, index=adata.obs_names, columns=[f"u{i}" for i in range(u.shape[1])]).to_parquet(out / "latent_u.parquet")
    (out / "fit_info.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "dataset": dataset,
                "seed": seed,
                "elapsed_sec": round(elapsed, 2),
                "scvi": scvi.__version__,
                "mc_samples": int(mc_samples),
                "include_protein_efficiency": True,
                "holdout_unstained": split is not None,
                "n_epochs_kl_warmup": min(n_epochs_kl_warmup, max_epochs),
                **t_stats,
            },
            indent=2,
        )
    )
    print(f"  [fit] {arm}/{dataset}/s{seed} done in {elapsed:.1f}s (kl={t_stats['final_kl_weight']})", flush=True)
    return out


def _get_per_batch_empty_adt(
    dataset: str,
    adata: Any,
    proteins: list[str],
    *,
    data_seed: int = 301,
) -> dict[str, np.ndarray] | None:
    """Return per-batch empty-droplet ADT matrices where batch tags exist."""
    if dataset.startswith("sim_"):
        _, _, _, extra = load_dataset(dataset, data_seed=data_seed)
        empties = extra["empties"]
        raw = empties["raw_counts"].tocsr()
        barcodes = np.asarray(empties["raw_barcodes"])
        feats = list(empties["feature_names"])
        col_idx = [feats.index(p) for p in proteins]
        is_empty = ~np.isin(barcodes, adata.obs_names.to_numpy())
        d_batch = np.asarray(empties["droplet_batch"])
        out: dict[str, np.ndarray] = {}
        for b in sorted(adata.obs["batch"].astype(str).unique()):
            bm = is_empty & (d_batch == b)
            if bm.any():
                out[b] = raw[bm][:, col_idx].toarray()
        return out if out else None
    return None


def _run_dsb_single(cells_df: pd.DataFrame, emp_mat: np.ndarray, isotypes: list[str], out_dir: Path, tag: str) -> pd.DataFrame:
    proteins = list(cells_df.columns)
    if emp_mat.shape[0] > 50000:
        sub_idx = np.random.default_rng(0).choice(emp_mat.shape[0], size=50000, replace=False)
        emp_mat = emp_mat[sub_idx]
    cells_csv = out_dir / f"_cells_{tag}.csv"
    empty_csv = out_dir / f"_empty_{tag}.csv"
    out_csv = out_dir / f"_dsb_out_{tag}.csv"
    cells_df.to_csv(cells_csv)
    pd.DataFrame(emp_mat, columns=proteins).to_csv(empty_csv, index=False)
    iso_vec = ",".join(f'"{x}"' for x in isotypes if x in proteins)
    r_code = (
        "suppressPackageStartupMessages(library(dsb)); "
        f"cells <- t(as.matrix(read.csv('{cells_csv}', row.names=1, check.names=FALSE))); "
        f"empty <- t(as.matrix(read.csv('{empty_csv}', check.names=FALSE))); "
        f"isos <- c({iso_vec}); "
        "res <- DSBNormalizeProtein(cell_protein_matrix=cells, empty_drop_matrix=empty, denoise.counts=TRUE, "
        "use.isotype.control=(length(isos) > 0), isotype.control.name.vec=if(length(isos) > 0) isos else NULL); "
        f"write.csv(t(res), '{out_csv}')"
    )
    subprocess.run([str(R_DSB_BIN), "-e", r_code], check=True)
    res_df = pd.read_csv(out_csv, index_col=0).reindex(index=cells_df.index, columns=proteins)
    for p in (cells_csv, empty_csv, out_csv):
        p.unlink(missing_ok=True)
    return res_df


def run_dsb_arm(dataset: str, *, data_seed: int = 301) -> Path | None:
    """Run per-batch ``dsb 2.0.1`` using true empty droplets (reusing verified Mulè archive run)."""
    arm = "dsb"
    out = fit_dir(arm, dataset, 0)
    if (out / "dsb.parquet").exists() and (out / "fit_info.json").exists():
        return out
    if not R_DSB_BIN.exists():
        return None

    adata, _, isotypes, _ = load_dataset(dataset, data_seed=data_seed)
    prot_df = adata.obsm["protein"].astype(float)
    proteins = list(prot_df.columns)
    out.mkdir(parents=True, exist_ok=True)

    if dataset == "mule" and PRECOMP_MULE_DSB.exists():
        t0 = time.perf_counter()
        dsb_df = pd.read_csv(PRECOMP_MULE_DSB, sep="\t", index_col=0)
        assert set(adata.obs_names) == set(dsb_df.index), "Mulè dsb cell mismatch"
        assert set(proteins) == set(dsb_df.columns), "Mulè dsb protein mismatch"
        dsb_df = dsb_df.loc[adata.obs_names, proteins]
        dsb_df.to_parquet(out / "dsb.parquet")
        (out / "fit_info.json").write_text(
            json.dumps({"arm": arm, "dataset": dataset, "seed": 0, "per_batch": True, "source": str(PRECOMP_MULE_DSB), "elapsed_sec": round(time.perf_counter() - t0, 2)}, indent=2)
        )
        print(f"  [fit] dsb/{dataset}/s0 loaded verified true-empty-droplet matrix", flush=True)
        return out

    t0 = time.perf_counter()
    per_batch_emp = _get_per_batch_empty_adt(dataset, adata, proteins, data_seed=data_seed)
    has_multi = "batch" in adata.obs and adata.obs["batch"].nunique() > 1
    if per_batch_emp is not None and has_multi:
        parts = []
        for b in sorted(adata.obs["batch"].astype(str).unique()):
            mask_b = (adata.obs["batch"].astype(str) == b).to_numpy()
            parts.append(_run_dsb_single(prot_df.iloc[mask_b], per_batch_emp[b], isotypes, out, b.replace("/", "_")))
        dsb_df = pd.concat(parts).loc[adata.obs_names, proteins]
        emp_mode = "per_batch_true_empty"
    else:
        emp = get_empty_adt_matrix(dataset, data_seed=data_seed)
        if emp is None:
            return None
        emp_mat, emp_prots = emp
        if emp_prots != proteins:
            idx = [emp_prots.index(p) for p in proteins]
            emp_mat = emp_mat[:, idx]
        if has_multi:
            parts = []
            for b in sorted(adata.obs["batch"].astype(str).unique()):
                mask_b = (adata.obs["batch"].astype(str) == b).to_numpy()
                parts.append(_run_dsb_single(prot_df.iloc[mask_b], emp_mat, isotypes, out, b.replace("/", "_")))
            dsb_df = pd.concat(parts).loc[adata.obs_names, proteins]
            emp_mode = "per_batch_cells_pooled_empty"
        else:
            dsb_df = _run_dsb_single(prot_df, emp_mat, isotypes, out, "all")
            emp_mode = "single_batch"

    elapsed = time.perf_counter() - t0
    dsb_df.to_parquet(out / "dsb.parquet")
    (out / "fit_info.json").write_text(
        json.dumps({"arm": arm, "dataset": dataset, "seed": 0, "per_batch": has_multi, "empty_mode": emp_mode, "elapsed_sec": round(elapsed, 2)}, indent=2)
    )
    print(f"  [fit] dsb/{dataset}/s0 done ({emp_mode}) in {elapsed:.1f}s", flush=True)
    return out


def time_scar(prot_df: pd.DataFrame, ambient_profile: np.ndarray, work_dir: Path, *, seed: int, gpu: int = 0) -> dict[str, float]:
    """Fit scAR once on ``prot_df`` in its own process and return wall time (s) and peak GPU memory (MiB)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    in_pq, amb_npy, res_json = work_dir / "scar_in.parquet", work_dir / "scar_amb.npy", work_dir / "scar_time.json"
    prot_df.to_parquet(in_pq)
    np.save(amb_npy, ambient_profile)
    py_code = (
        f"import os, json, time; os.environ['CUDA_VISIBLE_DEVICES']='{gpu}'; "
        "import numpy as np, pandas as pd, torch; "
        "from scar import model as scar_model; "
        f"torch.manual_seed({seed}); np.random.seed({seed}); torch.cuda.reset_peak_memory_stats(); "
        f"df = pd.read_parquet('{in_pq}'); amb = pd.DataFrame([np.load('{amb_npy}')], columns=df.columns); "
        "t0 = time.perf_counter(); "
        "m = scar_model(raw_count=df, ambient_profile=amb, feature_type='ADT', device='cuda'); "
        "m.train(epochs=200, batch_size=256, verbose=False); m.inference(batch_size=256); "
        f"json.dump({{'elapsed_sec': time.perf_counter() - t0, 'peak_vram_mib': torch.cuda.max_memory_allocated() / 1024**2}}, open('{res_json}', 'w'))"
    )
    subprocess.run([str(SCAR_PY_BIN), "-c", py_code], check=True)
    return json.loads(res_json.read_text())


def time_dsb(prot_df: pd.DataFrame, empty_matrix: np.ndarray, isotypes: list[str], work_dir: Path) -> float:
    """Wall time (s) of one ``dsb`` normalisation of ``prot_df`` against ``empty_matrix`` (CPU, R)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _run_dsb_single(prot_df, empty_matrix, isotypes, work_dir, "timing")
    return time.perf_counter() - t0


def _get_per_batch_ambient_profiles(dataset: str, adata: Any, proteins: list[str], ambient: Any, extra: dict[str, Any], data_seed: int) -> dict[str, np.ndarray]:
    if dataset.startswith("sim_"):
        from hdprovi.preprocessing import estimate_adt_ambient

        empties = extra["empties"]
        raw = empties["raw_counts"].tocsr()
        barcodes = np.asarray(empties["raw_barcodes"])
        feats = list(empties["feature_names"])
        d_batch = np.asarray(empties["droplet_batch"])
        profs: dict[str, np.ndarray] = {}
        for b in sorted(adata.obs["batch"].astype(str).unique()):
            rows = np.flatnonzero(d_batch == b)
            cells = adata.obs_names[adata.obs["batch"].astype(str) == b]
            amb_b = estimate_adt_ambient(raw[rows], barcodes[rows], cells, feats, adt_features=proteins)
            p = np.clip(np.asarray(amb_b.profile, dtype=np.float64), 1e-12, None)
            profs[b] = p / p.sum()
        return profs
    if "ambient_per_batch" in extra and isinstance(extra["ambient_per_batch"], dict):
        profs = {}
        for b in sorted(adata.obs["batch"].astype(str).unique()):
            amb_b = extra["ambient_per_batch"][b]
            p = np.clip(np.asarray(amb_b.profile, dtype=np.float64).ravel(), 1e-12, None)
            profs[b] = p / p.sum()
        return profs
    p = np.asarray(ambient.profile, dtype=np.float64)
    if p.ndim == 2:
        p = p.mean(axis=0)
    p = np.clip(p, 1e-12, None)
    p = p / p.sum()
    batches = sorted(adata.obs["batch"].astype(str).unique()) if "batch" in adata.obs else ["b0"]
    return dict.fromkeys(batches, p)


def run_scar_arm(dataset: str, seed: int, *, gpu: int = 0, data_seed: int = 301) -> Path | None:
    """Run per-batch ``scAR 0.7.0`` (isolated scAR env) with batch-specific ambient profiles."""
    arm = "scar"
    out = fit_dir(arm, dataset, seed)
    if has_cached_fit(arm, dataset, seed):
        return out
    if not SCAR_PY_BIN.exists():
        return None

    adata, ambient, _, extra = load_dataset(dataset, data_seed=data_seed)
    prot_df = adata.obsm["protein"].astype(float)
    proteins = list(prot_df.columns)
    out.mkdir(parents=True, exist_ok=True)

    # Reuse verified per-batch scAR matrices on Mulè for seeds 20261107..09
    pre_m = PRECOMP_MULE_SCAR / f"scar__per_batch__s{seed}" / "native.parquet"
    if dataset == "mule" and pre_m.exists():
        df_m = pd.read_parquet(pre_m)
        assert set(adata.obs_names) == set(df_m.index) and set(proteins) == set(df_m.columns)
        df_m.loc[adata.obs_names, proteins].to_parquet(out / "native.parquet")
        (out / "fit_info.json").write_text(json.dumps({"arm": arm, "dataset": dataset, "seed": seed, "per_batch": True, "source": str(pre_m)}, indent=2))
        print(f"  [fit] scar/{dataset}/s{seed} loaded verified per-batch cache", flush=True)
        return out

    if ambient is None and "ambient_per_batch" not in extra:
        return None
    per_batch_prof = _get_per_batch_ambient_profiles(dataset, adata, proteins, ambient, extra, data_seed)
    batches = sorted(per_batch_prof.keys())
    has_batch_col = "batch" in adata.obs and adata.obs["batch"].nunique() > 1

    t0 = time.perf_counter()
    parts = []
    for b in batches:
        tag = b.replace("/", "_")
        mask_b = (adata.obs["batch"].astype(str) == b).to_numpy() if has_batch_col else np.ones(adata.n_obs, dtype=bool)
        sub_df = prot_df.iloc[mask_b]
        in_pq = out / f"_scar_in_{tag}.parquet"
        amb_npy = out / f"_scar_amb_{tag}.npy"
        out_pq = out / f"_scar_out_{tag}.parquet"
        sub_df.to_parquet(in_pq)
        np.save(amb_npy, per_batch_prof[b])
        py_code = (
            f"import os; os.environ['CUDA_VISIBLE_DEVICES']='{gpu}'; "
            "import numpy as np, pandas as pd, torch; "
            "from scar import model as scar_model; "
            f"torch.manual_seed({seed}); np.random.seed({seed}); "
            f"df = pd.read_parquet('{in_pq}'); amb = np.load('{amb_npy}'); "
            "amb_df = pd.DataFrame([amb], columns=df.columns); "
            "m = scar_model(raw_count=df, ambient_profile=amb_df, feature_type='ADT', device='cuda' if torch.cuda.is_available() else 'cpu'); "
            "m.train(epochs=200, batch_size=256, verbose=False); "
            "m.inference(batch_size=256); "
            f"pd.DataFrame(m.native_counts.toarray(), index=df.index, columns=df.columns).to_parquet('{out_pq}')"
        )
        subprocess.run([str(SCAR_PY_BIN), "-c", py_code], check=True)
        parts.append(pd.read_parquet(out_pq))
        for tmp_p in (in_pq, amb_npy, out_pq):
            tmp_p.unlink(missing_ok=True)
    full_df = pd.concat(parts).loc[adata.obs_names, proteins]
    elapsed = time.perf_counter() - t0
    full_df.to_parquet(out / "native.parquet")
    (out / "fit_info.json").write_text(
        json.dumps({"arm": arm, "dataset": dataset, "seed": seed, "per_batch": has_batch_col, "n_batches": len(batches), "elapsed_sec": round(elapsed, 2)}, indent=2)
    )
    print(f"  [fit] scar/{dataset}/s{seed} done ({len(batches)} batches) in {elapsed:.1f}s", flush=True)
    return out


def run_scpda_arm(dataset: str, seed: int, *, gpu: int = 0, data_seed: int = 301) -> Path | None:
    """Run per-batch ``scPDA 0.6.0`` (no empty droplets), reusing verified cached runs on Mulè/PDC101."""
    arm = "scpda"
    out = fit_dir(arm, dataset, seed)
    if has_cached_fit(arm, dataset, seed):
        return out
    if not SCPDA_SRC.exists():
        return None

    adata, _, _, _ = load_dataset(dataset, data_seed=data_seed)
    prot_df = adata.obsm["protein"].astype(float)
    proteins = list(prot_df.columns)
    out.mkdir(parents=True, exist_ok=True)

    pre_key = "mule_unstained" if dataset == "mule" else dataset
    pre_tsv = PRECOMP_DCP / pre_key / f"scpda__per_batch__s{seed}" / "native.tsv.gz"
    if dataset in ("mule", "pdc101") and pre_tsv.exists():
        df_p = pd.read_csv(pre_tsv, sep="\t", index_col=0)
        if dataset == "pdc101":
            df_p = _align_pdc101_index(df_p, adata.obs_names)
        else:
            assert set(adata.obs_names) == set(df_p.index)
            df_p = df_p.loc[adata.obs_names]
        assert set(proteins) == set(df_p.columns)
        df_p[proteins].to_parquet(out / "native.parquet")
        (out / "fit_info.json").write_text(json.dumps({"arm": arm, "dataset": dataset, "seed": seed, "per_batch": True, "source": str(pre_tsv)}, indent=2))
        print(f"  [fit] scpda/{dataset}/s{seed} loaded verified cache", flush=True)
        return out

    has_batch_col = "batch" in adata.obs and adata.obs["batch"].nunique() > 1
    batches = sorted(adata.obs["batch"].astype(str).unique()) if has_batch_col else ["b0"]
    t0 = time.perf_counter()
    parts = []
    for b in batches:
        mask_b = (adata.obs["batch"].astype(str) == b).to_numpy() if has_batch_col else np.ones(adata.n_obs, dtype=bool)
        sub_df = prot_df.iloc[mask_b]
        tag = b.replace("/", "_")
        in_pq = out / f"_scpda_in_{tag}.parquet"
        out_pq = out / f"_scpda_out_{tag}.parquet"
        sub_df.to_parquet(in_pq)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = f"{SCPDA_SRC}"
        py_code = (
            "import numpy as np, pandas as pd, torch; "
            "from scPDA import Denoiser; "
            f"torch.manual_seed({seed}); np.random.seed({seed}); "
            f"df = pd.read_parquet('{in_pq}'); "
            "x = np.asarray(df.to_numpy(), dtype=np.float32); "
            "d = Denoiser(raw_counts=x, device='cuda' if torch.cuda.is_available() else 'cpu'); "
            "d.train(n_epochs=500, batch_size=256, verbose=False); "
            "d.inference(); "
            f"pd.DataFrame(d.denoised_counts.detach().cpu().numpy(), index=df.index, columns=df.columns).to_parquet('{out_pq}')"
        )
        py_bin = REPO_ROOT / ".venv" / "bin" / "python"
        subprocess.run([str(py_bin), "-c", py_code], check=True, env=env)
        parts.append(pd.read_parquet(out_pq))
        for tmp_p in (in_pq, out_pq):
            tmp_p.unlink(missing_ok=True)
    full_df = pd.concat(parts).loc[adata.obs_names, proteins]
    elapsed = time.perf_counter() - t0
    full_df.to_parquet(out / "native.parquet")
    (out / "fit_info.json").write_text(
        json.dumps({"arm": arm, "dataset": dataset, "seed": seed, "per_batch": has_batch_col, "n_batches": len(batches), "elapsed_sec": round(elapsed, 2)}, indent=2)
    )
    print(f"  [fit] scpda/{dataset}/s{seed} done ({len(batches)} batches) in {elapsed:.1f}s", flush=True)
    return out


def run_decontpro_arm(dataset: str, *, data_seed: int = 301) -> Path | None:
    """Run deterministic per-batch ``decontX::decontPro`` (ADT clusters, no empty droplets)."""
    arm = "decontpro"
    out = fit_dir(arm, dataset, 0)
    if has_cached_fit(arm, dataset, 0):
        return out
    if not R_DSB_BIN.exists():
        return None

    adata, _, _, _ = load_dataset(dataset, data_seed=data_seed)
    prot_df = adata.obsm["protein"].astype(float)
    proteins = list(prot_df.columns)
    out.mkdir(parents=True, exist_ok=True)

    pre_key = "mule_unstained" if dataset == "mule" else dataset
    pre_tsv = PRECOMP_DCP / pre_key / "decontpro_adtclust__per_batch__s20261110" / "native.tsv.gz"
    if dataset in ("mule", "pdc101") and pre_tsv.exists():
        df_p = pd.read_csv(pre_tsv, sep="\t", index_col=0)
        if dataset == "pdc101":
            df_p = _align_pdc101_index(df_p, adata.obs_names)
        else:
            assert set(adata.obs_names) == set(df_p.index)
            df_p = df_p.loc[adata.obs_names]
        assert set(proteins) == set(df_p.columns)
        df_p[proteins].to_parquet(out / "native.parquet")
        (out / "fit_info.json").write_text(json.dumps({"arm": arm, "dataset": dataset, "seed": 0, "per_batch": True, "source": str(pre_tsv)}, indent=2))
        print(f"  [fit] decontpro/{dataset}/s0 loaded verified cache", flush=True)
        return out

    if not DECONTX_RLIB.exists():
        return None

    has_batch_col = "batch" in adata.obs and adata.obs["batch"].nunique() > 1
    batches = sorted(adata.obs["batch"].astype(str).unique()) if has_batch_col else ["b0"]
    t0 = time.perf_counter()
    parts = []
    env = dict(os.environ)
    env["R_LIBS_USER"] = os.environ.get("HDPROVI_R_LIBS_USER", str(DECONTX_RLIB))
    for b in batches:
        mask_b = (adata.obs["batch"].astype(str) == b).to_numpy() if has_batch_col else np.ones(adata.n_obs, dtype=bool)
        sub_df = prot_df.iloc[mask_b]
        tag = b.replace("/", "_")
        in_csv = out / f"_dcp_in_{tag}.csv"
        out_csv = out / f"_dcp_out_{tag}.csv"
        sub_df.round().clip(lower=0).astype(int).to_csv(in_csv)
        r_code = (
            "suppressPackageStartupMessages({library(Seurat); library(decontX)}); "
            "set.seed(20261110); "
            f"df <- read.csv('{in_csv}', row.names=1, check.names=FALSE); "
            "cnt <- t(as.matrix(df)); "
            "so <- CreateSeuratObject(counts=cnt, assay='ADT'); "
            "so <- NormalizeData(so, normalization.method='CLR', margin=2, verbose=FALSE); "
            "so <- ScaleData(so, verbose=FALSE); "
            "npcs <- min(10, nrow(cnt) - 1); "
            "so <- RunPCA(so, features=rownames(so), npcs=npcs, verbose=FALSE); "
            "so <- FindNeighbors(so, dims=1:npcs, verbose=FALSE); "
            "so <- FindClusters(so, resolution=0.5, verbose=FALSE); "
            "cl <- as.integer(Idents(so)); "
            "dp <- decontPro(cnt, cl); "
            f"write.csv(t(dp$decontaminated_counts), '{out_csv}')"
        )
        subprocess.run([str(R_DSB_BIN), "-e", r_code], check=True, env=env)
        part = pd.read_csv(out_csv, index_col=0)
        part.index = sub_df.index
        part.columns = proteins
        parts.append(part)
        for tmp_p in (in_csv, out_csv):
            tmp_p.unlink(missing_ok=True)
    full_df = pd.concat(parts).loc[adata.obs_names, proteins]
    elapsed = time.perf_counter() - t0
    full_df.to_parquet(out / "native.parquet")
    (out / "fit_info.json").write_text(
        json.dumps({"arm": arm, "dataset": dataset, "seed": 0, "per_batch": has_batch_col, "n_batches": len(batches), "elapsed_sec": round(elapsed, 2)}, indent=2)
    )
    print(f"  [fit] decontpro/{dataset}/s0 done ({len(batches)} batches) in {elapsed:.1f}s", flush=True)
    return out


def run_scvi_arm(
    dataset: str,
    seed: int,
    *,
    gpu: int = 0,
    data_seed: int = 301,
    max_epochs: int = 150,
    n_epochs_kl_warmup: int = 100,
) -> Path:
    """Fit RNA-only ``scvi.model.SCVI`` with matched KL warm-up and cache ``latent_u.parquet``."""
    arm = "scvi"
    out = fit_dir(arm, dataset, seed)
    if has_cached_fit(arm, dataset, seed):
        return out

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    adata, _, _, _ = _load_cached_dataset(dataset, data_seed)
    adata = adata.copy()
    adata.uns.pop("_scvi_uuid", None)
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    setup_kw: dict[str, Any] = {}
    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        setup_kw["batch_key"] = "batch"
    if "counts" in adata.layers:
        setup_kw["layer"] = "counts"
    scvi.model.SCVI.setup_anndata(adata, **setup_kw)

    t0 = time.perf_counter()
    model = scvi.model.SCVI(adata)
    model.train(
        max_epochs=max_epochs,
        plan_kwargs={"n_epochs_kl_warmup": min(n_epochs_kl_warmup, max_epochs)},
        accelerator="gpu",
        devices=1,
        batch_size=256,
        enable_progress_bar=False,
    )
    elapsed = time.perf_counter() - t0
    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024.0**2)) if torch.cuda.is_available() else 0.0
    t_stats = _extract_trainer_stats(model)

    u = model.get_latent_representation()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(u, index=adata.obs_names, columns=[f"u{i}" for i in range(u.shape[1])]).to_parquet(out / "latent_u.parquet")
    (out / "fit_info.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "dataset": dataset,
                "seed": seed,
                "elapsed_sec": round(elapsed, 2),
                "peak_vram_mib": round(peak_vram_mib, 1),
                "n_epochs_kl_warmup": min(n_epochs_kl_warmup, max_epochs),
                **t_stats,
            },
            indent=2,
        )
    )
    print(f"  [fit] scvi/{dataset}/s{seed} done in {elapsed:.1f}s (kl={t_stats['final_kl_weight']})", flush=True)
    return out


def run_mrvi_arm(
    dataset: str,
    seed: int,
    *,
    gpu: int = 0,
    data_seed: int = 301,
    max_epochs: int = 150,
    n_epochs_kl_warmup: int = 100,
) -> Path:
    """Fit RNA-only PyTorch ``scvi.external.MRVI`` with matched KL warm-up and cache ``u`` & ``z``."""
    arm = "mrvi"
    out = fit_dir(arm, dataset, seed)
    if has_cached_fit(arm, dataset, seed):
        return out

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import scvi
    import torch

    adata, _, _, _ = _load_cached_dataset(dataset, data_seed)
    adata = adata.copy()
    adata.uns.pop("_scvi_uuid", None)
    scvi.settings.seed = seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    setup_kw: dict[str, Any] = {"sample_key": "sample"}
    if "batch" in adata.obs and adata.obs["batch"].nunique() > 1:
        setup_kw["batch_key"] = "batch"
    if "counts" in adata.layers:
        setup_kw["layer"] = "counts"
    scvi.external.MRVI.setup_anndata(adata, **setup_kw)

    t0 = time.perf_counter()
    model = scvi.external.MRVI(adata)
    model.train(
        max_epochs=max_epochs,
        plan_kwargs={"n_epochs_kl_warmup": min(n_epochs_kl_warmup, max_epochs)},
        accelerator="gpu",
        devices=1,
        batch_size=256,
        enable_progress_bar=False,
    )
    elapsed = time.perf_counter() - t0
    peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024.0**2)) if torch.cuda.is_available() else 0.0
    t_stats = _extract_trainer_stats(model)

    u = model.get_latent_representation(adata, give_z=False)
    z = model.get_latent_representation(adata, give_z=True)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(u, index=adata.obs_names, columns=[f"u{i}" for i in range(u.shape[1])]).to_parquet(out / "latent_u.parquet")
    pd.DataFrame(z, index=adata.obs_names, columns=[f"z{i}" for i in range(z.shape[1])]).to_parquet(out / "latent_z.parquet")
    (out / "fit_info.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "dataset": dataset,
                "seed": seed,
                "elapsed_sec": round(elapsed, 2),
                "peak_vram_mib": round(peak_vram_mib, 1),
                "n_epochs_kl_warmup": min(n_epochs_kl_warmup, max_epochs),
                **t_stats,
            },
            indent=2,
        )
    )
    print(f"  [fit] mrvi/{dataset}/s{seed} done in {elapsed:.1f}s (kl={t_stats['final_kl_weight']})", flush=True)
    return out
