"""Unified dataset loaders with deterministic simulation generation and archive caching."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np

from hdprovi.preprocessing import AmbientProfile, estimate_adt_ambient

from .style import CFG, REPO_ROOT

ARCHIVE_BENCH = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench")
PREPARED_DIR = ARCHIVE_BENCH / "prepared"
WORK_SIM_CACHE = REPO_ROOT / "experiments" / "figures" / "output" / "cache" / "sim"
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from metrics import ISOTYPES  # noqa: E402


def _load_pickle_compat(path: Path) -> Any:
    """Load pickles written under either ``hdprovi`` or legacy ``mrtotalvi`` module names."""
    import hdprovi
    import hdprovi.preprocessing._ambient as amb_mod

    sys.modules.setdefault("mrtotalvi", hdprovi)
    sys.modules.setdefault("mrtotalvi._ambient", amb_mod)
    return pickle.loads(path.read_bytes())


def _sim_cache_dir(scenario: str, data_seed: int) -> Path:
    if ARCHIVE_BENCH.exists():
        d = PREPARED_DIR / f"sim_{scenario}_s{data_seed}"
    else:
        d = WORK_SIM_CACHE / f"sim_{scenario}_s{data_seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_simulation(scenario: str = "realistic", data_seed: int = 301) -> tuple[ad.AnnData, AmbientProfile, list[str], dict[str, Any]]:
    """Load or deterministically generate ``sim_realistic`` / ``sim_stress``."""
    from simulate import simulate_citeseq_v3

    ds_key = f"sim_{scenario}"
    ds_cfg = CFG["datasets"][ds_key]
    cache_dir = _sim_cache_dir(scenario, data_seed)
    h5_path = cache_dir / "adata.h5ad"
    truth_path = cache_dir / "truth.pkl"
    empties_path = cache_dir / "empties.pkl"
    amb_path = cache_dir / "ambient_pooled.pkl"

    if h5_path.exists() and truth_path.exists() and empties_path.exists() and amb_path.exists():
        adata = ad.read_h5ad(h5_path)
        truth = _load_pickle_compat(truth_path)
        empties = _load_pickle_compat(empties_path)
        ambient = _load_pickle_compat(amb_path)
    else:
        adata, truth, empties = simulate_citeseq_v3(
            seed=int(data_seed),
            crossed=bool(ds_cfg["crossed"]),
            donors_per_condition=int(ds_cfg["donors_per_condition"]),
            cells_per_donor=int(ds_cfg["cells_per_donor"]),
            rna_batch_sd=float(ds_cfg["rna_batch_sd"]),
            adt_batch_sd=float(ds_cfg["adt_batch_sd"]),
        )
        adata.obs["sample"] = adata.obs["donor"]
        ambient = estimate_adt_ambient(
            empties["raw_counts"],
            empties["raw_barcodes"],
            adata.obs_names,
            empties["feature_names"],
            empties["adt_features"],
        )
        adata.write_h5ad(h5_path)
        truth_path.write_bytes(pickle.dumps(truth))
        empties_path.write_bytes(pickle.dumps(empties))
        amb_path.write_bytes(pickle.dumps(ambient))

    adata.uns.pop("_scvi_uuid", None)
    return adata, ambient, list(ISOTYPES["sim"]), {"truth": truth, "empties": empties, "data_seed": data_seed}


def load_mule() -> tuple[ad.AnnData, AmbientProfile, list[str], dict[str, Any]]:
    """Load Mulè et al. (2022) PBMC cohort (53,974 cells, 20 donors + unstained)."""
    pub = REPO_ROOT / "experiments" / "2026-12-14-public-data-function-tests"
    h5_local = pub / "rest_unchecked" / "backed_copy.h5ad"
    amb_local = pub / "cohort_de" / "fit" / "ambient_profile.json"
    if h5_local.exists() and amb_local.exists():
        adata = ad.read_h5ad(h5_local)
        ambient = AmbientProfile.from_dict(json.loads(amb_local.read_text()))
    else:
        ds_cfg = CFG["datasets"]["mule"]
        adata = ad.read_h5ad(ds_cfg["path"])
        ambient = _load_pickle_compat(Path(ds_cfg["ambient_path"]))
    adata.uns.pop("_scvi_uuid", None)
    return adata, ambient, list(ISOTYPES["mule"]), {"h5_path": str(h5_local)}


def load_prepared(key: str) -> tuple[ad.AnnData, Any, list[str], dict[str, Any]]:
    """Load a prepared public dataset (``pdc101``, ``malt``, ``tenx_3p_v3``, ``pbmc5p``, ``pbmc3p31``, ``gse328561_holdout``)."""
    ds_dir = PREPARED_DIR / key
    h5_path = ds_dir / "adata.h5ad"
    amb_path = ds_dir / "ambient_pooled.pkl"
    if not h5_path.exists():
        raise FileNotFoundError(f"Prepared dataset {key!r} not found at {h5_path}. Run fetch_public_datasets.py first.")
    adata = ad.read_h5ad(h5_path)
    adata.uns.pop("_scvi_uuid", None)
    ambient = _load_pickle_compat(amb_path) if amb_path.exists() else None
    iso_key = {"tenx_3p_v3": "tenx", "gse328561_holdout": "holdout"}.get(key, key)
    isotypes = [c for c in ISOTYPES.get(iso_key, []) if c in adata.obsm["protein"].columns]
    if not isotypes:
        isotypes = [
            str(c) for c in adata.obsm["protein"].columns
            if "isotype" in str(c).lower() or "ctrl" in str(c).lower() or "control" in str(c).lower()
        ]
    extra: dict[str, Any] = {"prepared_dir": str(ds_dir)}
    empty_npz = ds_dir / "empty_adt.npz"
    if empty_npz.exists():
        extra["empty_adt_path"] = str(empty_npz)
    per_batch_amb = ds_dir / "ambient_per_batch.pkl"
    if per_batch_amb.exists():
        extra["ambient_per_batch"] = _load_pickle_compat(per_batch_amb)
    per_batch_idx = ds_dir / "ambient_per_batch_indexed.pkl"
    if per_batch_idx.exists():
        extra["ambient_per_batch_indexed"] = _load_pickle_compat(per_batch_idx)
    per_lane_amb = ds_dir / "ambient_per_lane.pkl"
    if per_lane_amb.exists():
        extra["ambient_per_lane"] = _load_pickle_compat(per_lane_amb)
    lane_qc = ds_dir / "lane_qc.tsv"
    if lane_qc.exists():
        extra["lane_qc_path"] = str(lane_qc)
    return adata, ambient, isotypes, extra


def load_dataset(key: str, *, data_seed: int = 301) -> tuple[ad.AnnData, Any, list[str], dict[str, Any]]:
    """Unified entry point for loading any manuscript dataset by config key."""
    if key == "sim_realistic":
        return load_simulation("realistic", data_seed=data_seed)
    if key == "sim_stress":
        return load_simulation("stress", data_seed=data_seed)
    if key == "mule":
        return load_mule()
    return load_prepared(key)


def get_empty_adt_matrix(key: str, *, data_seed: int = 301) -> tuple[np.ndarray, list[str]] | None:
    """Return ``(empty_droplets_x_proteins, protein_names)`` for dsb / DecontPro if available."""
    if key.startswith("sim_"):
        _, _, _, extra = load_dataset(key, data_seed=data_seed)
        empties = extra["empties"]
        adata, _, _, _ = load_dataset(key, data_seed=data_seed)
        proteins = list(adata.obsm["protein"].columns)
        raw = empties["raw_counts"].tocsr()
        barcodes = np.asarray(empties["raw_barcodes"])
        feats = list(empties["feature_names"])
        col_idx = [feats.index(p) for p in proteins]
        is_empty = ~np.isin(barcodes, adata.obs_names.to_numpy())
        return raw[is_empty][:, col_idx].toarray(), proteins
    if key == "mule":
        # Mulè raw empty droplets are not bundled with backed_copy.h5ad; return None unless cached in archive
        npz = PREPARED_DIR / "mule" / "empty_adt.npz"
        if npz.exists():
            d = np.load(npz, allow_pickle=True)
            return d["counts"], list(d["proteins"])
        return None
    npz = PREPARED_DIR / key / "empty_adt.npz"
    if npz.exists():
        import scipy.sparse as sp

        loader = np.load(npz, allow_pickle=True)
        if "data" in loader:
            mat = sp.csr_matrix((loader["data"], loader["indices"], loader["indptr"]), shape=tuple(loader["shape"])).toarray()
        else:
            mat = loader["counts"]
        return mat, [str(x) for x in loader["proteins"]]
    return None
