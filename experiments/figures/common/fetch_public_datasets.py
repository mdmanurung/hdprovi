"""Download and prepare missing public benchmark datasets onto archive storage.

Stores all downloaded raw files, prepared AnnData objects, and empty-droplet
matrices under ``/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/``
(30 TB free), keeping ``/exports/para-lipg-hpc`` lean.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp

from hdprovi.preprocessing import estimate_adt_ambient

ARCHIVE_BENCH = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench")
RAW_10X_DIR = ARCHIVE_BENCH / "raw_10x"
PREPARED_DIR = ARCHIVE_BENCH / "prepared"
SCRATCH_TMP = Path("/tmp/hdprovi_bench_scratch")
SCVI_TEST_PY = Path("/exports/archive/hg-funcgenom-research/mdmanurung/conda/envs/scvi-test/bin/python")

TENX_URLS = {
    "tenx_3p_v3": (
        "5k_pbmc_protein_v3_nextgem",
        "https://cf.10xgenomics.com/samples/cell-exp/3.1.0/5k_pbmc_protein_v3_nextgem/5k_pbmc_protein_v3_nextgem_filtered_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/cell-exp/3.1.0/5k_pbmc_protein_v3_nextgem/5k_pbmc_protein_v3_nextgem_raw_feature_bc_matrix.h5",
    ),
    "malt": (
        "malt_10k_protein_v3",
        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/malt_10k_protein_v3/malt_10k_protein_v3_filtered_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/malt_10k_protein_v3/malt_10k_protein_v3_raw_feature_bc_matrix.h5",
    ),
    "pbmc5p": (
        "sc5p_v2_hs_PBMC_10k",
        "https://cf.10xgenomics.com/samples/cell-vdj/5.0.0/sc5p_v2_hs_PBMC_10k/sc5p_v2_hs_PBMC_10k_filtered_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/cell-vdj/5.0.0/sc5p_v2_hs_PBMC_10k/sc5p_v2_hs_PBMC_10k_raw_feature_bc_matrix.h5",
    ),
    "pbmc3p31": (
        "vdj_v1_hs_pbmc3",
        "https://cf.10xgenomics.com/samples/cell-vdj/3.1.0/vdj_v1_hs_pbmc3/vdj_v1_hs_pbmc3_filtered_feature_bc_matrix.h5",
        "https://cf.10xgenomics.com/samples/cell-vdj/3.1.0/vdj_v1_hs_pbmc3/vdj_v1_hs_pbmc3_raw_feature_bc_matrix.h5",
    ),
}

PDC101_URLS = {
    "adt": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229791/suppl/GSE229791_PDC101.adt.matrix.txt.gz",
    "gex": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229791/suppl/GSE229791_PDC101.gex.matrix.txt.gz",
}


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  cached: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading: {url} -> {dest}", flush=True)
    subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0", "-o", str(tmp), url], check=True)
    tmp.replace(dest)
    print(f"  done: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def _annotate_celltypist(adata: ad.AnnData) -> None:
    """Annotate ``obs['celltypist']`` using Immune_All_Low.pkl in ``scvi-test`` env if available."""
    if not SCVI_TEST_PY.exists():
        adata.obs["celltypist"] = "Unknown"
        return
    SCRATCH_TMP.mkdir(parents=True, exist_ok=True)
    tmp_h5 = SCRATCH_TMP / "ct_in.h5ad"
    tmp_tsv = SCRATCH_TMP / "ct_out.tsv"
    # Use all counts in .X for CellTypist
    ad_ct = ad.AnnData(X=adata.layers["counts"].copy() if "counts" in adata.layers else adata.X.copy(), obs=pd.DataFrame(index=adata.obs_names), var=pd.DataFrame(index=adata.var_names))
    ad_ct.write_h5ad(tmp_h5)
    script = (
        "import anndata as ad, scanpy as sc, celltypist; "
        f"a = ad.read_h5ad('{tmp_h5}'); "
        "sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a); "
        "pred = celltypist.annotate(a, model='Immune_All_Low.pkl', majority_voting=True); "
        f"pred.predicted_labels[['majority_voting']].to_csv('{tmp_tsv}', sep='\\t')"
    )
    res = subprocess.run([str(SCVI_TEST_PY), "-c", script], capture_output=True, text=True)
    if res.returncode == 0 and tmp_tsv.exists():
        ct = pd.read_csv(tmp_tsv, sep="\t", index_col=0)["majority_voting"].reindex(adata.obs_names).astype(str)
        adata.obs["celltypist"] = ct.to_numpy()
    else:
        print(f"  WARN: CellTypist annotation failed ({res.stderr[:200]}); setting Unknown", flush=True)
        adata.obs["celltypist"] = "Unknown"


def prepare_tenx(key: str) -> None:
    prefix, filt_url, raw_url = TENX_URLS[key]
    out_dir = PREPARED_DIR / key
    if (out_dir / "adata.h5ad").exists() and (out_dir / "ambient_pooled.pkl").exists() and (out_dir / "empty_adt.npz").exists():
        print(f"[10x/{key}] already prepared.", flush=True)
        return
    print(f"[10x/{key}] preparing...", flush=True)
    filt_h5 = _download(filt_url, RAW_10X_DIR / f"{prefix}_filtered_feature_bc_matrix.h5")
    raw_h5 = _download(raw_url, RAW_10X_DIR / f"{prefix}_raw_feature_bc_matrix.h5")

    filtered = sc.read_10x_h5(filt_h5, gex_only=False)
    raw = sc.read_10x_h5(raw_h5, gex_only=False)
    filtered.var_names_make_unique()
    raw.var_names_make_unique()

    is_prot = (filtered.var["feature_types"] == "Antibody Capture").to_numpy()
    proteins = filtered.var_names[is_prot].tolist()

    ambient = estimate_adt_ambient(
        raw.X,
        raw_barcodes=raw.obs_names.to_numpy(),
        cell_barcodes=filtered.obs_names.to_numpy(),
        feature_names=raw.var_names.tolist(),
        adt_features=proteins,
    )

    adata = filtered[:, ~is_prot].copy()
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["protein"] = filtered[:, is_prot].to_df()
    adata.obs["sample"] = key
    adata.obs["batch"] = key
    _annotate_celltypist(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(4000, adata.n_vars), flavor="seurat_v3", layer="counts", subset=True)

    # Empty droplet ADT matrix for dsb / DecontPro
    raw_prot_idx = raw.var_names.get_indexer(proteins)
    raw_genes_idx = np.flatnonzero(raw.var["feature_types"] == "Gene Expression")
    adt_raw = raw.X[:, raw_prot_idx]
    adt_tot = np.asarray(adt_raw.sum(axis=1)).ravel()
    rna_tot = np.asarray(raw.X[:, raw_genes_idx].sum(axis=1)).ravel()
    is_cell = raw.obs_names.isin(filtered.obs_names)
    emp_mask = (~is_cell) & (np.log10(adt_tot + 1.0) >= 1.5) & (np.log10(adt_tot + 1.0) <= 3.0) & (np.log10(rna_tot + 1.0) < 2.5)
    if emp_mask.sum() < 100:
        emp_mask = (~is_cell) & (adt_tot >= 2)
    emp_csr = adt_raw[np.flatnonzero(emp_mask)].tocsr()

    out_dir.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_dir / "adata.h5ad")
    (out_dir / "ambient_pooled.pkl").write_bytes(pickle.dumps(ambient))
    np.savez_compressed(
        out_dir / "empty_adt.npz",
        data=emp_csr.data,
        indices=emp_csr.indices,
        indptr=emp_csr.indptr,
        shape=np.array(emp_csr.shape),
        proteins=np.array(proteins),
    )
    print(f"[10x/{key}] saved {adata.shape}, proteins={len(proteins)}, empty_adt={emp_csr.shape}", flush=True)


def _map_pdc101_lineage(cell_id: str) -> str:
    low = cell_id.lower()
    if "cd4" in low:
        return "CD4 T"
    if "cd8" in low:
        return "CD8 T"
    if "mono" in low or "cd14" in low:
        return "monocyte"
    return "other"


def prepare_pdc101() -> None:
    out_dir = PREPARED_DIR / "pdc101"
    if (out_dir / "adata.h5ad").exists() and (out_dir / "ambient_pooled.pkl").exists():
        print("[pdc101] already prepared.", flush=True)
        return
    print("[pdc101] downloading GEO GSE229791 matrices...", flush=True)
    raw_dir = ARCHIVE_BENCH / "raw_pdc101"
    adt_gz = _download(PDC101_URLS["adt"], raw_dir / "GSE229791_PDC101.adt.matrix.txt.gz")
    gex_gz = _download(PDC101_URLS["gex"], raw_dir / "GSE229791_PDC101.gex.matrix.txt.gz")

    with gzip.open(adt_gz, "rt") as f:
        p = pd.read_csv(f, sep="\t", index_col=[0, 1])
    with gzip.open(gex_gz, "rt") as f:
        r = pd.read_csv(f, sep="\t", index_col=0)

    names = p.index.get_level_values(-1).astype(str)
    hto = names.str.startswith("HTO")
    r = r.select_dtypes("number")
    common = p.columns.intersection(r.columns)

    adata = ad.AnnData(
        X=sp.csr_matrix(r[common].T.to_numpy(np.float32)),
        obs=pd.DataFrame(index=common),
        var=pd.DataFrame(index=r.index.astype(str)),
    )
    adata.var_names_make_unique()
    adata.layers["counts"] = adata.X.copy()

    # Preserve full antibody names (replacing '/' with '-' for HDF5 compatibility)
    lvl0 = p.index.get_level_values(0)[~hto].astype(str)
    lvl1 = names[~hto]
    prot_cols = [f"{a}_{b}".replace("/", "-") if not b.endswith("_ADT") else b.replace("/", "-") for a, b in zip(lvl1, lvl0, strict=True)]
    prot_idx = pd.Index(prot_cols)
    if prot_idx.has_duplicates:
        prot_idx = prot_idx.where(~prot_idx.duplicated(keep=False), prot_idx + "_" + lvl0)
    prot_df = p.loc[~hto, common].T.set_axis(prot_idx, axis=1)
    adata.obsm["protein"] = prot_df
    adata.obs["sample"] = p.loc[hto, common].idxmax(axis=0).map(lambda x: str(x[-1])).to_numpy()
    adata.obs["batch"] = "pdc101"
    adata.obs["lineage"] = pd.Series([_map_pdc101_lineage(c) for c in common], index=common).astype("category")

    sc.pp.highly_variable_genes(adata, n_top_genes=min(4000, adata.n_vars), flavor="seurat_v3", layer="counts", subset=True)

    # Check ENA for raw empty droplets; if not available or too large, construct umi_window / low-count proxy check
    # GEO has filtered cells only. Raw reads are ENA PRJNA955827 (FACS ADT library 1 and 2): after this step run
    # common/download_pdc101_adt.sh, count_pdc101_adt.py and build_pdc101_empty.py, which replace the stand-in below.
    ena_url = "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA955827&result=read_run&fields=run_accession,sample_title,experiment_title,fastq_ftp,fastq_bytes"
    try:
        with urllib.request.urlopen(ena_url, timeout=15) as resp:
            ena_txt = resp.read().decode("utf-8")
        (raw_dir / "ena_prjna955827.tsv").write_text(ena_txt)
        print(f"[pdc101] ENA runs logged ({len(ena_txt.splitlines()) - 1} rows)", flush=True)
    except Exception as exc:
        print(f"[pdc101] ENA query note: {exc}", flush=True)

    # Construct empty-droplet / background ambient profile from isotype-anchored low-UMI cells if no raw droplets
    # (will be refined if raw empty droplets are present)
    isotypes = [c for c in prot_df.columns if "isotype" in c.lower() or "ctrl" in c.lower()]
    low_tot = prot_df.sum(axis=1).to_numpy()
    q_cut = np.quantile(low_tot, 0.05)
    bg_cells = prot_df.iloc[low_tot <= q_cut].to_numpy(dtype=np.float64)
    dc = bg_cells.sum(axis=0)
    prof = dc / max(dc.sum(), 1e-12)
    cell_block = sp.hstack([adata.X, sp.csr_matrix(prot_df.to_numpy(dtype=np.float32))])
    bg_block = sp.hstack([sp.csr_matrix((bg_cells.shape[0], adata.n_vars)), sp.csr_matrix(bg_cells.astype(np.float32))])
    ambient = estimate_adt_ambient(
        sp.vstack([cell_block, bg_block]).tocsr(),
        raw_barcodes=np.array([*adata.obs_names.tolist(), *[f"bg_{i}" for i in range(bg_cells.shape[0])]]),
        cell_barcodes=adata.obs_names.to_numpy(),
        feature_names=adata.var_names.tolist() + list(prot_df.columns),
        adt_features=list(prot_df.columns),
        method="umi_window",
        umi_bounds=(1, int(max(q_cut, 10))),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_dir / "adata.h5ad")
    (out_dir / "ambient_pooled.pkl").write_bytes(pickle.dumps(ambient))
    np.savez_compressed(out_dir / "empty_adt.npz", counts=bg_cells, proteins=np.array(list(prot_df.columns)))
    print(f"[pdc101] saved {adata.shape}, lineages={adata.obs['lineage'].value_counts().to_dict()}, isotypes={len(isotypes)}", flush=True)


def prepare_gse328561_holdout() -> None:
    """Download and prepare GSE328561 (7 longitudinal infant donors, 13 captures)."""
    import sys

    import h5py

    out_dir = PREPARED_DIR / "gse328561_holdout"
    if (out_dir / "adata.h5ad").exists() and (out_dir / "ambient_pooled.pkl").exists():
        print("[gse328561_holdout] already prepared.", flush=True)
        return

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks"))
    from metrics import ISOTYPES

    raw_dir = ARCHIVE_BENCH / "raw_gse328561"
    extracted = raw_dir / "extracted"
    tar_path = _download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE328nnn/GSE328561/suppl/GSE328561_RAW.tar",
        raw_dir / "GSE328561_RAW.tar",
    )
    ref_path = _download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE328nnn/GSE328561/suppl/GSE328561_feature_reference.csv.gz",
        raw_dir / "GSE328561_feature_reference.csv.gz",
    )
    if not list(extracted.glob("*_filtered_feature_bc_matrix.h5")):
        extracted.mkdir(parents=True, exist_ok=True)
        print("[gse328561_holdout] extracting GSE328561_RAW.tar...", flush=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(extracted)

    def _read_10x_h5(p: Path):
        with h5py.File(p, "r") as f:
            m = f["matrix"]
            counts = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=m["shape"][:]).T.tocsr()
            features = pd.DataFrame({k: m["features"][k][:].astype(str) for k in ["id", "name", "feature_type"]})
            return counts, m["barcodes"][:].astype(str), features

    table = pd.read_csv(ref_path)
    table["name"] = table["name"].str.strip()
    name = table["name"].where(~table["name"].duplicated(keep=False), table["name"] + "_" + table["id"])
    control = name + "_control_ADT"
    table["protein"] = control.where(control.isin(ISOTYPES["holdout"]), name + "_ADT")

    def _ab_cols(features: pd.DataFrame) -> pd.Series:
        adt = features[features["feature_type"] == "Antibody Capture"]
        sequence = adt["id"].map(table.set_index("id")["sequence"]).fillna(adt["id"].str.rsplit("_", n=1).str[-1])
        protein = sequence.map(table.set_index("sequence")["protein"]).fillna("unmatched")
        return pd.Series(adt.index, index=protein)[table["protein"]]

    captures = {
        path.name.split("_", 1)[1].removesuffix("_filtered_feature_bc_matrix.h5"): path
        for path in sorted(extracted.glob("*_filtered_feature_bc_matrix.h5"))
    }
    print(f"[gse328561_holdout] found {len(captures)} captures", flush=True)

    rna, protein = {}, []
    raws, emp_blocks = [], []
    per_batch_amb = {}
    prot_names = table["protein"].tolist()

    for capture, filt_path in captures.items():
        counts, barcodes, features = _read_10x_h5(filt_path)
        cells = pd.Index(capture + "_" + barcodes)
        genes = features[features["feature_type"] == "Gene Expression"]
        cols = _ab_cols(features)
        obs = pd.DataFrame({"sample": capture, "batch": capture, "donor": capture.split("_")[0]}, index=cells)
        var = pd.DataFrame({"symbol": genes["name"].to_numpy()}, index=genes["id"].to_numpy())
        rna[capture] = ad.AnnData(X=counts[:, genes.index.to_numpy()].astype("float32"), obs=obs, var=var)
        protein.append(pd.DataFrame(counts[:, cols.to_numpy()].toarray().astype("float32"), index=cells, columns=cols.index))

        raw_path = Path(str(filt_path).replace("_filtered_feature_bc_matrix.h5", "_raw_feature_bc_matrix.h5"))
        r_counts, r_bc, r_feat = _read_10x_h5(raw_path)
        r_genes = r_feat[r_feat["feature_type"] == "Gene Expression"]
        r_cols = _ab_cols(r_feat)
        r_full = r_counts[:, np.concatenate([r_genes.index.to_numpy(), r_cols.to_numpy()])].tocsr()
        r_names = pd.Index(list(r_genes["id"]) + prot_names)
        r_bc_pref = np.array([f"{capture}_{b}" for b in r_bc])
        raws.append((r_full, r_bc_pref, cells.to_numpy(), r_names))

        per_batch_amb[capture] = estimate_adt_ambient(
            r_full,
            raw_barcodes=r_bc_pref,
            cell_barcodes=cells.to_numpy(),
            feature_names=list(r_names),
            adt_features=prot_names,
        )
        r_adt = r_counts[:, r_cols.to_numpy()].tocsr()
        adt_tot = np.asarray(r_adt.sum(axis=1)).ravel()
        is_c = np.isin(r_bc_pref, cells.to_numpy())
        emp_m = (~is_c) & (np.log10(adt_tot + 1.0) >= 1.5) & (np.log10(adt_tot + 1.0) <= 3.0)
        if emp_m.sum() < 50:
            emp_m = (~is_c) & (adt_tot >= 2)
        emp_blocks.append(r_adt[np.flatnonzero(emp_m)])

    adata = ad.concat(list(rna.values()), join="inner")
    sym_cap = "CP006_12m" if "CP006_12m" in rna else next(iter(rna))
    adata.var["gene_ids"] = adata.var_names
    adata.var_names = rna[sym_cap].var.loc[adata.var_names, "symbol"].to_numpy()
    adata.var_names_make_unique()
    adata.obsm["protein"] = pd.concat(protein).loc[adata.obs_names]
    adata.layers["counts"] = adata.X.copy()
    _annotate_celltypist(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=4000, flavor="seurat_v3", batch_key="batch", layer="counts", subset=True)

    shared = raws[0][3]
    for *_, nm in raws[1:]:
        shared = shared[shared.isin(nm)]
    stacked = sp.vstack([cnt[:, nm.get_indexer(shared)] for cnt, _, _, nm in raws]).tocsr()
    pooled_raw_bc = np.concatenate([r[1] for r in raws])
    pooled_cell_bc = np.concatenate([r[2] for r in raws])
    del raws
    ambient_pooled = estimate_adt_ambient(
        stacked,
        raw_barcodes=pooled_raw_bc,
        cell_barcodes=pooled_cell_bc,
        feature_names=list(shared),
        adt_features=prot_names,
    )
    emp_csr = sp.vstack(emp_blocks).tocsr()

    out_dir.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_dir / "adata.h5ad")
    (out_dir / "ambient_pooled.pkl").write_bytes(pickle.dumps(ambient_pooled))
    (out_dir / "ambient_per_batch.pkl").write_bytes(pickle.dumps(per_batch_amb))
    np.savez_compressed(
        out_dir / "empty_adt.npz",
        data=emp_csr.data,
        indices=emp_csr.indices,
        indptr=emp_csr.indptr,
        shape=np.array(emp_csr.shape),
        proteins=np.array(prot_names),
    )
    print(f"[gse328561_holdout] saved {adata.shape}, proteins={len(prot_names)}, empty_adt={emp_csr.shape}", flush=True)


def prepare_gse194315_spA() -> None:
    """Download, count empty droplets, and prepare 239-plex GSE194315 (PBMC-02..05)."""
    import hashlib
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from hdprovi.preprocessing import LaneAmbientInput, estimate_adt_ambient_per_sample

    out_dir = PREPARED_DIR / "gse194315_spA"
    if (
        (out_dir / "adata.h5ad").exists()
        and (out_dir / "ambient_per_batch.pkl").exists()
        and (out_dir / "ambient_per_lane.pkl").exists()
    ):
        print("[gse194315_spA] already prepared.", flush=True)
        return

    repo_root = Path(__file__).resolve().parents[3]
    showcase = repo_root / "experiments" / "2026-12-13-gse194315-showcase"
    raw_dir = ARCHIVE_BENCH / "raw_gse194315"
    proc_dir = raw_dir / "processed"
    fastq_dir = raw_dir / "fastq"
    counts_dir = raw_dir / "counts"
    for d in (raw_dir, proc_dir, fastq_dir, counts_dir):
        d.mkdir(parents=True, exist_ok=True)

    meta_gz = _download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194315/suppl/"
        "GSE194315_CellMetadata-AS_TotalCiteseq_20220711.tsv.gz",
        raw_dir / "GSE194315_CellMetadata-AS_TotalCiteseq_20220711.tsv.gz",
    )
    proc_tar = _download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194315/suppl/"
        "GSE194315_PBMC-01-07_processed_data_files.tar.gz",
        raw_dir / "GSE194315_PBMC-01-07_processed_data_files.tar.gz",
    )

    runs = ["PBMC-02", "PBMC-03", "PBMC-04", "PBMC-05"]
    all_lanes = [f"{r}-{i}" for r in runs for i in range(1, 5)]
    suffixes = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")
    need_extract = any(not (proc_dir / f"{ln}.{suf}").exists() for ln in all_lanes for suf in suffixes)
    if need_extract:
        print("[gse194315_spA] extracting PBMC-02..05 processed matrices from tar...", flush=True)
        with tarfile.open(proc_tar, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                mname = Path(member.name).name
                for ln in all_lanes:
                    if ln in member.name:
                        for suf in suffixes:
                            if mname.endswith(suf):
                                dst = proc_dir / f"{ln}.{suf}"
                                if not dst.exists():
                                    src_f = tf.extractfile(member)
                                    assert src_f is not None
                                    tmp = dst.with_suffix(dst.suffix + ".part")
                                    with open(tmp, "wb") as out_f:
                                        shutil.copyfileobj(src_f, out_f)
                                    tmp.replace(dst)
                                break
                        break

    lanes_df = pd.read_csv(showcase / "meta/lanes.tsv", sep="\t", header=None, names=["lane", "srr"])
    md5_map: dict[str, str] = {}
    for line in (showcase / "meta/fastq_md5.txt").read_text().splitlines():
        if line.strip():
            digest, fname = line.strip().split()
            md5_map[fname] = digest

    ab_tsv = showcase / "meta/antibody_final.tsv"
    count_script = showcase / "scripts/count_adt.py"
    venv_py = str(repo_root / ".venv" / "bin" / "python")

    def _md5_file(p: Path) -> str:
        h = hashlib.md5()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _remote_size(url: str) -> int:
        for attempt in range(20):
            try:
                req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    cl = resp.headers.get("Content-Length")
                    if cl is not None:
                        return int(cl)
            except Exception:
                if attempt == 19:
                    raise
                time.sleep(10)
        raise RuntimeError(f"Missing Content-Length for {url}")

    def _download_lane_fastqs(lane: str, srr: str) -> tuple[Path, Path]:
        r1 = fastq_dir / f"{srr}_1.fastq.gz"
        r2 = fastq_dir / f"{srr}_2.fastq.gz"
        for read_idx, fq in ((1, r1), (2, r2)):
            fname = fq.name
            expected = md5_map[fname]
            url = f"https://ftp.sra.ebi.ac.uk/vol1/fastq/{srr[:6]}/0{srr[-2:]}/{srr}/{fname}"
            sidecar = fq.with_suffix(fq.suffix + ".aria2")
            sidecar.unlink(missing_ok=True)
            remote_size = _remote_size(url)
            for md5_try in range(2):
                for attempt in range(150):
                    if fq.exists() and fq.stat().st_size >= remote_size:
                        break
                    cur_gb = fq.stat().st_size / 1e9 if fq.exists() else 0.0
                    print(
                        f"[gse194315_spA] downloading {lane} {fname} (from {cur_gb:.2f}/{remote_size / 1e9:.2f} GB, attempt {attempt + 1})...",
                        flush=True,
                    )
                    try:
                        subprocess.run(
                            [
                                "curl",
                                "-fL",
                                "-C",
                                "-",
                                "--connect-timeout",
                                "20",
                                "--speed-time",
                                "45",
                                "--speed-limit",
                                "15000",
                                "--retry",
                                "3",
                                "--retry-delay",
                                "5",
                                "-sS",
                                "-o",
                                str(fq),
                                url,
                            ],
                            check=True,
                        )
                    except subprocess.CalledProcessError as exc:
                        print(f"[gse194315_spA] curl resume note on {fname}: {exc}; continuing...", flush=True)
                        time.sleep(8 if exc.returncode == 7 else 4)
                if not fq.exists() or fq.stat().st_size < remote_size:
                    raise RuntimeError(f"Failed to reach {remote_size} bytes for {fq} after 150 resume attempts")
                if _md5_file(fq) == expected:
                    break
                fq.unlink(missing_ok=True)
                if md5_try == 1:
                    raise RuntimeError(f"MD5 mismatch for {fq} at full size after re-download")
        return r1, r2

    dl_exec = ThreadPoolExecutor(max_workers=2)
    cnt_exec = ThreadPoolExecutor(max_workers=3)

    def _count_adt_stream(r1: Path, r2: Path, out_npz: Path) -> None:
        import sys
        from itertools import islice

        if str(count_script.parent) not in sys.path:
            sys.path.insert(0, str(count_script.parent))
        from count_adt import encode, mismatch_table

        sequences = [line.split("\t")[0] for line in ab_tsv.read_text().splitlines()[1:]]
        table_codes, table_ids = mismatch_table(sequences)
        p1 = subprocess.Popen(["gzip", "-dc", str(r1)], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["gzip", "-dc", str(r2)], stdout=subprocess.PIPE)
        assert p1.stdout is not None and p2.stdout is not None
        it1 = islice(p1.stdout, 1, None, 4)
        it2 = islice(p2.stdout, 1, None, 4)

        keys = np.zeros(0, dtype=np.uint64)
        cbs = np.zeros(0, dtype=np.uint64)
        feats = np.zeros(0, dtype=np.int32)
        total = matched = 0
        mix = np.uint64(0x9E3779B97F4A7C15)
        chunk = 1_000_000

        while True:
            b1 = list(islice(it1, chunk))
            b2 = list(islice(it2, chunk))
            if not b1 or not b2:
                break
            n = min(len(b1), len(b2))
            pairs = [(s1[:28], s2[:15]) for s1, s2 in zip(b1[:n], b2[:n]) if len(s1) >= 29 and len(s2) >= 16]
            if not pairs:
                continue
            a = np.frombuffer(b"".join(p[0] for p in pairs), dtype=np.uint8).reshape(len(pairs), 28)
            b = np.frombuffer(b"".join(p[1] for p in pairs), dtype=np.uint8).reshape(len(pairs), 15)
            cb, umi, adt = encode(a, 0, 16), encode(a, 16, 12), encode(b, 0, 15)
            pos = np.searchsorted(table_codes, adt)
            pos[pos == len(table_codes)] = 0
            hit = (table_codes[pos] == adt) & (cb != np.iinfo(np.uint64).max) & (umi != np.iinfo(np.uint64).max)
            feat = table_ids[pos][hit]
            cb, umi = cb[hit], umi[hit]
            total += len(pairs)
            matched += int(hit.sum())
            key = ((cb << np.uint64(24)) | umi) ^ (feat.astype(np.uint64) + np.uint64(1)) * mix
            _, first = np.unique(key, return_index=True)
            keys = np.concatenate([keys, key[first]])
            cbs = np.concatenate([cbs, cb[first]])
            feats = np.concatenate([feats, feat[first]])
            if len(keys) > 60_000_000:
                _, first = np.unique(keys, return_index=True)
                keys, cbs, feats = keys[first], cbs[first], feats[first]
        p1.wait()
        p2.wait()
        _, first = np.unique(keys, return_index=True)
        cbs, feats = cbs[first], feats[first]
        pair = np.unique(np.stack([cbs, feats.astype(np.uint64)], axis=1), axis=0, return_counts=True)
        np.savez_compressed(out_npz, cb=pair[0][:, 0], feature=pair[0][:, 1], n_umi=pair[1], total_reads=total, matched_reads=matched)

    def _count_one(lane: str, srr: str, r1: Path, r2: Path) -> None:
        out_npz = counts_dir / f"{lane}_full.npz"
        if out_npz.exists():
            return
        tmp_npz = counts_dir / f"{lane}_full.tmp.npz"
        print(f"[gse194315_spA] counting {lane} ({srr})...", flush=True)
        _count_adt_stream(r1, r2, tmp_npz)
        with np.load(tmp_npz) as chk:
            if int(chk["n_umi"].sum()) <= 0:
                raise RuntimeError(f"Empty counts in {tmp_npz}")
        tmp_npz.replace(out_npz)
        r1.unlink(missing_ok=True)
        r2.unlink(missing_ok=True)
        print(f"[gse194315_spA] counted {lane} -> {out_npz.name}", flush=True)

    pending = [(r.lane, r.srr) for r in lanes_df.itertuples(index=False) if not (counts_dir / f"{r.lane}_full.npz").exists()]
    pending.sort(
        key=lambda item: (
            item[0] in ("PBMC-04-3", "PBMC-04-4"),
            sum(
                (fastq_dir / f"{item[1]}_{i}.fastq.gz").stat().st_size
                if (fastq_dir / f"{item[1]}_{i}.fastq.gz").exists()
                else 0
                for i in (1, 2)
            ),
        ),
        reverse=True,
    )
    if pending:
        dl_futs = {dl_exec.submit(_download_lane_fastqs, ln, srr): (ln, srr) for ln, srr in pending}
        cnt_futs = []
        for fut in as_completed(dl_futs):
            ln, srr = dl_futs[fut]
            r1, r2 = fut.result()
            cnt_futs.append(cnt_exec.submit(_count_one, ln, srr, r1, r2))
        for cf in as_completed(cnt_futs):
            cf.result()
    dl_exec.shutdown(wait=True)
    cnt_exec.shutdown(wait=True)

    # Build AnnData & per-lane / per-run AmbientProfiles
    meta = pd.read_csv(meta_gz, sep="\t", compression="gzip")
    meta = meta[meta["Run"].isin(runs) & (meta["DemuxletDropletType"] == "SNG") & meta["IncludedInStudy"]].copy()
    meta["barcode"] = meta["CellName"].str.split("_").str[1] + "-1"

    antibodies = pd.read_csv(ab_tsv, sep="\t", dtype={"feature_id": str})
    ids = antibodies["feature_id"].tolist()
    is_isotype = antibodies["feature_name"].str.contains("isotype", case=False)
    clean = antibodies["feature_name"].str.replace(r"[^A-Za-z0-9_.-]", "-", regex=True)
    prot_names = np.where(is_isotype, clean + "_control_ADT", clean + "_ADT").tolist()

    def _barcode_code(bc: str) -> int:
        val = 0
        for ch in bc:
            val = (val << 2) | "ACGT".index(ch)
        return val

    adatas, proteins = [], []
    lane_inputs: dict[str, LaneAmbientInput] = {}
    run_parts: dict[str, list[tuple[sp.csr_matrix, np.ndarray, np.ndarray]]] = {r: [] for r in runs}
    qc_rows = []
    srr_lookup = dict(zip(lanes_df["lane"], lanes_df["srr"], strict=True))

    for lane, cells_df in meta.groupby("Sample"):
        run = lane.rsplit("-", 1)[0]
        prefix = proc_dir / lane
        barcodes = pd.read_csv(f"{prefix}.barcodes.tsv.gz", header=None)[0]
        features = pd.read_csv(f"{prefix}.features.tsv.gz", sep="\t", header=None, names=["id", "name", "type"], dtype=str)
        matrix = scipy.io.mmread(f"{prefix}.matrix.mtx.gz").tocsr().T.tocsr()
        is_adt = (features["type"] == "Antibody Capture").to_numpy()
        cells_idx = cells_df.set_index("barcode")
        keep = np.flatnonzero(barcodes.isin(cells_idx.index))
        obs = cells_idx.loc[barcodes.iloc[keep], ["Subject", "Status", "CellType"]].rename(
            columns={"Subject": "sample", "Status": "status", "CellType": "celltype"}
        )
        obs = obs.assign(batch=run, lane=lane)
        obs.index = [f"{lane}_{b}" for b in barcodes.iloc[keep]]
        genes = features.loc[~is_adt]
        a = ad.AnnData(matrix[keep][:, np.flatnonzero(~is_adt)], obs=obs, var=pd.DataFrame(index=genes["id"].to_numpy()))
        a.var["gene_name"] = genes["name"].to_numpy()
        adatas.append(a)
        adt_col = pd.Series(np.flatnonzero(is_adt), index=features.loc[is_adt, "id"])
        proteins.append(
            pd.DataFrame(matrix[keep][:, adt_col.loc[ids].to_numpy()].toarray(), index=obs.index, columns=prot_names)
        )

        npz_path = counts_dir / f"{lane}_full.npz"
        if not npz_path.exists():
            continue
        with np.load(npz_path) as npz:
            cb, feat, n_umi = npz["cb"], npz["feature"].astype(np.int64), npz["n_umi"]
            tot_reads = int(npz["total_reads"])
            mat_reads = int(npz["matched_reads"])
        codes, row_inv = np.unique(cb, return_inverse=True)
        raw_cnt = sp.csr_matrix((n_umi.astype(np.float64), (row_inv, feat)), shape=(len(codes), len(ids)))
        cell_codes = {_barcode_code(b.split("-")[0]) for b in barcodes}
        is_cell = np.isin(codes, np.fromiter(cell_codes, dtype=np.uint64))
        totals = np.asarray(raw_cnt.sum(axis=1)).ravel()

        bins = np.logspace(0, 5, 51)
        centres = np.sqrt(bins[1:] * bins[:-1])
        smooth = np.convolve(np.histogram(totals[~is_cell], bins)[0], np.ones(3) / 3, mode="same")
        hump_bins = np.flatnonzero((centres >= 10) & (centres < 300))
        hump_peak = hump_bins[np.argmax(smooth[hump_bins])]
        noise_peak = np.argmax(smooth[:6])
        valley = np.arange(noise_peak + 1, hump_peak)
        if len(valley) > 0:
            low = float(centres[valley[np.argmin(smooth[valley])]])
        else:
            after_noise = np.arange(noise_peak + 1, len(smooth) - 1)
            after_noise = after_noise[centres[after_noise] < 300]
            low = float(centres[after_noise[np.argmin(smooth[after_noise])]])
        high = float(np.quantile(totals[is_cell], 0.01))
        empty = ~is_cell & (totals >= low) & (totals <= high)

        sel = np.flatnonzero(is_cell | empty)
        sel_cnt = raw_cnt[sel].tocsr()
        raw_bc = np.array([f"{lane}_{i}" for i in range(len(sel))])
        cell_bc = raw_bc[is_cell[sel]]
        lane_inputs[lane] = LaneAmbientInput(
            raw_counts=sel_cnt,
            raw_barcodes=raw_bc,
            cell_barcodes=cell_bc,
            feature_names=prot_names,
            adt_features=prot_names,
        )
        run_parts[run].append((sel_cnt, raw_bc, cell_bc))
        emp_tots = totals[empty]
        cell_tots = totals[is_cell]
        qc_rows.append(
            {
                "lane": lane,
                "run": run,
                "srr": srr_lookup.get(lane, ""),
                "total_reads": tot_reads,
                "matched_reads": mat_reads,
                "window_low": low,
                "window_high": high,
                "n_empty_droplets": int(empty.sum()),
                "n_cells_kept": int(len(keep)),
                "median_empty_umi": float(np.median(emp_tots)),
                "mean_empty_umi": float(np.mean(emp_tots)),
                "median_cell_umi": float(np.median(cell_tots)),
            }
        )

    adata = ad.concat(adatas, join="inner")
    adata.var["gene_ids"] = adata.var_names
    adata.var_names = adatas[0].var.loc[adata.var_names, "gene_name"].to_numpy()
    adata.var_names_make_unique()
    protein_df = pd.concat(proteins).loc[adata.obs_names]
    adata.obsm["protein"] = protein_df
    per_donor = adata.obs["sample"].value_counts()
    kept_d = adata.obs["sample"].isin(per_donor[per_donor >= 30].index)
    if not kept_d.all():
        adata = adata[kept_d].copy()
    # Single-valued donor_pool per donor for pool-stratified design & PERMANOVA
    d_batch = pd.crosstab(adata.obs["sample"], adata.obs["batch"])
    pool_map = {}
    for d in d_batch.index:
        if d_batch.loc[d].get("PBMC-05", 0) > 0:
            pool_map[d] = "PBMC-05"
        elif d_batch.loc[d].get("PBMC-03", 0) >= d_batch.loc[d].get("PBMC-04", 0):
            pool_map[d] = "PBMC-03"
        else:
            pool_map[d] = "PBMC-04"
    adata.obs["donor_pool"] = adata.obs["sample"].astype(str).map(pool_map).astype("category")
    adata.layers["counts"] = adata.X.copy()
    sc.pp.highly_variable_genes(adata, n_top_genes=4000, flavor="seurat_v3", batch_key="batch", layer="counts", subset=True)

    amb_per_lane = estimate_adt_ambient_per_sample(
        lane_inputs, adt_features=prot_names, index_key="lane", method="umi_window", min_raw_counts=1, shrinkage="empirical_bayes"
    )
    run_inputs = {}
    amb_per_batch_dict = {}
    for run, plist in run_parts.items():
        r_mat = sp.vstack([x[0] for x in plist]).tocsr()
        r_bc = np.concatenate([x[1] for x in plist])
        c_bc = np.concatenate([x[2] for x in plist])
        run_inputs[run] = LaneAmbientInput(
            raw_counts=r_mat, raw_barcodes=r_bc, cell_barcodes=c_bc, feature_names=prot_names, adt_features=prot_names
        )
        amb_per_batch_dict[run] = estimate_adt_ambient(
            r_mat, raw_barcodes=r_bc, cell_barcodes=c_bc, feature_names=prot_names, adt_features=prot_names, method="umi_window", min_raw_counts=1
        )
    amb_per_batch_idx = estimate_adt_ambient_per_sample(
        run_inputs, adt_features=prot_names, index_key="batch", method="umi_window", min_raw_counts=1, shrinkage="empirical_bayes"
    )
    all_mat = sp.vstack([x.raw_counts for x in run_inputs.values()]).tocsr()
    all_rbc = np.concatenate([x.raw_barcodes for x in run_inputs.values()])
    all_cbc = np.concatenate([x.cell_barcodes for x in run_inputs.values()])
    amb_pooled = estimate_adt_ambient(
        all_mat, raw_barcodes=all_rbc, cell_barcodes=all_cbc, feature_names=prot_names, adt_features=prot_names, method="umi_window", min_raw_counts=1
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_dir / "adata.h5ad")
    (out_dir / "ambient_per_lane.pkl").write_bytes(pickle.dumps(amb_per_lane))
    (out_dir / "ambient_per_batch.pkl").write_bytes(pickle.dumps(amb_per_batch_dict))
    (out_dir / "ambient_per_batch_indexed.pkl").write_bytes(pickle.dumps(amb_per_batch_idx))
    (out_dir / "ambient_pooled.pkl").write_bytes(pickle.dumps(amb_pooled))
    pd.DataFrame(qc_rows).to_csv(out_dir / "lane_qc.tsv", sep="\t", index=False)
    print(f"[gse194315_spA] saved {adata.shape}, proteins={len(prot_names)}, lanes={len(qc_rows)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", default=["tenx_3p_v3", "malt", "pbmc5p", "pbmc3p31", "pdc101"])
    args = parser.parse_args()
    ARCHIVE_BENCH.mkdir(parents=True, exist_ok=True)
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    for t in args.targets:
        if t in TENX_URLS:
            prepare_tenx(t)
        elif t == "pdc101":
            prepare_pdc101()
        elif t == "gse328561_holdout":
            prepare_gse328561_holdout()
        elif t == "gse194315_spA":
            prepare_gse194315_spA()
        else:
            print(f"Unknown target: {t}")


if __name__ == "__main__":
    main()
