"""Replace the PDC101 stand-in empty droplets with true empty droplets.

Run:     python experiments/figures/common/build_pdc101_empty.py
Inputs:  raw_pdc101/counts/facs_adt_library_{1,2}.npz, antibodies.tsv [count_pdc101_adt.py]
         raw_pdc101/GSE229791_PDC101.adt.matrix.txt.gz [GEO: filtered cell barcodes]
         prepared/pdc101/adata.h5ad [protein column names]
Outputs: prepared/pdc101/ambient_pooled.pkl   [AmbientProfile, umi_window method, both lanes pooled]
         prepared/pdc101/empty_adt.npz        [counts of empty droplets, proteins]
         prepared/pdc101/empty_provenance.json
         the previous files are kept as *_standin_lowest5pct.*
"""

import gzip
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from hdprovi.preprocessing import estimate_adt_ambient

BENCH = Path(os.environ.get("HDPROVI_DATA_DIR", Path(__file__).resolve().parents[3] / "data"))
RAW = BENCH / "raw_pdc101"
OUT = BENCH / "prepared/pdc101"
LANE_OF_SUFFIX = {"0": "1", "1": "2"}  # barcode suffix in the GEO matrix -> FACS ADT library
EMPTY_WINDOW = (1.5, 3.0)  # log10(total ADT UMI + 1) of the empty-droplet window, as for the Mulè lanes

# Keep the stand-in files before replacing them
for name in ("ambient_pooled.pkl", "empty_adt.npz"):
    keep = OUT / name.replace(".", "_standin_lowest5pct.", 1)
    if not keep.exists():
        shutil.copy2(OUT / name, keep)

# Antibody names, as prepare_pdc101 builds them: "<name>_<barcode sequence>"
ab = pd.read_csv(RAW / "counts/antibodies.tsv", sep="\t")
prot_names = [f"{n}_{s}".replace("/", "-") for n, s in zip(ab["name"], ab["sequence"], strict=True)]
adata_cols = list(ad.read_h5ad(OUT / "adata.h5ad", backed="r").obsm["protein"].columns)
if sorted(prot_names) != sorted(adata_cols):
    raise ValueError("Antibody names rebuilt from the GEO matrix differ from adata.obsm['protein'] columns.")

# Cell barcodes (sequence-lane) from the GEO header
header = gzip.open(RAW / "GSE229791_PDC101.adt.matrix.txt.gz", "rt").readline().rstrip("\n").split("\t")[2:]
cell_ids = {f"{h.split('-')[0]}-{LANE_OF_SUFFIX[h.split('-')[1].split('.')[0]]}" for h in header}

# One sparse droplets x antibodies matrix over both lanes, barcodes named "<code>-<lane>"
blocks, names = [], []
for lane in ("1", "2"):
    z = np.load(RAW / f"counts/facs_adt_library_{lane}.npz")
    codes, row = np.unique(z["cb"], return_inverse=True)
    blocks.append(sp.csr_matrix((z["n_umi"], (row, z["feature"].astype(int))), shape=(len(codes), len(ab))))
    names += [f"{int(c)}-{lane}" for c in codes]
dec = {}  # cell sequence -> 2-bit code, to compare with the counted codes


def encode_str(seq):
    """2-bit encode an ACGT barcode string into an integer."""
    code = 0
    for base in seq:
        code = (code << 2) | "ACGT".index(base)
    return code


cell_names = {f"{encode_str(c.split('-')[0])}-{c.split('-')[1]}" for c in cell_ids}
raw = sp.vstack(blocks).tocsr()
names = np.array(names)
is_cell = np.isin(names, list(cell_names))
if is_cell.sum() != len(cell_names):
    raise ValueError(f"{len(cell_names) - is_cell.sum()} filtered cells are missing from the counted barcodes.")

adt_total = np.asarray(raw.sum(axis=1)).ravel()
empty = ~is_cell & (np.log10(adt_total + 1) >= EMPTY_WINDOW[0]) & (np.log10(adt_total + 1) <= EMPTY_WINDOW[1])

# scar scores droplets on the whole transcriptome; only ADT counts are counted here, so use the UMI window
profile = estimate_adt_ambient(
    raw,
    raw_barcodes=names,
    cell_barcodes=names[is_cell],
    feature_names=prot_names,
    adt_features=prot_names,
    method="umi_window",
    umi_bounds=(int(10 ** EMPTY_WINDOW[0] - 1), int(10 ** EMPTY_WINDOW[1] - 1)),
)

(OUT / "ambient_pooled.pkl").write_bytes(pickle.dumps(profile))
np.savez_compressed(OUT / "empty_adt.npz", counts=raw[np.flatnonzero(empty)].toarray().astype(np.float32), proteins=np.array(prot_names))
(OUT / "empty_provenance.json").write_text(
    json.dumps(
        {
            "source": "ENA PRJNA955827 FACS ADT library 1 and 2 (GEO GSE229791 PDC101)",
            "fastq_md5": "checked against ENA by download_pdc101_adt.sh",
            "n_cells": int(is_cell.sum()),
            "n_empty_droplets": int(empty.sum()),
            "empty_window_log10_total_plus_1": EMPTY_WINDOW,
            "n_barcodes_counted": int(len(names)),
            "ambient_method": "umi_window, lanes pooled",
            "ambient_pooled_sha256": hashlib.sha256((OUT / "ambient_pooled.pkl").read_bytes()).hexdigest(),
        },
        indent=1,
    )
)
print((OUT / "empty_provenance.json").read_text())
