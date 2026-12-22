"""Purpose: count ADT UMIs per cell barcode (cells and empty droplets) from the PDC101 FACS ADT FASTQs.
Run:     python experiments/figures/common/count_pdc101_adt.py <library 1|2>
Inputs:  raw_pdc101/facs_adt_runs.tsv [ENA runs], raw_pdc101/fastq/<run>_{1,2}.fastq.gz [download_pdc101_adt.sh],
         raw_pdc101/GSE229791_PDC101.adt.matrix.txt.gz [antibody barcode sequences and names, GEO]
Outputs: raw_pdc101/counts/facs_adt_library_<n>.npz  [cb (2-bit uint64), feature (index in names), n_umi]
         raw_pdc101/counts/antibodies.tsv            [feature index, sequence, name]
"""

import gzip
import subprocess
import sys
from itertools import islice
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RAW = Path("/exports/archive/hg-funcgenom-research/mdmanurung/mrtotalvi_bench/raw_pdc101")
sys.path.insert(0, str(ROOT / "experiments/2026-12-13-gse194315-showcase/scripts"))
from count_adt import encode, mismatch_table  # noqa: E402

CHUNK = 1_000_000  # reads per chunk
MAX_KEYS = 60_000_000  # deduplicate in memory once this many (cell, UMI, antibody) keys are held
MIX = np.uint64(0x9E3779B97F4A7C15)

library = sys.argv[1]
(RAW / "counts").mkdir(exist_ok=True)

# Antibody barcodes: first two columns of the GEO matrix; HTO rows are hashtags, not antibodies
ab = []
with gzip.open(RAW / "GSE229791_PDC101.adt.matrix.txt.gz", "rt") as fh:
    next(fh)
    for line in fh:
        seq, name = line.split("\t", 2)[:2]
        if not name.startswith("HTO"):
            ab.append((seq, name))
with open(RAW / "counts/antibodies.tsv", "w") as out:
    out.write("feature\tsequence\tname\n")
    out.writelines(f"{i}\t{s}\t{n}\n" for i, (s, n) in enumerate(ab))
table_codes, table_ids = mismatch_table([s for s, _ in ab])

runs = [
    line.split("\t")[0]
    for line in (RAW / "facs_adt_runs.tsv").read_text().splitlines()
    if line.split("\t")[1] == f"FACS ADT library {library}"
]
r1 = [str(RAW / f"fastq/{r}_1.fastq.gz") for r in sorted(runs)]
r2 = [str(RAW / f"fastq/{r}_2.fastq.gz") for r in sorted(runs)]
p1 = subprocess.Popen(["gzip", "-dc", *r1], stdout=subprocess.PIPE)
p2 = subprocess.Popen(["gzip", "-dc", *r2], stdout=subprocess.PIPE)
it1, it2 = islice(p1.stdout, 1, None, 4), islice(p2.stdout, 1, None, 4)

keys = np.zeros(0, dtype=np.uint64)
cbs = np.zeros(0, dtype=np.uint64)
feats = np.zeros(0, dtype=np.int32)
total = matched = 0
while True:
    b1, b2 = list(islice(it1, CHUNK)), list(islice(it2, CHUNK))
    if not b1 or not b2:
        break
    pairs = [(s1[:28], s2[:15]) for s1, s2 in zip(b1, b2) if len(s1) >= 29 and len(s2) >= 16]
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
    key = ((cb << np.uint64(24)) | umi) ^ (feat.astype(np.uint64) + np.uint64(1)) * MIX
    _, first = np.unique(key, return_index=True)
    keys = np.concatenate([keys, key[first]])
    cbs = np.concatenate([cbs, cb[first]])
    feats = np.concatenate([feats, feat[first]])
    if len(keys) > MAX_KEYS:
        _, first = np.unique(keys, return_index=True)
        keys, cbs, feats = keys[first], cbs[first], feats[first]
p1.wait()
p2.wait()

_, first = np.unique(keys, return_index=True)
pair, n_umi = np.unique(np.stack([cbs[first], feats[first].astype(np.uint64)], axis=1), axis=0, return_counts=True)
np.savez_compressed(
    RAW / f"counts/facs_adt_library_{library}.npz",
    cb=pair[:, 0],
    feature=pair[:, 1],
    n_umi=n_umi,
    total_reads=total,
    matched_reads=matched,
)
print(f"library {library}: {total} reads, {matched} matched, {len(pair)} (cell, antibody) pairs, {int(n_umi.sum())} UMIs")
