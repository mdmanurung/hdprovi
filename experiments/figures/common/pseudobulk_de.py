"""Purpose: donor-level pseudobulk DE with edgeR (quasi-likelihood) and PyDESeq2, for the HDProVI concordance checks.
Run:     imported by fig4_cohort_and_de/run_fig4.py
Inputs:  a samples x genes integer count matrix and one two-level group label per sample
Outputs: DataFrame indexed by gene with columns log2fc, pvalue, fdr (Benjamini-Hochberg over the tested genes)
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

R_BIN = "/exports/archive/hg-funcgenom-research/mdmanurung/conda/envs/R4_51/bin/Rscript"
PY_DESEQ2 = "/exports/archive/hg-funcgenom-research/mdmanurung/conda/envs/scvi-test/bin/python"

# edgeR: filterByExpr, TMM, glmQLFit/glmQLFTest on the second level vs the first
EDGER = """
suppressPackageStartupMessages(library(edgeR))
d <- commandArgs(TRUE)[1]
cnt <- t(as.matrix(read.csv(file.path(d, "counts.csv"), row.names = 1, check.names = FALSE)))
grp <- factor(read.csv(file.path(d, "group.csv"))$group)
y <- DGEList(counts = cnt, group = grp)
y <- y[filterByExpr(y), , keep.lib.sizes = FALSE]
y <- calcNormFactors(y)
design <- model.matrix(~ grp)
y <- estimateDisp(y, design)
tt <- topTags(glmQLFTest(glmQLFit(y, design), coef = 2), n = Inf, sort.by = "none")$table
write.csv(data.frame(gene = rownames(tt), log2fc = tt$logFC, pvalue = tt$PValue, fdr = tt$FDR), file.path(d, "out.csv"), row.names = FALSE)
"""

PYDESEQ2 = """
import sys
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
d = sys.argv[1]
cnt = pd.read_csv(f"{d}/counts.csv", index_col=0)
meta = pd.read_csv(f"{d}/group.csv").set_index("sample")
cnt = cnt.loc[:, cnt.sum(axis=0) >= 10]
levels = sorted(meta["group"].unique())
dds = DeseqDataSet(counts=cnt, metadata=meta, design="~group", ref_level=("group", levels[0]), quiet=True)
dds.deseq2()
st = DeseqStats(dds, contrast=["group", levels[1], levels[0]], quiet=True)
st.summary()
r = st.results_df
pd.DataFrame({"gene": r.index, "log2fc": r["log2FoldChange"].to_numpy(), "pvalue": r["pvalue"].to_numpy(), "fdr": r["padj"].to_numpy()}).to_csv(f"{d}/out.csv", index=False)
"""


def pseudobulk_de(counts: pd.DataFrame, group: pd.Series, engine: str) -> pd.DataFrame:
    """Two-group pseudobulk test, second sorted level vs first; ``engine`` is ``"edger"`` or ``"pydeseq2"``."""
    if list(counts.index) != list(group.index):
        raise ValueError("counts rows and group index must be the same samples in the same order.")
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / "experiments" / "2026-12-20-figure-suite-fixes") as tmp:
        counts.round().astype(int).to_csv(f"{tmp}/counts.csv")
        pd.DataFrame({"sample": group.index, "group": group.astype(str).to_numpy()}).to_csv(f"{tmp}/group.csv", index=False)
        if engine == "edger":
            subprocess.run([R_BIN, "-e", EDGER, tmp], check=True, capture_output=True)
        elif engine == "pydeseq2":
            subprocess.run([PY_DESEQ2, "-c", PYDESEQ2, tmp], check=True, capture_output=True)
        else:
            raise ValueError(f"engine must be 'edger' or 'pydeseq2', got {engine!r}")
        out = pd.read_csv(f"{tmp}/out.csv").set_index("gene")
    out["fdr"] = out["fdr"].where(np.isfinite(out["pvalue"]))
    return out
