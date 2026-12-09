"""CITE-seq simulator with known native, ambient and nonspecific counts and batch effects.

Copied from mrtotalvi_bench/plan_v3_20261130/sim/simulate_v3.py. Added here: per-capture
RNA and ADT gains (`rna_batch_sd`, `adt_batch_sd`) and a design that puts every donor in
both captures (`crossed=True`). With both SDs at 0 and `crossed=False` the output is
unchanged (test_simulate.py).

Original header:

Purpose: plant known ADT components for the MrTotalVI plan v3 simulated tier.
    Copied from tests/_simulate_adt.py::simulate_citeseq at commit 98ab8a4. The RNA,
    ambient, nonspecific and empty-droplet rules are unchanged. New here: two
    allocation laws with realized N, A, B (P3-30, P3-41), 16 donors (P3-33, P3-71),
    a 29 x 2 panel (P3-54), a graded donor protein program (P3-50, P3-72), the
    ADR-0012 RNA donor program (P3-89), an optional heterotypic-doublet scenario
    (P3-81, P3-82), an optional ambient-composition-spread scenario (P3-114,
    P3-124, P3-125) and ppc_summaries (P3-73).
Run: imported, e.g. ``from simulate_v3 import simulate_citeseq_v3, ppc_summaries``.
Inputs: none.
Outputs: none on disk; ``simulate_citeseq_v3`` returns ``(adata, truth, empties)``.

Per cell i and protein j the latent rates are
    A = burden_i * composition_j        free ambient
    B = softplus(eta_j + lam_j * h_i)   cell-associated nonspecific binding
    N = native signal                   zero for isotypes and absent markers
and the observed count is Y = N + A + B under one of two laws:
    "additive"           N, A, B are independent NB(rate, part_theta) draws, with
                         part_theta = THETA * sum(rate**2) / sum(rate)**2 per cell
                         and protein, so Y has variance T + T**2 / THETA for total
                         rate T, as under the other law (P3-109).
    "shared_multiplier"  g ~ Gamma(THETA, 1 / THETA), Y ~ Poisson(g * (N + A + B)
                         rates), then Y is split multinomially by the rate shares.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Design -----------------------------------------------------------------------
# Defaults follow the decision rows in roadmap_20261126/decisions_grill.tsv.
# Constants marked OPEN have no approved decision row yet; README.md lists them.
DONORS_PER_CONDITION = 8  # P3-33: 8 per group; first half "ctrl", second half "stim"
CELLS_PER_DONOR = 400  # P3-71
N_EMPTY = 6000  # P3-71
N_TARGETS = 29  # P3-54
N_ISOTYPES = 2  # P3-54
DONOR_LOG2_MAX = 1.5  # P3-72: levels 0 to 1.5 spread over donors within condition
N_GRADED = 5  # P3-72: targets that carry the donor program
GRADED_CELL_TYPE = 2  # P3-111: not ct1 (stim induction), not ct3 (FcR)
GRADED_BASE = 150.0  # P3-111: the median of the native level law
DOUBLET_RATE = 0.05  # P3-110: share of barcodes per donor that are doublets, if on
# RNA donor program of ADR-0012 (P3-89), from latent_ambient_20261124/scripts/01_simulate-data.py
RNA_PROGRAM_GENES = range(10, 20)  # the stim program keeps genes 0-9
RNA_PROGRAM_CELL_TYPE = 1
# log2 level by donor order within each condition; repeated to fill the condition,
# so each capture well (donor % 2) holds mean level 0.75.
RNA_PROGRAM_LEVELS = (0.0, 1.0, 1.5, 0.5)
# OPEN: under the ambient-spread scenario, do empty droplets also draw their own
# Dirichlet(kappa * a) composition (True) or keep the capture's a (False)?
EMPTY_DROPLET_SPREAD: bool | None = None

# Inherited from tests/_simulate_adt.py at 98ab8a4 ------------------------------
N_CELL_TYPES = 4  # type 3 is FcR-high (monocyte-like)
N_GENES = 200
N_INDUCED = 2  # low-abundance targets induced in stim donors, cell type 1
N_ABSENT = 3  # targets with no native signal anywhere
ISOTYPE_NAMES = ["IgG1_iso", "IgG2a_iso", "IgG2b_iso", "IgG3_iso"]
THETA = 20.0  # dispersion of the total count under both laws (P3-109)
N_TRANSCRIPTOME = 20000
ALLOCATIONS = ("additive", "shared_multiplier")


def _nb(rng, mu, theta):
    return rng.poisson(rng.gamma(theta, mu / theta))


def panel_layout(n_targets: int = N_TARGETS, n_isotypes: int = N_ISOTYPES) -> dict:
    """Return protein names and the target index of each planted role.

    Targets run P00..; the last ``N_ABSENT`` are absent, the ``N_INDUCED`` before
    them are stim-induced and the ``N_GRADED`` before those carry the donor program.
    """
    if n_targets < N_GRADED + N_INDUCED + N_ABSENT + 1 or not 1 <= n_isotypes <= len(ISOTYPE_NAMES):
        raise ValueError(f"unsupported panel: {n_targets} targets x {n_isotypes} isotypes")
    isotypes = ISOTYPE_NAMES[:n_isotypes]
    absent = list(range(n_targets - N_ABSENT, n_targets))
    induced = list(range(absent[0] - N_INDUCED, absent[0]))
    graded = list(range(induced[0] - N_GRADED, induced[0]))
    return {
        "proteins": [f"P{t:02d}" for t in range(n_targets)] + isotypes,
        "isotypes": isotypes,
        "absent": absent,
        "induced": induced,
        "graded": graded,
    }


def simulate_citeseq_v3(
    seed: int = 0,
    allocation: str = "additive",
    donors_per_condition: int = DONORS_PER_CONDITION,
    cells_per_donor: int = CELLS_PER_DONOR,
    n_empty: int = N_EMPTY,
    n_targets: int = N_TARGETS,
    n_isotypes: int = N_ISOTYPES,
    donor_log2_max: float = DONOR_LOG2_MAX,
    doublets: bool = False,
    doublet_rate: float = DOUBLET_RATE,
    stim_ambient_fold: float = 1.0,
    batch_specific_ambient: bool = False,
    ambient_spread: bool = False,
    ambient_kappa: float | None = None,
    rna_batch_sd: float = 0.0,
    adt_batch_sd: float = 0.0,
    crossed: bool = False,
):
    """Return ``(adata, truth, empties)``.

    ``adata`` has RNA counts in ``X`` and ADT counts in ``obsm["protein"]`` (DataFrame).
    ``empties`` is a dict with the unfiltered droplet matrix, barcodes and feature
    names for ambient calibration.

    ``truth`` keys (cells x proteins DataFrames unless noted):

    - ``native``, ``ambient``, ``nonspecific``: latent rates (means) of N, A, B.
    - ``N``, ``A``, ``B``: realized integer counts; ``N + A + B`` is the ADT matrix.
    - ``multiplier``: the shared Gamma multiplier (``"shared_multiplier"`` only).
    - ``part_theta``: the NB dispersion parameter shared by the three parts of a
      cell and protein (``"additive"`` only).
    - ``cell_composition``: the ambient composition of each cell, so ``ambient`` is
      ``burden * cell_composition``. It is the capture's composition unless the
      spread scenario is on.
    - ``ambient_kappa`` (``None`` when the spread scenario is off) and
      ``empty_droplet_spread`` (bool).
    - ``donor_program_share`` (Series per cell): expected share of the RNA donor
      program genes in the cell's RNA. ``donor_levels``: donors x (``condition``,
      ``level``), the planted log2 level of the RNA program.
      ``donor_program_genes`` (gene names) and ``donor_program_cell_type``.
    - ``donor_log2_effect``: donors x proteins, the planted log2 effect on the native
      rate in ``graded_cell_type``; zero outside ``graded_targets``.
    - ``is_doublet``: bool Series per cell; ``doublet_partner_type``: the partner's
      cell type, ``"none"`` for singlets.
    - ``h``, ``burden`` (Series per cell), ``composition`` (Series per protein).
    - ``isotypes``, ``absent_targets``, ``induced_targets``, ``graded_targets``
      (lists of protein names), ``graded_cell_type``, ``allocation``,
      ``doublet_rate`` (the nominal rate, 0.0 when the scenario is off) and
      ``doublet_rate_realized`` (``is_doublet.mean()``).

    ``obs["donor"]`` has categories in numeric order (d0, d1, ..., d15); the 98ab8a4
    simulator used the default lexicographic order.

    Doublet scenario (``doublets=True``): in every donor, ``round(doublet_rate *
    cells_per_donor)`` barcodes get a second cell of the same donor and another cell
    type. Python rounds halves to even, so the realized rate differs from the
    nominal one when the product is not an integer (2 of 50 cells at 0.05).
    RNA, native and nonspecific rates of the two cells add; the free ambient
    rate is that of one droplet. ``obs["cell_type"]`` keeps the first cell's type.

    Two limits of the doublet scenario:

    - A doublet data set is not a paired copy of the base data set at the same
      seed. Only the latent rates of singlets and ``truth["ambient"]`` are shared.
      Realized RNA and ADT counts of singlets and the empty droplets differ,
      because the count draws shift once the first doublet changes a rate.
    - A ct2 partner carries the graded program into a barcode labelled with
      another cell type. ``donor_log2_effect`` and ``graded_cell_type`` describe
      singlets only. Scoring code should use ``is_doublet`` and
      ``doublet_partner_type`` when it builds a donor slope, since a pseudobulk by
      ``obs["cell_type"]`` sees program signal outside ct2.

    A doublet with a ct1 partner also carries the RNA donor program into a barcode
    of another label. ``donor_program_share`` is each barcode's own expected share.

    RNA donor program (P3-89, ADR-0012): in ct1, genes G010-G019 are multiplied by
    ``2**level`` before the library normalisation. ``donors_per_condition`` must be
    a multiple of 4.

    Ambient spread scenario (``ambient_spread=True``): each cell draws its ambient
    composition from ``Dirichlet(ambient_kappa * a)``, with ``a`` the composition
    of its capture. ``ambient_kappa`` has no default: it is the median kappa of the
    D01 fits on the 5 public sets (P3-124). The draws use their own Generator, so
    native, nonspecific, burden and ``composition`` match the base data set at the
    same seed; realized counts do not. The scenario raises while
    ``EMPTY_DROPLET_SPREAD`` is unset.
    """
    if allocation not in ALLOCATIONS:
        raise ValueError(f"allocation must be one of {ALLOCATIONS}, got {allocation!r}")
    if donors_per_condition % len(RNA_PROGRAM_LEVELS):
        raise ValueError(f"donors_per_condition must be a multiple of 4, got {donors_per_condition}")
    if ambient_spread:
        if ambient_kappa is None or not ambient_kappa > 0:
            raise ValueError(f"ambient_spread needs ambient_kappa > 0 (P3-124), got {ambient_kappa}")
        if EMPTY_DROPLET_SPREAD is None:
            raise ValueError("OPEN: EMPTY_DROPLET_SPREAD is unset (do empty droplets get the composition spread?)")
    elif ambient_kappa is not None:
        raise ValueError("ambient_kappa was given but ambient_spread is off")
    rng = np.random.default_rng(seed)
    # A second stream picks the doublets, so the latent rates of singlets do not
    # depend on whether the scenario is on. Realized counts do: see the docstring.
    rng_doublet = np.random.default_rng([seed, 1])
    rng_spread = np.random.default_rng([seed, 2])
    rng_batch = np.random.default_rng([seed, 3])
    layout = panel_layout(n_targets, n_isotypes)
    proteins = layout["proteins"]
    n_prot = len(proteins)
    target = np.array([p not in layout["isotypes"] for p in proteins])
    planted = layout["absent"] + layout["induced"] + layout["graded"]

    n_donors = 2 * donors_per_condition
    n_cells = n_donors * cells_per_donor
    donor = np.repeat(np.arange(n_donors), cells_per_donor)
    # Two capture wells. Nested: whole donors per well. Crossed: each donor in both.
    batch = np.tile(np.arange(cells_per_donor) % 2, n_donors) if crossed else donor % 2
    stim = donor >= donors_per_condition
    cell_type = rng.integers(0, N_CELL_TYPES, n_cells)

    # RNA rates: cell-type programs plus a stim program in cell type 1.
    gene_base = rng.lognormal(-1.0, 1.0, N_GENES)
    type_fc = rng.lognormal(0.0, 0.8, (N_CELL_TYPES, N_GENES))
    stim_fc = np.ones(N_GENES)
    stim_fc[:10] = 4.0
    rna_mu = gene_base * type_fc[cell_type]
    rna_mu[(cell_type == 1) & stim] *= stim_fc
    # RNA donor program: the same level pattern in both conditions.
    rna_level = np.tile(RNA_PROGRAM_LEVELS, n_donors // len(RNA_PROGRAM_LEVELS))
    in_rna_program = cell_type == RNA_PROGRAM_CELL_TYPE
    rna_mu[np.ix_(in_rna_program, RNA_PROGRAM_GENES)] *= 2.0 ** rna_level[donor[in_rna_program], None]
    # Per-capture log-normal gene gains, applied before the library normalisation.
    rna_log_gain = rna_batch_sd * rng_batch.standard_normal((2, N_GENES))
    rna_mu = rna_mu * np.exp(rna_log_gain)[batch]
    lib = rng.lognormal(np.log(1500), 0.3, n_cells)
    rna_mu = rna_mu / rna_mu.sum(axis=1, keepdims=True) * lib[:, None]

    # Native protein: each ordinary target is positive in 1-2 cell types.
    native_type = np.zeros((N_CELL_TYPES, n_prot))
    for t in range(n_targets):
        if t in planted:
            continue
        pos = rng.choice(N_CELL_TYPES, size=rng.integers(1, 3), replace=False)
        native_type[pos, t] = rng.lognormal(np.log(150), 0.6, pos.size)
    # Graded targets are positive only in the program cell type, at mid abundance.
    native_type[GRADED_CELL_TYPE, layout["graded"]] = GRADED_BASE
    native = native_type[cell_type] * rng.lognormal(0.0, 0.3, (n_cells, n_prot))
    for t in layout["induced"]:
        native[(cell_type == 1) & stim, t] = rng.lognormal(np.log(15), 0.3, ((cell_type == 1) & stim).sum())

    # Graded donor program: evenly spaced log2 levels, shuffled over the donors of
    # each condition, multiply the native rate of the program cell type.
    levels = np.linspace(0.0, donor_log2_max, donors_per_condition)
    donor_level = np.concatenate([rng.permutation(levels), rng.permutation(levels)])
    donor_log2 = np.zeros((n_donors, n_prot))
    donor_log2[:, layout["graded"]] = donor_level[:, None]
    in_program = cell_type == GRADED_CELL_TYPE
    native[in_program] *= 2.0 ** donor_log2[donor[in_program]]
    native[:, ~target] = 0.0

    # Free ambient: pooled composition, per-cell burden around 25 counts.
    composition = rng.dirichlet(np.full(n_prot, 2.0))
    composition[~target] *= 0.5
    composition /= composition.sum()
    # Optional second staining pool: well 1 gets a shifted ambient composition.
    compositions = np.stack([composition, composition])
    if batch_specific_ambient:
        other = rng.dirichlet(np.full(n_prot, 2.0))
        other[~target] *= 0.5
        compositions[1] = 0.3 * composition + 0.7 * other / other.sum()
    burden = rng.lognormal(np.log(25), 0.5, n_cells)
    # Confounding stress test: stim donors carry more free ambient.
    burden = burden * np.where(stim, stim_ambient_fold, 1.0)
    cell_composition = compositions[batch]
    if ambient_spread:
        cell_composition = np.stack([rng_spread.dirichlet(ambient_kappa * a) for a in cell_composition])
    ambient = burden[:, None] * cell_composition

    # Nonspecific binding: higher h in the FcR-high cell type.
    h = rng.normal(0.0, 1.0, n_cells) + 1.5 * (cell_type == 3)
    eta = rng.normal(1.0, 0.4, n_prot)
    lam = rng.uniform(0.4, 0.9, n_prot)
    nonspecific = np.log1p(np.exp(eta[None, :] + lam[None, :] * h[:, None]))

    # Heterotypic doublets: add a second cell's RNA, native and nonspecific rates.
    is_doublet = np.zeros(n_cells, dtype=bool)
    partner_type = np.full(n_cells, "none", dtype=object)
    if doublets:
        first, second = [], []
        for d in range(n_donors):
            cells = np.flatnonzero(donor == d)
            picked = rng_doublet.choice(cells, size=round(doublet_rate * cells_per_donor), replace=False)
            for i in picked:
                first.append(i)
                second.append(rng_doublet.choice(cells[cell_type[cells] != cell_type[i]]))
        first, second = np.array(first, dtype=int), np.array(second, dtype=int)
        # Fancy indexing on the right copies, so partners contribute singlet rates.
        rna_mu[first] = rna_mu[first] + rna_mu[second]
        native[first] = native[first] + native[second]
        nonspecific[first] = nonspecific[first] + nonspecific[second]
        is_doublet[first] = True
        partner_type[first] = [f"ct{c}" for c in cell_type[second]]

    # Donor program share without the capture gain, so it holds donor biology only.
    biology = rna_mu / np.exp(rna_log_gain)[batch]
    program_share = biology[:, RNA_PROGRAM_GENES].sum(axis=1) / biology.sum(axis=1)
    rna = _nb(rng, rna_mu, 5.0)
    # Per-capture protein detection efficiency: it scales every component alike.
    adt_log_gain = adt_batch_sd * rng_batch.standard_normal((2, n_prot))
    gain = np.exp(adt_log_gain)
    native, ambient, nonspecific = (x * gain[batch] for x in (native, ambient, nonspecific))

    # Realized components (cells x proteins x [N, A, B]).
    rates = np.stack([native, ambient, nonspecific], axis=-1)
    multiplier = part_theta = None
    if allocation == "additive":
        # sum(rate**2 / part_theta) = total**2 / THETA: Y gets the excess variance of NB(total, THETA).
        share = rates / rates.sum(axis=-1, keepdims=True)
        part_theta = THETA * (share**2).sum(axis=-1)
        parts = _nb(rng, rates, part_theta[..., None])
    else:
        multiplier = rng.gamma(THETA, 1.0 / THETA, (n_cells, n_prot))
        total = rates.sum(axis=-1)
        parts = rng.multinomial(rng.poisson(multiplier * total), rates / total[..., None])
    parts = parts.astype(np.int64)
    adt = parts.sum(axis=-1)

    donor_names = [f"d{d}" for d in range(n_donors)]
    obs = pd.DataFrame(
        {
            "donor": pd.Categorical([donor_names[d] for d in donor], categories=donor_names),
            "batch": pd.Categorical([f"well{b}" for b in batch]),
            "condition": pd.Categorical(np.where(stim, "stim", "ctrl"), categories=["ctrl", "stim"]),
            "cell_type": pd.Categorical([f"ct{c}" for c in cell_type]),
        },
        index=[f"cell{i}" for i in range(n_cells)],
    )
    adata = ad.AnnData(X=rna.astype(np.float32), obs=obs)
    adata.var_names = [f"G{g:03d}" for g in range(N_GENES)]
    adata.obsm["protein"] = pd.DataFrame(adt.astype(np.float32), index=obs.index, columns=proteins)

    cell_by_protein = {
        "native": native,
        "ambient": ambient,
        "nonspecific": nonspecific,
        "N": parts[..., 0],
        "A": parts[..., 1],
        "B": parts[..., 2],
        "cell_composition": cell_composition,
    }
    if multiplier is not None:
        cell_by_protein["multiplier"] = multiplier
    if part_theta is not None:
        cell_by_protein["part_theta"] = part_theta
    truth = {key: pd.DataFrame(value, index=obs.index, columns=proteins) for key, value in cell_by_protein.items()}
    truth["h"] = pd.Series(h, index=obs.index)
    truth["adt_log_gain"] = pd.DataFrame(adt_log_gain, columns=proteins)
    truth["rna_log_gain"] = rna_log_gain
    truth["burden"] = pd.Series(burden, index=obs.index)
    truth["composition"] = pd.Series(composition, index=proteins)
    truth["donor_log2_effect"] = pd.DataFrame(donor_log2, index=donor_names, columns=proteins)
    truth["is_doublet"] = pd.Series(is_doublet, index=obs.index)
    truth["doublet_partner_type"] = pd.Series(partner_type, index=obs.index)
    truth["isotypes"] = layout["isotypes"]
    truth["absent_targets"] = [proteins[t] for t in layout["absent"]]
    truth["induced_targets"] = [proteins[t] for t in layout["induced"]]
    truth["graded_targets"] = [proteins[t] for t in layout["graded"]]
    truth["graded_cell_type"] = f"ct{GRADED_CELL_TYPE}"
    truth["allocation"] = allocation
    truth["donor_program_share"] = pd.Series(program_share, index=obs.index)
    truth["donor_levels"] = pd.DataFrame(
        {"condition": np.where(np.arange(n_donors) >= donors_per_condition, "stim", "ctrl"), "level": rna_level},
        index=pd.Index(donor_names, name="donor"),
    )
    truth["donor_program_genes"] = [adata.var_names[g] for g in RNA_PROGRAM_GENES]
    truth["donor_program_cell_type"] = f"ct{RNA_PROGRAM_CELL_TYPE}"
    truth["ambient_kappa"] = ambient_kappa
    truth["empty_droplet_spread"] = bool(ambient_spread and EMPTY_DROPLET_SPREAD)
    truth["doublet_rate"] = doublet_rate if doublets else 0.0
    truth["doublet_rate_realized"] = float(is_doublet.mean())

    # Unfiltered droplets over a whole transcriptome (N_TRANSCRIPTOME genes) plus ADT,
    # because scAR's cell-free cutoff scales with the number of features.
    empty_batch = np.arange(n_empty) % 2
    empty_tot = rng.poisson(rng.lognormal(np.log(8), 0.5, n_empty))
    scaled = compositions * gain
    scaled /= scaled.sum(axis=1, keepdims=True)
    empty_composition = scaled[empty_batch]
    if ambient_spread and EMPTY_DROPLET_SPREAD:
        empty_composition = np.stack([rng_spread.dirichlet(ambient_kappa * a) for a in empty_composition])
    empty_adt = np.stack([rng.multinomial(n, a) for n, a in zip(empty_tot, empty_composition, strict=True)])
    rna_comp = rng.dirichlet(np.full(N_TRANSCRIPTOME, 0.05))
    empty_rna_tot = rng.poisson(rng.lognormal(np.log(3), 0.6, n_empty))
    rows = np.repeat(np.arange(n_empty), empty_rna_tot)
    cols = rng.choice(N_TRANSCRIPTOME, size=rows.size, p=rna_comp)
    empty_rna = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_empty, N_TRANSCRIPTOME))
    cell_rna = sp.hstack([sp.csr_matrix(rna), sp.csr_matrix((n_cells, N_TRANSCRIPTOME - N_GENES))])
    raw = sp.vstack(
        [sp.hstack([cell_rna, sp.csr_matrix(adt)]), sp.hstack([empty_rna, sp.csr_matrix(empty_adt)])]
    ).tocsr()
    raw_barcodes = list(obs.index) + [f"empty{i}" for i in range(n_empty)]
    features = [f"TX{g:05d}" for g in range(N_TRANSCRIPTOME)] + proteins
    empties = {
        "raw_counts": raw,
        "raw_barcodes": raw_barcodes,
        "feature_names": features,
        "adt_features": proteins,
        "droplet_batch": np.concatenate([[f"well{b}" for b in batch], [f"well{b}" for b in empty_batch]]),
    }
    return adata, truth, empties


def ppc_summaries(
    adata,
    empties,
    protein_obsm_key: str = "protein",
    empty_total_window: tuple[float, float] | None = None,
) -> dict:
    """Summaries for the P3-73 realism gate; works on simulated or real inputs.

    Returns a dict with

    - ``"protein"``: one row per protein with ``log_mean`` (natural log of the mean
      count over cells), ``nb_dispersion`` (method of moments, ``(var - mean) /
      mean**2`` with the sample variance, floored at 0; NB variance is ``mean +
      nb_dispersion * mean**2``), ``nb_dispersion_raw`` (the same without the
      floor, negative when the counts are under-dispersed) and ``zero_fraction``.
      An all-zero protein gets ``-inf`` and ``NaN``. Both dispersions pool all
      cells, so a mixture of cell types adds to them.
    - ``"empty_depth"``: total ADT counts per empty droplet, summarised as ``n``,
      ``mean``, ``median``, ``q05`` and ``q95``.

    Empty droplets are the barcodes of ``empties`` that are not in
    ``adata.obs_names``. ``empty_total_window=(low, high)`` keeps those with
    ``low <= total counts over all features <= high``. Real raw matrices also hold
    filtered cells and often drop zero-count barcodes, so the gate needs one window
    applied to both the real and the simulated droplets. The default ``None`` keeps
    every non-cell barcode, including droplets with zero counts; the window for the
    gate is not chosen yet.
    """
    counts = adata.obsm[protein_obsm_key]
    y = np.asarray(counts, dtype=float)
    mean = y.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = (y.var(axis=0, ddof=1) - mean) / mean**2
        protein = pd.DataFrame(
            {
                "log_mean": np.log(mean),
                "nb_dispersion": np.maximum(dispersion, 0.0),
                "nb_dispersion_raw": dispersion,
                "zero_fraction": (y == 0).mean(axis=0),
            },
            index=pd.Index(counts.columns, name="protein"),
        )

    # Empty droplets: non-cell barcodes, optionally inside a total-count window.
    raw = empties["raw_counts"].tocsr()
    is_empty = ~pd.Index(empties["raw_barcodes"]).isin(adata.obs_names)
    if empty_total_window is not None:
        total = np.asarray(raw.sum(axis=1)).ravel()
        is_empty &= (total >= empty_total_window[0]) & (total <= empty_total_window[1])
    adt_cols = pd.Index(empties["feature_names"]).get_indexer(empties["adt_features"])
    if (adt_cols < 0).any():
        raise ValueError("adt_features missing from feature_names")
    depth = np.asarray(raw[is_empty][:, adt_cols].sum(axis=1)).ravel()
    empty_depth = pd.Series(
        {
            "n": depth.size,
            "mean": depth.mean(),
            "median": np.median(depth),
            "q05": np.quantile(depth, 0.05),
            "q95": np.quantile(depth, 0.95),
        }
    )
    return {"protein": protein, "empty_depth": empty_depth}
