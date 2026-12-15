"""Pytest configuration for the HDProVI test suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse


def pytest_addoption(parser):
    parser.addoption("--seed", action="store", default=0, help="Seed set before each test.")


def pytest_configure(config):
    config.addinivalue_line("markers", "optional: mark test as optional.")
    config.addinivalue_line("markers", "slow: mark test as slow.")
    config.addinivalue_line("markers", "package_default: run with the package's own protein_noise_model default.")


@pytest.fixture(autouse=True)
def set_seed(request):
    """Set the scvi-tools seed before every test, as the scvi-tools suite does."""
    from scvi import settings

    settings.seed = int(request.config.getoption("--seed"))


def _set_default_noise_model(value):
    from hdprovi import HDProVI

    init = HDProVI.__init__
    if sum(v in ("ambient_isotype", "totalvi") for v in init.__defaults__) != 1:
        raise RuntimeError("protein_noise_model must be the only positional default equal to 'ambient_isotype'.")
    init.__defaults__ = tuple(value if v in ("ambient_isotype", "totalvi") else v for v in init.__defaults__)


@pytest.fixture(scope="session", autouse=True)
def totalvi_noise_model_default():
    """Most tests fit a plain totalVI model, which needs no empty droplets (ADR-0016).

    The package default is ``"ambient_isotype"``. For the whole session ``protein_noise_model`` defaults to
    ``"totalvi"``, so module fixtures work too. Tests marked ``package_default`` get the real default back.
    """
    from hdprovi import HDProVI

    original = HDProVI.__init__.__defaults__
    _set_default_noise_model("totalvi")
    yield
    HDProVI.__init__.__defaults__ = original


@pytest.fixture(scope="session", autouse=True)
def load_on_cpu_by_default():
    """Tests fit on CPU, so a loaded model defaults to CPU too.

    ``HDProVI.load`` and ``HDProVI.load_query_data`` follow scvi's ``accelerator="auto"``; with a GPU
    visible a loaded model lands on CUDA and device-strict comparisons with the CPU fit fail.
    An explicit ``accelerator`` or ``device``, by keyword or position, is kept.
    """
    from hdprovi import HDProVI

    # Position of ``accelerator`` in (dir_path, adata, accelerator, ...); keyword-only in load_query_data.
    positions = {"load": 2, "load_query_data": None}
    originals = {name: HDProVI.__dict__[name] for name in positions}

    def on_cpu(name, original):
        def wrapper(cls, *args, **kwargs):
            position = positions[name]
            given = "accelerator" in kwargs or "device" in kwargs or (position is not None and len(args) > position)
            if not given:
                kwargs["accelerator"] = "cpu"
            return original.__func__(cls, *args, **kwargs)

        wrapper.__doc__ = original.__func__.__doc__
        return classmethod(wrapper)

    for name, original in originals.items():
        setattr(HDProVI, name, on_cpu(name, original))
    yield
    for name, original in originals.items():
        setattr(HDProVI, name, original)


@pytest.fixture(autouse=True)
def package_default_noise_model(request):
    from hdprovi import HDProVI

    if not request.node.get_closest_marker("package_default"):
        yield
        return
    swapped = HDProVI.__init__.__defaults__
    _set_default_noise_model("ambient_isotype")
    yield
    HDProVI.__init__.__defaults__ = swapped


def _build_multidonor_citeseq(seed: int = 42) -> dict[str, Any]:
    """Build a deterministic multi-donor CITE-seq cohort with lane-confounded ambient soup."""
    rng = np.random.default_rng(seed)
    n_samples = 8
    n_cells_per_sample = 60
    n_cells = n_samples * n_cells_per_sample
    n_genes = 60
    n_bio_proteins = 10
    isotype_names = ["IgG1_control", "IgG2a_control"]
    adt_features = [f"P_{i}" for i in range(n_bio_proteins)] + isotype_names
    n_proteins = len(adt_features)
    gene_names = [f"G_{i}" for i in range(n_genes)]
    cell_types = ["T_cell", "B_cell", "Monocyte"]
    cells_per_type = n_cells_per_sample // len(cell_types)

    sample_ids = [f"S_{s}" for s in range(n_samples)]
    sample_conditions = ["control"] * 4 + ["treated"] * 4
    sample_batches = ["B_0", "B_1", "B_0", "B_1", "B_0", "B_1", "B_0", "B_1"]
    sample_ages = np.linspace(25.0, 65.0, n_samples)

    # Cell-type baselines for RNA and native protein
    base_rna = rng.uniform(0.3, 1.5, size=(len(cell_types), n_genes))
    # Cognate RNA markers: G_10 (T_cell), G_11 (B_cell), G_12 (Monocyte)
    base_rna[0, 10] = 18.0
    base_rna[1, 11] = 18.0
    base_rna[2, 12] = 18.0
    # Cognate RNA for post-transcriptional target P_7: G_13 constant across conditions
    base_rna[:, 13] = 6.0

    base_prot = np.full((len(cell_types), n_proteins), 0.0, dtype=np.float64)
    # Biological background-only or low native baselines
    base_prot[:, :n_bio_proteins] = 1.0
    # Cell-type protein markers: P_4 (T_cell), P_5 (B_cell), P_6 (Monocyte) — zero native off-lineage
    base_prot[:, 4:7] = 0.0
    base_prot[0, 4] = 80.0
    base_prot[1, 5] = 80.0
    base_prot[2, 6] = 80.0
    # Treated-induced native targets in T_cell: P_0, P_1 (with RNA G_0..G_4) and P_7 (protein-only)
    base_prot[0, 0] = 12.0
    base_prot[0, 1] = 12.0
    base_prot[0, 7] = 12.0

    # Ambient rates per sample (lane-confounded 4x ambient on P_2, P_3 in treated samples)
    base_ambient = np.array(
        [1.5, 1.5, 2.0, 2.0, 1.2, 1.2, 1.2, 1.0, 1.0, 1.0, 1.2, 1.2],
        dtype=np.float64,
    )
    true_ambient_rates = np.zeros((n_samples, n_proteins), dtype=np.float64)
    for s in range(n_samples):
        rates = base_ambient * rng.uniform(0.85, 1.15, size=n_proteins)
        if sample_conditions[s] == "treated":
            rates[2] *= 4.0
            rates[3] *= 4.0
        true_ambient_rates[s] = rates

    rna_counts = np.zeros((n_cells, n_genes), dtype=np.int64)
    prot_counts = np.zeros((n_cells, n_proteins), dtype=np.int64)
    native_truth = np.zeros((n_cells, n_proteins), dtype=np.float64)
    ambient_truth = np.zeros((n_cells, n_proteins), dtype=np.float64)
    nonspecific_truth = np.zeros((n_cells, n_proteins), dtype=np.float64)

    obs_rows: list[dict[str, Any]] = []
    obs_names: list[str] = []
    lanes: dict[str, dict[str, Any]] = {}
    all_feature_names = gene_names + adt_features

    # Donor-level random effects (sigma = 0.25)
    donor_rna_re = rng.normal(0.0, 0.25, size=(n_samples, n_genes))
    donor_prot_re = rng.normal(0.0, 0.25, size=(n_samples, n_proteins))
    donor_prot_re[:, n_bio_proteins:] = 0.0

    row_idx = 0
    for s in range(n_samples):
        sid = sample_ids[s]
        cond = sample_conditions[s]
        batch = sample_batches[s]
        age = float(sample_ages[s])
        is_treated = cond == "treated"
        cell_start = row_idx
        sample_cell_barcodes: list[str] = []

        for ct_idx, ct_name in enumerate(cell_types):
            for c in range(cells_per_type):
                bc = f"{sid}_{ct_name}_{c}"
                obs_names.append(bc)
                sample_cell_barcodes.append(bc)
                obs_rows.append(
                    {
                        "sample": sid,
                        "donor": sid,
                        "condition": cond,
                        "batch": batch,
                        "cell_type": ct_name,
                        "age": age,
                    }
                )

                rna_mu = base_rna[ct_idx] * np.exp(donor_rna_re[s])
                if ct_name == "T_cell" and is_treated:
                    rna_mu = rna_mu.copy()
                    rna_mu[0:5] *= 4.0  # +2.0 log2FC
                rna_counts[row_idx] = rng.poisson(rna_mu)

                # Native protein signal (zero for isotypes)
                nat_mu = base_prot[ct_idx] * np.exp(donor_prot_re[s])
                nat_mu[n_bio_proteins:] = 0.0
                if ct_name == "T_cell" and is_treated:
                    nat_mu = nat_mu.copy()
                    nat_mu[0:2] *= 4.0  # +2.0 log2FC (concordant with RNA program)
                    nat_mu[7] *= 4.0  # +2.0 log2FC (post-transcriptional; G_13 unchanged)
                # Cell-level ambient burden + sticky nonspecific binding
                burden = float(rng.lognormal(0.0, 0.2))
                sticky = float(rng.lognormal(0.0, 0.4))
                amb_mu = burden * true_ambient_rates[s]
                nsp_mu = sticky * np.array([0.8] * n_bio_proteins + [3.0, 3.0], dtype=np.float64)

                native_truth[row_idx] = nat_mu
                ambient_truth[row_idx] = amb_mu
                nonspecific_truth[row_idx] = nsp_mu
                prot_counts[row_idx] = rng.poisson(nat_mu + amb_mu + nsp_mu)
                row_idx += 1

        # Build per-lane raw matrix: 60 called cells + 200 empty droplets
        n_empty = 200
        empty_rna = rng.poisson(0.05, size=(n_empty, n_genes))
        empty_adt = rng.poisson(true_ambient_rates[s], size=(n_empty, n_proteins))
        # Ensure every empty droplet has at least 2 total counts so scAR/UMI filters retain them
        low_mask = (empty_rna.sum(axis=1) + empty_adt.sum(axis=1)) < 2
        if low_mask.any():
            empty_adt[low_mask, 0] += 2
        empty_barcodes = np.array([f"{sid}_empty_{i}" for i in range(n_empty)], dtype=object)
        cell_block = np.hstack([rna_counts[cell_start:row_idx], prot_counts[cell_start:row_idx]])
        empty_block = np.hstack([empty_rna, empty_adt])
        raw_x = sparse.csr_matrix(np.vstack([cell_block, empty_block]).astype(np.float32))
        raw_barcodes = np.concatenate([np.array(sample_cell_barcodes, dtype=object), empty_barcodes])
        lanes[sid] = {
            "raw_X": raw_x,
            "raw_barcodes": raw_barcodes,
            "cell_barcodes": np.array(sample_cell_barcodes, dtype=object),
            "feature_names": all_feature_names,
            "true_ambient_rates": true_ambient_rates[s].copy(),
        }

    obs_df = pd.DataFrame(obs_rows, index=obs_names)
    for col in ("sample", "donor", "condition", "batch", "cell_type"):
        obs_df[col] = obs_df[col].astype("category")

    adata = AnnData(
        X=rna_counts.astype(np.float32),
        obs=obs_df,
        var=pd.DataFrame(index=gene_names),
    )
    adata.layers["counts"] = rna_counts.astype(np.float32).copy()
    adata.obsm["protein"] = pd.DataFrame(
        prot_counts.astype(np.float32),
        index=obs_names,
        columns=adt_features,
    )

    return {
        "adata": adata,
        "lanes": lanes,
        "isotype_names": isotype_names,
        "adt_features": adt_features,
        "gene_names": gene_names,
        "truth": {
            "de_genes_t_cell": [f"G_{i}" for i in range(5)],
            "de_proteins_t_cell": ["P_0", "P_1", "P_7"],
            "post_transcriptional_pair": ("P_7", "G_13"),
            "ambient_confounded_proteins": ["P_2", "P_3"],
            "marker_pairs": {"P_4": "G_10", "P_5": "G_11", "P_6": "G_12"},
            "native": native_truth,
            "ambient": ambient_truth,
            "nonspecific": nonspecific_truth,
            "true_ambient_rates": pd.DataFrame(true_ambient_rates, index=sample_ids, columns=adt_features),
        },
    }


def _build_mixed_panel_mudata(seed: int = 123) -> dict[str, Any]:
    """Build a 3-cohort mixed-panel MuData fixture (full, partial no-isotype, RNA-only)."""
    mudata = pytest.importorskip("mudata")
    base = _build_multidonor_citeseq(seed=seed)
    adata = base["adata"]
    adt_features: list[str] = base["adt_features"]
    isotype_names: list[str] = base["isotype_names"]

    # Map 6 samples into 3 cohorts: A (S_0, S_1), B (S_2, S_3), C (S_4, S_5)
    keep_samples = ["S_0", "S_1", "S_2", "S_3", "S_4", "S_5"]
    sub = adata[adata.obs["sample"].isin(keep_samples)].copy()
    sub.obs["sample"] = sub.obs["sample"].cat.remove_unused_categories()
    cohort_map = {
        "S_0": "cohort_A",
        "S_1": "cohort_A",
        "S_2": "cohort_B",
        "S_3": "cohort_B",
        "S_4": "cohort_C",
        "S_5": "cohort_C",
    }
    sub.obs["cohort"] = sub.obs["sample"].astype(str).map(cohort_map).astype("category")

    prot_df = sub.obsm["protein"].copy()
    heldout_true_prot = prot_df.copy()
    cohort_b_measured = [f"P_{i}" for i in range(6)]
    cohort_b_unmeasured = [p for p in adt_features if p not in cohort_b_measured]
    is_b = sub.obs["cohort"].astype(str).to_numpy() == "cohort_B"
    is_c = sub.obs["cohort"].astype(str).to_numpy() == "cohort_C"
    prot_df.loc[is_b, cohort_b_unmeasured] = 0.0
    prot_df.loc[is_c, :] = 0.0

    rna_adata = AnnData(
        X=sub.X.copy(),
        obs=sub.obs.copy(),
        var=sub.var.copy(),
    )
    rna_adata.layers["counts"] = sub.layers["counts"].copy()

    prot_var = pd.DataFrame(
        {"is_isotype": [p in isotype_names for p in adt_features]},
        index=adt_features,
    )
    prot_adata = AnnData(
        X=prot_df.to_numpy(dtype=np.float32),
        obs=sub.obs.copy(),
        var=prot_var,
    )
    prot_adata.layers["counts"] = prot_df.to_numpy(dtype=np.float32).copy()

    mdata = mudata.MuData({"rna": rna_adata, "prot": prot_adata})
    measured_by_sample = {
        "S_0": list(adt_features),
        "S_1": list(adt_features),
        "S_2": list(cohort_b_measured),
        "S_3": list(cohort_b_measured),
        "S_4": [],
        "S_5": [],
    }
    return {
        "mdata": mdata,
        "lanes": {sid: base["lanes"][sid] for sid in keep_samples},
        "measured_by_sample": measured_by_sample,
        "heldout_true_protein": heldout_true_prot,
        "isotype_names": isotype_names,
        "adt_features": adt_features,
    }


@pytest.fixture
def synthetic_multidonor_citeseq() -> dict[str, Any]:
    """Deterministic 8-donor CITE-seq cohort with lane-confounded ambient soup."""
    return _build_multidonor_citeseq(seed=42)


@pytest.fixture
def synthetic_mixed_panel_mudata() -> dict[str, Any]:
    """Deterministic 3-cohort mixed-panel MuData fixture (full, partial, RNA-only)."""
    return _build_mixed_panel_mudata(seed=123)


@pytest.fixture
def synthetic_paired_longitudinal_obs() -> pd.DataFrame:
    """16 donors x 2 timepoints (d0, d28) metadata table for design/DA/PERMANOVA tests."""
    rows: list[dict[str, Any]] = []
    for d in range(16):
        donor = f"D_{d:02d}"
        arm = "responder" if d < 8 else "non_responder"
        for tp in ("d0", "d28"):
            sample = f"{donor}_{tp}"
            batch_balanced = f"L_{(d + (1 if tp == 'd28' else 0)) % 2}"
            batch_aliased = "L_0" if tp == "d0" else "L_1"
            # Mixed covariate: constant in first 8 donors, varies in last 8 donors
            mixed = "A" if d < 8 else ("A" if tp == "d0" else "B")
            for cell_i in range(10):
                rows.append(
                    {
                        "cell_id": f"{sample}_c{cell_i}",
                        "sample": sample,
                        "donor": donor,
                        "arm": arm,
                        "timepoint": tp,
                        "batch_balanced": batch_balanced,
                        "batch_aliased": batch_aliased,
                        "mixed_cov": mixed,
                    }
                )
    return pd.DataFrame(rows).set_index("cell_id")
