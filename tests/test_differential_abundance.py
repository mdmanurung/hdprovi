"""Phase 5 tests for donor-blocked, paired longitudinal, and stratified differential abundance."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from hdprovi import HDProVI
from hdprovi.model._cohort import differential_abundance_test
from hdprovi.model._cohort_v2 import generate_design_permutations


def test_generate_design_permutations_all_designs_and_mixed_refusal(synthetic_paired_longitudinal_obs):
    """Unified permutation engine handles unblocked, stratified, between-donor, paired, and refuses mixed."""
    obs = synthetic_paired_longitudinal_obs
    sample_info = obs.drop_duplicates(subset="sample").reset_index(drop=True)

    # 1. Exact unblocked 4 vs 4 -> comb(8, 4) = 70
    lbl8 = np.array(["A"] * 4 + ["B"] * 4)
    perms, exact, design = generate_design_permutations(lbl8, max_exact=1000)
    assert design == "unblocked"
    assert exact is True
    assert len(perms) == math.comb(8, 4)

    # 2. Between-donor block permutations on 16 donors x 2 timepoints (32 samples)
    arm_labels = sample_info["arm"].to_numpy()
    donors = sample_info["donor"].to_numpy()
    perms_blk, exact_blk, design_blk = generate_design_permutations(
        arm_labels, donor_ids=donors, max_exact=100, n_permutations=200, rng=np.random.default_rng(0)
    )
    assert design_blk == "between_donor"
    assert exact_blk is False
    assert len(perms_blk) == 200
    # Every permutation keeps both samples of every donor on the same label
    for p in perms_blk[:20]:
        for d in np.unique(donors):
            assert len(set(p[donors == d].tolist())) == 1

    # 3. Within-donor paired permutations on 8 donors -> exact 2^8 = 256
    sub8 = sample_info[sample_info["donor"].isin([f"D_{i:02d}" for i in range(8)])]
    perms_pair, exact_pair, design_pair = generate_design_permutations(
        sub8["timepoint"].to_numpy(),
        donor_ids=sub8["donor"].to_numpy(),
        max_exact=1000,
    )
    assert design_pair == "within_donor_paired"
    assert exact_pair is True
    assert len(perms_pair) == 2**8
    for p in perms_pair[:20]:
        for d in sub8["donor"].unique():
            assert set(p[sub8["donor"].to_numpy() == d].tolist()) == {"d0", "d28"}

    # 4. Stratified permutations preserve within-stratum counts
    strata = np.array(["S0"] * 4 + ["S1"] * 4)
    lbl_s = np.array(["A", "A", "B", "B", "A", "B", "B", "B"])
    perms_st, _, design_st = generate_design_permutations(
        lbl_s, strata=strata, n_permutations=50, rng=np.random.default_rng(1)
    )
    assert design_st == "stratified"
    for p in perms_st:
        assert int((p[:4] == "A").sum()) == 2
        assert int((p[4:] == "A").sum()) == 1

    # 5. Mixed design refuses cleanly
    with pytest.raises(ValueError, match="Mixed"):
        generate_design_permutations(sample_info["mixed_cov"].to_numpy(), donor_ids=donors)


class _StubLatentModel:
    """Minimal deterministic stub exposing get_latent_representation for fast DA calibration tests."""

    def __init__(self, adata: AnnData, u: np.ndarray, sample_key: str = "sample"):
        self.adata = adata
        self._u = np.asarray(u, dtype=np.float32)
        self.sample_key = sample_key
        self.sample_order = list(pd.unique(adata.obs[sample_key]))

    def _check_if_trained(self, warn: bool = False):
        return None

    def _validate_anndata(self, adata):
        return self.adata if adata is None else adata

    def _get_obs_df(self, adata):
        return (self.adata if adata is None else adata).obs

    def get_latent_representation(self, adata=None, give_mean=True, give_z=False, batch_size=128):
        return self._u


def test_donor_blocked_and_paired_da_test_on_longitudinal_cohort():
    """Paired within-donor DA beats unpaired on a planted within-donor shift and blocks donor-level null."""
    rng = np.random.default_rng(2026)
    n_donors = 16
    cells_per_sample = 40
    rows = []
    us = []

    # Donor-specific baseline T_cell abundance varies strongly (0.20..0.75), while d28 adds a
    # consistent +0.18 T_cell shift within every donor.
    donor_base_t = rng.uniform(0.20, 0.70, size=n_donors)
    for d in range(n_donors):
        donor = f"D_{d:02d}"
        arm = "responder" if d < 8 else "non_responder"
        for tp in ("d0", "d28"):
            sample = f"{donor}_{tp}"
            p_t = float(np.clip(donor_base_t[d] + (0.18 if tp == "d28" else 0.0), 0.05, 0.95))
            n_t = int(round(cells_per_sample * p_t))
            n_b = cells_per_sample - n_t
            mixed = "A" if d < 8 else ("A" if tp == "d0" else "B")
            for ct, n_c, center in (("T_cell", n_t, np.array([3.0, 0.0])), ("B_cell", n_b, np.array([-3.0, 0.0]))):
                for _ in range(n_c):
                    rows.append(
                        {
                            "sample": sample,
                            "donor": donor,
                            "arm": arm,
                            "timepoint": tp,
                            "cell_type": ct,
                            "mixed_cov": mixed,
                        }
                    )
                    us.append(center + rng.normal(0.0, 0.4, size=2))

    obs = pd.DataFrame(rows)
    adata = AnnData(X=np.zeros((len(obs), 2), dtype=np.float32), obs=obs)
    stub = _StubLatentModel(adata, np.vstack(us))
    sample_order = list(pd.unique(obs["sample"]))

    # 1. Within-donor paired longitudinal test on timepoint
    res_paired = differential_abundance_test(
        stub,
        adata=adata,
        sample_key="sample",
        sample_cov_key="timepoint",
        groupby="cell_type",
        validated_sample_order=sample_order,
        density_estimator="knn",
        knn_k=25,
        donor_key="donor",
        min_samples_per_group=8,
        max_exact=1000,
        n_permutations=999,
        random_state=0,
    )
    assert res_paired["design"].iloc[0] == "within_donor_paired"
    assert res_paired["n_donors"].iloc[0] == 16
    assert "donor_log_ratios" in res_paired.attrs
    assert res_paired.attrs["donor_log_ratios"].shape == (16, 2)
    assert res_paired.loc["T_cell", "pvalue"] < 0.01

    # Compare against unpaired test ignoring donor pairing -> paired p-value is strictly smaller or equal
    res_unpaired = differential_abundance_test(
        stub,
        adata=adata,
        sample_key="sample",
        sample_cov_key="timepoint",
        groupby="cell_type",
        validated_sample_order=sample_order,
        density_estimator="knn",
        knn_k=25,
        donor_key=None,
        min_samples_per_group=8,
        max_exact=1000,
        n_permutations=999,
        random_state=0,
    )
    assert res_paired.loc["T_cell", "pvalue"] <= res_unpaired.loc["T_cell", "pvalue"]

    # 2. Between-donor block test on null arm (no true arm effect)
    res_between = differential_abundance_test(
        stub,
        adata=adata,
        sample_key="sample",
        sample_cov_key="arm",
        groupby="cell_type",
        validated_sample_order=sample_order,
        density_estimator="knn",
        knn_k=25,
        donor_key="donor",
        min_samples_per_group=8,
        max_exact=1000,
        n_permutations=499,
        random_state=0,
    )
    assert res_between["design"].iloc[0] == "between_donor"
    assert res_between["n_donors"].iloc[0] == 16
    assert res_between.loc["T_cell", "pvalue"] > 0.05

    # 3. Mixed covariate refused cleanly
    with pytest.raises(ValueError, match="Mixed"):
        differential_abundance_test(
            stub,
            adata=adata,
            sample_key="sample",
            sample_cov_key="mixed_cov",
            groupby="cell_type",
            validated_sample_order=sample_order,
            density_estimator="knn",
            knn_k=25,
            donor_key="donor",
            min_samples_per_group=4,
        )


def test_da_max_components_per_sample_guard_is_deterministic(synthetic_multidonor_citeseq):
    """max_components_per_sample deterministic subsampling guard runs cleanly on HDProVI."""
    adata = synthetic_multidonor_citeseq["adata"].copy()
    HDProVI.setup_anndata(
        adata,
        layer="counts",
        protein_expression_obsm_key="protein",
        sample_key="sample",
        batch_key="batch",
    )
    model = HDProVI(adata, sample_key="sample", protein_noise_model="totalvi", n_latent=6, n_latent_u=4)
    model.train(max_epochs=2, accelerator="cpu", batch_size=64)

    with pytest.warns(UserWarning, match="descriptive, non-inferential"):
        da1 = model.differential_abundance(adata, max_components_per_sample=15)
    with pytest.warns(UserWarning, match="descriptive, non-inferential"):
        da2 = model.differential_abundance(adata, max_components_per_sample=15)

    np.testing.assert_allclose(da1["log_probs"].values, da2["log_probs"].values, rtol=0.0, atol=1e-6)
    assert np.isfinite(da1["log_probs"].values).all()


def test_audit_regressions_paired_da_unequal_counts_mudata_and_contracts(synthetic_mixed_panel_mudata):
    """Regressions for Batch 3 DA/contract audit findings: paired unequal counts, MuData DA/check_design, asymmetric batch aliasing."""
    from hdprovi import check_design
    from hdprovi.model._cohort import differential_abundance_test

    # 1. Paired longitudinal DA null with strongly unequal cell counts (60 vs 180) does NOT produce false positives
    rng = np.random.default_rng(123)
    obs_rows = []
    u_blocks = []
    sample_order = []
    for d in range(12):
        for tp, n_cells in (("pre", 60), ("post", 180)):
            sid = f"D{d}_{tp}"
            sample_order.append(sid)
            # Identical 50/50 cell-type proportions across pre and post!
            cts = ["T_cell"] * (n_cells // 2) + ["B_cell"] * (n_cells - n_cells // 2)
            for ct in cts:
                center = np.array([3.0, 0.0, 0.0, 0.0]) if ct == "T_cell" else np.array([-3.0, 0.0, 0.0, 0.0])
                u_blocks.append(center + rng.normal(0.0, 0.5, size=4))
                obs_rows.append({"sample": sid, "donor": f"D{d}", "timepoint": tp, "cell_type": ct})
    u_lat = np.vstack(u_blocks).astype(np.float32)
    obs_df = pd.DataFrame(obs_rows)
    ad_null = AnnData(X=np.zeros((len(obs_df), 2), dtype=np.float32), obs=obs_df)
    ad_null.obs["sample"] = pd.Categorical(ad_null.obs["sample"], categories=sample_order)

    class _StubModel:
        def __init__(self, u):
            self._u = u

        def _validate_anndata(self, adata):
            return adata

        def _get_obs_df(self, adata):
            return adata.obs

        def get_latent_representation(self, adata=None, give_z=False, **kwargs):
            return self._u

    res_null = differential_abundance_test(
        _StubModel(u_lat),
        adata=ad_null,
        sample_key="sample",
        sample_cov_key="timepoint",
        groupby="cell_type",
        validated_sample_order=sample_order,
        density_estimator="knn",
        knn_k=20,
        donor_key="donor",
        min_samples_per_group=8,
        max_exact=500,
        n_permutations=499,
        random_state=0,
    )
    assert res_null["design"].iloc[0] == "within_donor_paired"
    assert abs(float(res_null.loc["T_cell", "statistic"])) < 0.25
    assert float(res_null.loc["T_cell", "pvalue"]) > 0.05

    # 2. Asymmetric batch aliasing detected by check_design (3 batches: b0->ctrl, b1->ctrl, b2->trt)
    obs_asym = pd.DataFrame(
        {
            "sample": ["s0", "s1", "s2", "s3"],
            "batch": ["b0", "b1", "b2", "b2"],
            "condition": ["ctrl", "ctrl", "trt", "trt"],
        }
    )
    report_asym = check_design(obs_asym, sample_key="sample", covariate_keys=["condition"], batch_key="batch")
    assert bool(report_asym["batch_aliased"].iloc[0]) is True

    # 3. check_design & HDProVI.differential_abundance work natively on MuData
    mdata = synthetic_mixed_panel_mudata["mdata"]
    md_design = check_design(mdata, sample_key="sample", covariate_keys=["condition"], batch_key="batch")
    assert int(md_design["n_samples"].iloc[0]) == len(synthetic_mixed_panel_mudata["measured_by_sample"])
    HDProVI.setup_mudata(
        mdata,
        rna_layer="counts",
        protein_layer="counts",
        sample_key="sample",
        batch_key="batch",
        modalities={"rna_layer": "rna", "protein_layer": "prot", "sample_key": "rna", "batch_key": "rna"},
    )
    m_model = HDProVI(mdata, sample_key="sample", protein_noise_model="totalvi", n_latent=4, n_latent_u=4)
    m_model.train(max_epochs=2, accelerator="cpu", batch_size=64)
    with pytest.raises(ValueError, match="max_components_per_sample"):
        m_model.differential_abundance(mdata, max_components_per_sample=0)
    with pytest.warns(UserWarning, match="descriptive, non-inferential"):
        da_md = m_model.differential_abundance(mdata, max_components_per_sample=10)
    assert np.isfinite(da_md["log_probs"].values).all()
