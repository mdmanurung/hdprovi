"""GloScope-style sample divergence and sample embedding (hdprovi._gloscope)."""

from __future__ import annotations

import numpy as np
import pytest

from hdprovi import HDProVI
from hdprovi.model._cohort import _gmm, classical_mds, sample_divergence
from tests._simulate_adt import simulate_citeseq


def _two_gaussians(shift, n=3000, seed=0, m=None, scale=1.0):
    """Cells of two samples: n from N(0, I) and m from N(shift, scale^2 I), in 2-D."""
    rng = np.random.default_rng(seed)
    m = n if m is None else m
    x = np.vstack([rng.normal(size=(n, 2)), rng.normal(size=(m, 2)) * scale + np.asarray(shift)])
    return x, np.array(["a"] * n + ["b"] * m)


def test_gmm_kl_matches_closed_form():
    # KL(N(0,I)||N(mu,I)) = |mu|^2 / 2 per direction, so the symmetric sum is |mu|^2 = 1.
    x, ids = _two_gaussians([1.0, 0.0])
    d, samples = sample_divergence(x, ids, density_estimator="gmm", num_components=(1,), n_draws=20000, random_state=0)
    assert samples == ["a", "b"]
    assert d[0, 1] == pytest.approx(1.0, abs=0.1)
    assert d[0, 1] == d[1, 0]
    assert np.all(np.diag(d) == 0)


def test_knn_kl_matches_closed_form():
    x, ids = _two_gaussians([1.0, 0.0])
    d, _ = sample_divergence(x, ids, density_estimator="knn", k=10)
    assert d[0, 1] == pytest.approx(1.0, abs=0.2)


def test_gmm_kl_sums_both_directions():
    # N(0, I) vs N(0, 4I) in 2-D: KL = 0.5 (0.5 - 2 + ln 16) = 0.636 one way and
    # 0.5 (8 - 2 - ln 16) = 1.614 the other; the symmetric sum is 2.250.
    x, ids = _two_gaussians([0.0, 0.0], scale=2.0)
    d, _ = sample_divergence(x, ids, density_estimator="gmm", num_components=(1,), n_draws=20000, random_state=0)
    assert d[0, 1] == pytest.approx(2.25, abs=0.15)


def test_knn_kl_unequal_sizes():
    # The log(m / n) terms cancel in the symmetric sum, so unequal sizes leave the target
    # unchanged: about 0 for one distribution and |mu|^2 = 1 for a unit shift.
    same, ids = _two_gaussians([0.0, 0.0], n=500, m=3000)
    shifted, _ = _two_gaussians([1.0, 0.0], n=500, m=3000)
    assert sample_divergence(same, ids, density_estimator="knn", k=10)[0][0, 1] == pytest.approx(0.0, abs=0.15)
    assert sample_divergence(shifted, ids, density_estimator="knn", k=10)[0][0, 1] == pytest.approx(1.0, abs=0.25)


def test_gmm_bic_picks_true_component_count_and_caps_at_n_minus_1():
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    x = np.vstack([rng.normal(size=(300, 2)) + c for c in centres])
    assert _gmm(x, (1, 3), random_state=0).n_components == 3
    assert _gmm(x[:4], (5, 10), random_state=0).n_components == 3


@pytest.mark.parametrize("density_estimator", ["gmm", "knn"])
def test_js_bounds(density_estimator):
    # JS is near 0 for one distribution and near log 2 for disjoint ones.
    kwargs = {"num_components": (1,), "random_state": 0} if density_estimator == "gmm" else {"k": 10}
    same, ids = _two_gaussians([0.0, 0.0])
    apart, _ = _two_gaussians([30.0, 0.0])
    assert sample_divergence(same, ids, density_estimator=density_estimator, dist_metric="JS", **kwargs)[0][
        0, 1
    ] == pytest.approx(0, abs=0.05)
    assert sample_divergence(apart, ids, density_estimator=density_estimator, dist_metric="JS", **kwargs)[0][
        0, 1
    ] == pytest.approx(np.log(2), abs=0.05)


def test_gmm_seed_reproducible():
    x, ids = _two_gaussians([1.0, 0.5], n=600)
    first = sample_divergence(x, ids, density_estimator="gmm", num_components=(1, 2), n_draws=2000, random_state=3)[0]
    second = sample_divergence(x, ids, density_estimator="gmm", num_components=(1, 2), n_draws=2000, random_state=3)[0]
    np.testing.assert_array_equal(first, second)


def test_knn_small_sample_is_nan():
    x, ids = _two_gaussians([1.0, 0.0], n=600)
    x, ids = np.vstack([x, np.zeros((5, 2))]), np.concatenate([ids, ["c"] * 5])
    with pytest.warns(UserWarning, match="NaN divergences"):
        d, samples = sample_divergence(x, ids, density_estimator="knn", k=10)
    c = samples.index("c")
    assert np.isnan(d[c]).all() and np.isnan(d[:, c]).all()
    assert np.isfinite(d[0, 1])


def test_classical_mds_recovers_euclidean_configuration():
    points = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
    dist = np.linalg.norm(points[:, None] - points[None], axis=-1)
    coords, eigval, _ = classical_mds(dist, 2)
    np.testing.assert_allclose(np.linalg.norm(coords[:, None] - coords[None], axis=-1), dist, atol=1e-8)
    assert np.all(eigval > 0)


def test_classical_mds_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        classical_mds(np.array([[0.0, np.nan], [np.nan, 0.0]]))


def test_model_sample_divergence_and_embedding():
    adata, _, _ = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=50)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(adata, sample_key="donor", n_latent=4)
    model.train(max_epochs=1, accelerator="cpu")
    with pytest.warns(UserWarning, match="fewer than 500 cells"):
        div = model.get_sample_divergence(k=5)
    samples = list(model.sample_order)
    assert list(div["sample_x"].values) == samples
    np.testing.assert_allclose(div.values, div.values.T)
    assert np.all(np.diag(div.values) == 0)
    assert np.all(div.values[~np.eye(len(samples), dtype=bool)] > -1)

    emb = model.get_sample_embedding(div, n_components=2)
    assert list(emb.index) == samples
    assert emb.shape[0] == len(samples)
    with pytest.raises(ValueError, match="not both"):
        model.get_sample_embedding(div, k=5)

    # A selection that leaves out one donor drops that donor from the output.
    first = samples[0]
    mask = adata.obs["donor"].to_numpy() != first
    keep = np.flatnonzero(mask)
    with pytest.warns(UserWarning):
        sub = model.get_sample_divergence(indices=keep, k=5, random_state=0)
    assert first not in list(sub["sample_x"].values)
    assert np.isfinite(sub.values).all()

    # Request order and repeats do not change the result: each sample is a set of cells.
    shuffled = np.concatenate([np.random.default_rng(1).permutation(keep), keep[:10]])
    with pytest.warns(UserWarning):
        again = model.get_sample_divergence(indices=shuffled, k=5, random_state=0)
    np.testing.assert_allclose(again.values, sub.values)
    with pytest.warns(UserWarning):
        masked = model.get_sample_divergence(indices=mask, k=5, random_state=0)
    np.testing.assert_allclose(masked.values, sub.values)


def _three_samples(seed=1, n=300):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) + 0.5, rng.normal(size=(n, 2)) * 1.5])
    return x, np.repeat(["a", "b", "c"], n)


@pytest.mark.parametrize("metric", ["KL", "JS"])
def test_gmm_draws_fresh_points_per_pair_and_direction(monkeypatch, metric):
    # Two draws (one per direction) for each of the 3 pairs; no draw is reused between pairs.
    from hdprovi.model import _cohort as _gloscope

    real = _gloscope._sample_gmm
    draws = []

    def counting(model, r, rng):
        out = real(model, r, rng)
        draws.append(out)
        return out

    monkeypatch.setattr(_gloscope, "_sample_gmm", counting)
    x, ids = _three_samples()
    sample_divergence(
        x, ids, dist_metric=metric, density_estimator="gmm", num_components=(1,), n_draws=50, random_state=0
    )
    assert len(draws) == 6
    assert not any(np.array_equal(draws[i], draws[j]) for i in range(6) for j in range(i))


def test_gmm_reproducible_and_invariant_to_sample_order():
    x, ids = _three_samples()
    kw = {"density_estimator": "gmm", "num_components": (1, 2), "n_draws": 500, "random_state": 7}
    d1, s1 = sample_divergence(x, ids, samples=["a", "b", "c"], **kw)
    d2, s2 = sample_divergence(x, ids, samples=["c", "a", "b"], **kw)
    np.testing.assert_array_equal(d1, sample_divergence(x, ids, samples=["a", "b", "c"], **kw)[0])
    perm = [s1.index(s) for s in s2]
    np.testing.assert_array_equal(d1[np.ix_(perm, perm)], d2)


@pytest.mark.parametrize("metric", ["KL", "JS"])
def test_gmm_identical_distributions_give_zero(metric):
    x, ids = _two_gaussians([0.0, 0.0], n=2000)
    d, _ = sample_divergence(
        x, ids, dist_metric=metric, density_estimator="gmm", num_components=(1,), n_draws=10000, random_state=0
    )
    assert d[0, 1] == pytest.approx(0.0, abs=0.02)


def test_gmm_kl_matches_closed_form_1d():
    # N(0, 1) vs N(1, 2^2): KL(p||q) = ln 2 + (1 + 1) / 8 - 1/2; KL(q||p) = -ln 2 + (4 + 1) / 2 - 1/2.
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=4000), rng.normal(size=4000) * 2 + 1]).reshape(-1, 1)
    ids = np.repeat(["a", "b"], 4000)
    d, _ = sample_divergence(x, ids, density_estimator="gmm", num_components=(1,), n_draws=10000, random_state=0)
    expected = np.log(2) + 2 / 8 - 0.5 + (-np.log(2) + 5 / 2 - 0.5)
    assert d[0, 1] == pytest.approx(expected, rel=0.06)


def test_knn_output_unchanged():
    # Values from the code before per-pair GMM draws; the k-NN path must stay byte-identical.
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(size=(80, 3)), rng.normal(size=(70, 3)) + 0.5, rng.normal(size=(60, 3)) * 1.5])
    ids = np.array(["a"] * 80 + ["b"] * 70 + ["c"] * 60)
    kl = sample_divergence(x, ids, density_estimator="knn", dist_metric="KL", k=5)[0][np.triu_indices(3, 1)]
    js = sample_divergence(x, ids, density_estimator="knn", dist_metric="JS", k=5)[0][np.triu_indices(3, 1)]
    assert kl.tolist() == [0.8568844875415633, 0.7633190900994535, 0.5810372267817885]
    assert js.tolist() == [0.15727561603897433, 0.1490265491408627, 0.12496325529913326]


def test_gmm_draw_counts_follow_hard_classification():
    from hdprovi.model._cohort import _sample_gmm

    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(size=(300, 2)), rng.normal(size=(100, 2)) + 20])
    model = _gmm(x, (2,), random_state=0)
    np.testing.assert_allclose(model.hard_weights_, np.bincount(model.predict(x), minlength=2) / 400)
    assert sorted(model.hard_weights_) == [0.25, 0.75]
    # Counts follow hard_weights_, not weights_: all mass on one component puts every draw there.
    model.hard_weights_ = np.array([1.0, 0.0])
    draws = _sample_gmm(model, 200, np.random.default_rng(1))
    assert draws.shape == (200, 2)
    assert np.linalg.norm(draws - model.means_[0], axis=1).max() < 8


# --- gmm_model ---------------------------------------------------------------------------------------------------


def test_gmm_full_output_unchanged_at_pr26_head():
    # Values from PR #26 head (fix/gloscope-gmm-per-pair-draws); gmm_model="full" must match PR #26 (this differs from main).
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(size=(300, 3)), rng.normal(size=(300, 3)) + 0.5, rng.normal(size=(300, 3)) * 1.5])
    ids = np.repeat(["a", "b", "c"], 300)
    kw = {"density_estimator": "gmm", "num_components": (1, 2), "n_draws": 500, "random_state": 7}
    for extra in ({}, {"gmm_model": "full"}):
        kl = sample_divergence(x, ids, dist_metric="KL", **kw, **extra)[0][np.triu_indices(3, 1)]
        js = sample_divergence(x, ids, dist_metric="JS", **kw, **extra)[0][np.triu_indices(3, 1)]
        # rel=1e-12: pre-release numpy/scipy differ by 1 ulp from the stable stack.
        assert kl.tolist() == pytest.approx([0.9089759441017774, 0.981376736704729, 1.3078886305991257], rel=1e-12)
        assert js.tolist() == pytest.approx([0.08932075493133412, 0.09909814315661541, 0.1135503141409279], rel=1e-12)


def test_gmm_model_rejects_unknown():
    x, ids = _three_samples()
    with pytest.raises(ValueError, match="gmm_model"):
        sample_divergence(x, ids, gmm_model="vvv")


def test_classical_mds_returns_every_eigenvalue_for_the_variance_share():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(8, 5))
    dist = np.linalg.norm(points[:, None] - points[None], axis=-1)
    coords, kept, every = classical_mds(dist, 2)
    assert len(kept) == 2 and len(every) == 8
    np.testing.assert_allclose(every[:2], kept)
    # five true dimensions: two axes carry less than the whole, and the kept eigenvalues alone would sum to 1
    share = kept / every[every > 1e-9].sum()
    assert 0.2 < share.sum() < 0.95


def _model_for_embedding():
    adata, _, _ = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=50)
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = HDProVI(adata, sample_key="donor", n_latent=4, protein_noise_model="totalvi")
    model.train(max_epochs=1, accelerator="cpu")
    return model, adata


def test_min_cells_leaves_out_small_samples_and_names_them():
    model, adata = _model_for_embedding()
    donor = adata.obs["donor"].to_numpy()
    first = model.sample_order[0]
    # keep only 25 cells of the first donor, so it is the one below min_cells
    rows = np.concatenate([np.flatnonzero(donor == first)[:25], np.flatnonzero(donor != first)])
    with pytest.warns(UserWarning, match="min_cells=30"):
        div = model.get_sample_divergence(k=5, indices=rows, min_cells=30)
    assert div.attrs["dropped"] == [first]
    assert first not in list(div["sample_x"].values)
    assert (div["n_cells"].values == 40).all()
    with pytest.warns(UserWarning):
        kept = model.get_sample_divergence(k=5, indices=rows)
    assert first in list(kept["sample_x"].values) and kept.attrs["dropped"] == []


def test_max_cells_per_sample_caps_reproducibly():
    model, _ = _model_for_embedding()
    with pytest.warns(UserWarning):
        a = model.get_sample_divergence(k=5, max_cells_per_sample=20, random_state=3)
        b = model.get_sample_divergence(k=5, max_cells_per_sample=20, random_state=3)
        c = model.get_sample_divergence(k=5, max_cells_per_sample=20, random_state=4)
    assert (a["n_cells"].values == 20).all()
    np.testing.assert_allclose(a.values, b.values)
    assert not np.allclose(a.values, c.values)


def test_embedding_drops_nan_samples_and_reports_true_variance_shares():
    model, _ = _model_for_embedding()
    with pytest.warns(UserWarning):
        div = model.get_sample_divergence(k=5)
    bad = div.copy(deep=True)
    bad.values[0, :] = np.nan
    bad.values[:, 0] = np.nan
    with pytest.warns(UserWarning, match="left out of the embedding"):
        emb = model.get_sample_embedding(bad, n_components=2)
    assert str(bad["sample_x"].values[0]) not in emb.index
    assert emb.attrs["dropped"] == [bad["sample_x"].values[0]]
    assert (emb.attrs["variance_share"] > 0).all() and emb.attrs["variance_share"].sum() < 1
    assert emb.attrs["negative_share"] >= 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gmm_divergence_does_not_depend_on_the_thread_limit(monkeypatch, seed):
    """The single-thread limit is a speed-up: it may change results by rounding only."""
    from contextlib import nullcontext

    from hdprovi.model import _cohort

    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(shift, 1.0, size=(300, 10)) for shift in (0.0, 0.5, 1.0)])
    ids = np.repeat(["a", "b", "c"], 300)
    kwargs = {"density_estimator": "gmm", "num_components": (2, 3), "n_draws": 2000, "random_state": seed}
    limited, _ = sample_divergence(x, ids, **kwargs)
    monkeypatch.setattr(_cohort, "threadpool_limits", lambda **_: nullcontext())
    free, _ = sample_divergence(x, ids, **kwargs)
    np.testing.assert_allclose(limited, free, rtol=1e-4)


@pytest.mark.parametrize("dist_metric", ["KL", "JS"])
def test_knn_sample_divergence_cached_matches_pairwise_helpers_exactly(dist_metric):
    """Caching NearestNeighbors and self-distances per sample must preserve exact KL/JS parity."""
    from hdprovi.model._cohort import _knn_js, _knn_kl

    rng = np.random.default_rng(42)
    sizes = {"s0": 60, "s1": 45, "s2": 75, "s3": 50, "tiny": 4}
    groups = {name: rng.normal(i * 0.4, 1.0, size=(n, 8)) for i, (name, n) in enumerate(sizes.items())}
    x = np.vstack(list(groups.values()))
    ids = np.concatenate([np.repeat(name, n) for name, n in sizes.items()])
    samples = list(sizes.keys())
    k = 10

    with pytest.warns(UserWarning):
        got, got_samples = sample_divergence(
            x, ids, samples=samples, density_estimator="knn", dist_metric=dist_metric, k=k
        )
    assert got_samples == samples

    expected = np.full((len(samples), len(samples)), np.nan)
    for i, s in enumerate(samples):
        if sizes[s] <= k:
            continue
        expected[i, i] = 0.0
        for j in range(i):
            t = samples[j]
            if sizes[t] <= k:
                continue
            val = (
                _knn_kl(groups[s], groups[t], k) + _knn_kl(groups[t], groups[s], k)
                if dist_metric == "KL"
                else max(_knn_js(groups[s], groups[t], k), 0.0)
            )
            expected[i, j] = expected[j, i] = val

    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13, equal_nan=True)


def test_kth_cdist_chunked_and_duplicate_rows_parity():
    """Chunked cdist path matches unchunked path and NearestNeighbors even with exact duplicate rows."""
    from hdprovi.model._cohort import _kth_cdist_pair, _kth_cdist_self, _kth_distance

    rng = np.random.default_rng(123)
    x = rng.normal(size=(35, 6))
    x[1] = x[0]  # exact duplicate
    y = rng.normal(0.3, size=(28, 6))
    for self_match in (True, False):
        ref = _kth_distance(x, x, k=5, self_match=self_match)
        np.testing.assert_allclose(_kth_cdist_self(x, k=5, self_match=self_match, chunk=100), ref, atol=1e-14)
        np.testing.assert_allclose(_kth_cdist_self(x, k=5, self_match=self_match, chunk=7), ref, atol=1e-14)
    xy_ref = _kth_distance(x, y, k=5, self_match=False)
    yx_ref = _kth_distance(y, x, k=5, self_match=False)
    xy_got, yx_got = _kth_cdist_pair(x, y, k=5, chunk=7)
    np.testing.assert_allclose(xy_got, xy_ref, atol=1e-14)
    np.testing.assert_allclose(yx_got, yx_ref, atol=1e-14)


def test_multiplexed_donor_spanning_batches_gives_actionable_error():
    """Batch-indexed AmbientProfile with a donor spanning two batches prints per-capture + donor_key guidance."""
    from hdprovi import AmbientProfile

    adata, _, _ = simulate_citeseq(seed=7, cells_per_donor=30, n_empty=50)
    isotypes = [c for c in adata.obsm["protein"].columns if "iso" in c.lower()]
    # Force one donor to span two batches
    first_donor = str(adata.obs["donor"].iloc[0])
    d_rows = np.flatnonzero(adata.obs["donor"].astype(str).to_numpy() == first_donor)
    batches = sorted(adata.obs["batch"].astype(str).unique())
    adata.obs["batch"] = adata.obs["batch"].astype(str)
    adata.obs.iloc[d_rows[:5], adata.obs.columns.get_loc("batch")] = batches[0]
    adata.obs.iloc[d_rows[5:], adata.obs.columns.get_loc("batch")] = batches[-1]
    adata.obs["batch"] = adata.obs["batch"].astype("category")

    pnames = list(adata.obsm["protein"].columns)
    n_p = len(pnames)
    prof = np.full((len(batches), n_p), 1.0 / n_p)
    amb_b = AmbientProfile(
        feature_names=pnames,
        profile=prof,
        log1p_mean=np.zeros((len(batches), n_p)),
        log1p_sd=np.ones((len(batches), n_p)),
        dsb_log_mean=np.zeros((len(batches), n_p)),
        dsb_log_sd=np.ones((len(batches), n_p)),
        n_cell_free=200,
        index=tuple(batches),
        index_key="batch",
        n_empty_droplets=dict.fromkeys(batches, 100),
    )
    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    with pytest.raises(ValueError, match="per-capture IDs.*donor_key='donor'"):
        HDProVI(
            adata,
            sample_key="donor",
            protein_noise_model="ambient_isotype",
            ambient_profile=amb_b,
            isotype_names=isotypes,
        )


def test_tiny_spillover_capture_emits_partial_panel_warning_and_override():
    """A <20-cell capture with zero counts on a protein warns and can be overridden cleanly."""
    from hdprovi import AmbientProfile

    adata, _, _ = simulate_citeseq(seed=11, cells_per_donor=30, n_empty=50)
    pnames = list(adata.obsm["protein"].columns)
    isotypes = [c for c in pnames if "iso" in c.lower()]
    n_p = len(pnames)
    amb = AmbientProfile(
        feature_names=pnames,
        profile=np.full(n_p, 1.0 / n_p),
        log1p_mean=np.zeros(n_p),
        log1p_sd=np.ones(n_p),
        dsb_log_mean=np.zeros(n_p),
        dsb_log_sd=np.ones(n_p),
        n_cell_free=200,
    )
    # Create a tiny 3-cell spillover capture where the first non-isotype protein is 0
    obs = adata.obs.copy()
    obs["donor"] = obs["donor"].astype(str)
    obs.iloc[:3, obs.columns.get_loc("donor")] = "spillover_tiny"
    adata.obs["donor"] = obs["donor"].astype("category")
    prot = adata.obsm["protein"].copy()
    target_col = next(c for c in prot.columns if c not in set(isotypes))
    prot.iloc[:3, prot.columns.get_loc(target_col)] = 0
    adata.obsm["protein"] = prot

    HDProVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    with pytest.warns(UserWarning, match="override_missing_proteins=True"):
        m_auto = HDProVI(
            adata,
            sample_key="donor",
            n_latent=4,
            protein_noise_model="ambient_isotype",
            ambient_profile=amb,
            isotype_names=isotypes,
        )
    assert not bool(m_auto.module.sample_protein_mask.all().item())

    m_override = HDProVI(
        adata,
        sample_key="donor",
        n_latent=4,
        protein_noise_model="ambient_isotype",
        ambient_profile=amb,
        isotype_names=isotypes,
        override_missing_proteins=True,
    )
    assert bool(m_override.module.sample_protein_mask.all().item())
