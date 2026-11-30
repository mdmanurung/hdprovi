"""GloScope-style sample divergence and sample embedding (mrtotalvi._gloscope)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mrtotalvi import MrTotalVI
from mrtotalvi._gloscope import _gmm, classical_mds, sample_divergence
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
    d, samples = sample_divergence(x, ids, num_components=(1,), r=20000, random_state=0)
    assert samples == ["a", "b"]
    assert d[0, 1] == pytest.approx(1.0, abs=0.1)
    assert d[0, 1] == d[1, 0]
    assert np.all(np.diag(d) == 0)


def test_knn_kl_matches_closed_form():
    x, ids = _two_gaussians([1.0, 0.0])
    d, _ = sample_divergence(x, ids, dens="KNN", k=10)
    assert d[0, 1] == pytest.approx(1.0, abs=0.2)


def test_gmm_kl_sums_both_directions():
    # N(0, I) vs N(0, 4I) in 2-D: KL = 0.5 (0.5 - 2 + ln 16) = 0.636 one way and
    # 0.5 (8 - 2 - ln 16) = 1.614 the other; the symmetric sum is 2.250.
    x, ids = _two_gaussians([0.0, 0.0], scale=2.0)
    d, _ = sample_divergence(x, ids, num_components=(1,), r=20000, random_state=0)
    assert d[0, 1] == pytest.approx(2.25, abs=0.15)


def test_knn_kl_unequal_sizes():
    # The log(m / n) terms cancel in the symmetric sum, so unequal sizes leave the target
    # unchanged: about 0 for one distribution and |mu|^2 = 1 for a unit shift.
    same, ids = _two_gaussians([0.0, 0.0], n=500, m=3000)
    shifted, _ = _two_gaussians([1.0, 0.0], n=500, m=3000)
    assert sample_divergence(same, ids, dens="KNN", k=10)[0][0, 1] == pytest.approx(0.0, abs=0.15)
    assert sample_divergence(shifted, ids, dens="KNN", k=10)[0][0, 1] == pytest.approx(1.0, abs=0.25)


def test_gmm_bic_picks_true_component_count_and_caps_at_n_minus_1():
    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    x = np.vstack([rng.normal(size=(300, 2)) + c for c in centres])
    assert _gmm(x, (1, 3), random_state=0).n_components == 3
    assert _gmm(x[:4], (5, 10), random_state=0).n_components == 3


@pytest.mark.parametrize("dens", ["GMM", "KNN"])
def test_js_bounds(dens):
    # JS is near 0 for one distribution and near log 2 for disjoint ones.
    kwargs = {"num_components": (1,), "random_state": 0} if dens == "GMM" else {"k": 10}
    same, ids = _two_gaussians([0.0, 0.0])
    apart, _ = _two_gaussians([30.0, 0.0])
    assert sample_divergence(same, ids, dens=dens, dist_metric="JS", **kwargs)[0][0, 1] == pytest.approx(0, abs=0.05)
    assert sample_divergence(apart, ids, dens=dens, dist_metric="JS", **kwargs)[0][0, 1] == pytest.approx(
        np.log(2), abs=0.05
    )


def test_gmm_seed_reproducible():
    x, ids = _two_gaussians([1.0, 0.5], n=600)
    first = sample_divergence(x, ids, num_components=(1, 2), r=2000, random_state=3)[0]
    second = sample_divergence(x, ids, num_components=(1, 2), r=2000, random_state=3)[0]
    np.testing.assert_array_equal(first, second)


def test_knn_small_sample_is_nan():
    x, ids = _two_gaussians([1.0, 0.0], n=600)
    x, ids = np.vstack([x, np.zeros((5, 2))]), np.concatenate([ids, ["c"] * 5])
    with pytest.warns(UserWarning, match="NaN divergences"):
        d, samples = sample_divergence(x, ids, dens="KNN", k=10)
    c = samples.index("c")
    assert np.isnan(d[c]).all() and np.isnan(d[:, c]).all()
    assert np.isfinite(d[0, 1])


def test_classical_mds_recovers_euclidean_configuration():
    points = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [1.0, 1.0]])
    dist = np.linalg.norm(points[:, None] - points[None], axis=-1)
    coords, eigval = classical_mds(dist, 2)
    np.testing.assert_allclose(np.linalg.norm(coords[:, None] - coords[None], axis=-1), dist, atol=1e-8)
    assert np.all(eigval > 0)


def test_classical_mds_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        classical_mds(np.array([[0.0, np.nan], [np.nan, 0.0]]))


def test_model_sample_divergence_and_embedding():
    adata, _, _ = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=50)
    MrTotalVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    model = MrTotalVI(adata, sample_key="donor", n_latent=4)
    model.train(max_epochs=1, accelerator="cpu")
    with pytest.warns(UserWarning, match="fewer than 500 cells"):
        div = model.get_sample_divergence(dens="KNN", k=5)
    samples = list(model.sample_order)
    assert list(div["sample_x"].values) == samples
    np.testing.assert_allclose(div.values, div.values.T)
    assert np.all(np.diag(div.values) == 0)
    assert np.all(div.values[~np.eye(len(samples), dtype=bool)] > -1)

    emb = model.get_sample_embedding(div, n_components=2)
    assert list(emb.index) == samples
    assert emb.shape[0] == len(samples)
    with pytest.raises(ValueError, match="not both"):
        model.get_sample_embedding(div, dens="KNN")

    # A selection that leaves out one donor drops that donor from the output.
    first = samples[0]
    mask = adata.obs["donor"].to_numpy() != first
    keep = np.flatnonzero(mask)
    with pytest.warns(UserWarning):
        sub = model.get_sample_divergence(indices=keep, num_components=(1, 2), r=500, random_state=0)
    assert first not in list(sub["sample_x"].values)
    assert np.isfinite(sub.values).all()

    # Request order and repeats do not change the result: each sample is a set of cells.
    shuffled = np.concatenate([np.random.default_rng(1).permutation(keep), keep[:10]])
    with pytest.warns(UserWarning):
        again = model.get_sample_divergence(indices=shuffled, num_components=(1, 2), r=500, random_state=0)
    np.testing.assert_allclose(again.values, sub.values)
    with pytest.warns(UserWarning):
        masked = model.get_sample_divergence(indices=mask, num_components=(1, 2), r=500, random_state=0)
    np.testing.assert_allclose(masked.values, sub.values)


def _three_samples(seed=1, n=300):
    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) + 0.5, rng.normal(size=(n, 2)) * 1.5])
    return x, np.repeat(["a", "b", "c"], n)


@pytest.mark.parametrize("metric", ["KL", "JS"])
def test_gmm_draws_fresh_points_per_pair_and_direction(monkeypatch, metric):
    # Two draws (one per direction) for each of the 3 pairs; no draw is reused between pairs.
    from mrtotalvi import _gloscope

    real = _gloscope._sample_gmm
    draws = []

    def counting(model, r, rng):
        out = real(model, r, rng)
        draws.append(out)
        return out

    monkeypatch.setattr(_gloscope, "_sample_gmm", counting)
    x, ids = _three_samples()
    sample_divergence(x, ids, dist_metric=metric, num_components=(1,), r=50, random_state=0)
    assert len(draws) == 6
    assert not any(np.array_equal(draws[i], draws[j]) for i in range(6) for j in range(i))


def test_gmm_reproducible_and_invariant_to_sample_order():
    x, ids = _three_samples()
    kw = {"num_components": (1, 2), "r": 500, "random_state": 7}
    d1, s1 = sample_divergence(x, ids, samples=["a", "b", "c"], **kw)
    d2, s2 = sample_divergence(x, ids, samples=["c", "a", "b"], **kw)
    np.testing.assert_array_equal(d1, sample_divergence(x, ids, samples=["a", "b", "c"], **kw)[0])
    perm = [s1.index(s) for s in s2]
    np.testing.assert_array_equal(d1[np.ix_(perm, perm)], d2)


@pytest.mark.parametrize("metric", ["KL", "JS"])
def test_gmm_identical_distributions_give_zero(metric):
    x, ids = _two_gaussians([0.0, 0.0], n=2000)
    d, _ = sample_divergence(x, ids, dist_metric=metric, num_components=(1,), r=10000, random_state=0)
    assert d[0, 1] == pytest.approx(0.0, abs=0.02)


def test_gmm_kl_matches_closed_form_1d():
    # N(0, 1) vs N(1, 2^2): KL(p||q) = ln 2 + (1 + 1) / 8 - 1/2; KL(q||p) = -ln 2 + (4 + 1) / 2 - 1/2.
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=4000), rng.normal(size=4000) * 2 + 1]).reshape(-1, 1)
    ids = np.repeat(["a", "b"], 4000)
    d, _ = sample_divergence(x, ids, num_components=(1,), r=10000, random_state=0)
    expected = np.log(2) + 2 / 8 - 0.5 + (-np.log(2) + 5 / 2 - 0.5)
    assert d[0, 1] == pytest.approx(expected, rel=0.06)


def test_knn_output_unchanged():
    # Values from the code before per-pair GMM draws; the k-NN path must stay byte-identical.
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(size=(80, 3)), rng.normal(size=(70, 3)) + 0.5, rng.normal(size=(60, 3)) * 1.5])
    ids = np.array(["a"] * 80 + ["b"] * 70 + ["c"] * 60)
    kl = sample_divergence(x, ids, dens="KNN", dist_metric="KL", k=5)[0][np.triu_indices(3, 1)]
    js = sample_divergence(x, ids, dens="KNN", dist_metric="JS", k=5)[0][np.triu_indices(3, 1)]
    assert kl.tolist() == [0.8568844875415633, 0.7633190900994535, 0.5810372267817885]
    assert js.tolist() == [0.15727561603897433, 0.1490265491408627, 0.12496325529913326]


def test_gmm_draw_counts_follow_hard_classification():
    from mrtotalvi._gloscope import _sample_gmm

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


# --- gmm_model="vve" (clean-room mclust-style VVE; see the _gloscope module docstring) ----------------------------


def test_gmm_full_output_unchanged_at_pr26_head():
    # Values from PR #26 head (fix/gloscope-gmm-per-pair-draws); gmm_model="full" must match PR #26 (this differs from main).
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(size=(300, 3)), rng.normal(size=(300, 3)) + 0.5, rng.normal(size=(300, 3)) * 1.5])
    ids = np.repeat(["a", "b", "c"], 300)
    kw = {"num_components": (1, 2), "r": 500, "random_state": 7}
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


def _vve_truth(theta=np.pi / 6):
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    omega = np.array([[9.0, 1.0], [2.0, 0.5]])  # different volume (9 vs 1) and shape (9 vs 4)
    return rot, omega, np.array([[0.0, 0.0], [5.0, -3.0]])


def _vve_data(n=20000, seed=0):
    rot, omega, mean = _vve_truth()
    rng = np.random.default_rng(seed)
    xs = [mean[k] + (rng.standard_normal((n, 2)) * np.sqrt(omega[k])) @ rot.T for k in range(2)]
    return np.vstack(xs), np.repeat([0, 1], n)


def test_vve_mstep_recovers_common_orientation_with_different_volume_and_shape():
    from mrtotalvi._gloscope import _vve_mstep

    x, lab = _vve_data()
    z = (lab[:, None] == np.arange(2)).astype(float)
    pro, mean, rot_hat, omega_hat = _vve_mstep(x, z, None)
    rot, omega, mean_true = _vve_truth()
    np.testing.assert_allclose(pro, [0.5, 0.5])
    np.testing.assert_allclose(mean, mean_true, atol=0.1)
    for k in range(2):
        sigma_true = rot @ np.diag(omega[k]) @ rot.T
        sigma_hat = rot_hat @ np.diag(omega_hat[k]) @ rot_hat.T
        np.testing.assert_allclose(sigma_hat, sigma_true, rtol=0.05, atol=0.05)
    # Volume and shape differ between the components.
    assert omega_hat[0].prod() / omega_hat[1].prod() == pytest.approx(9.0, rel=0.1)


# Golden numbers: R mclust 6.1.4 (VVE, Mule, bench R098), from
# /exports/para-lipg-hpc/mdmanurung/mrtotalvi_bench/gloscope_parity_20261127/vve_port/tables/r_chosen.tsv (df, bic, loglik, n)
# and vve_port/tests/test_vve.py (d256, G=5). Rows: (G, d, df, loglik, n, bic).
_R_VVE = [
    (5, 30, 739, 174176.132832086, 4788, 342090.077162898),
    (10, 30, 1044, 121902.68784237, 2940, 235467.819570553),
    (15, 30, 1349, 95430.8431817739, 2124, 180526.921303742),
    (5, 30, 739, 83865.6232955284, 2375, 161987.182333586),
]


@pytest.mark.parametrize(("g", "d", "df", "loglik", "n", "bic"), _R_VVE)
def test_vve_free_parameters_and_bic_match_mclust(g, d, df, loglik, n, bic):
    from mrtotalvi._gloscope import _vve_bic, _vve_n_params

    assert _vve_n_params(g, d) == df
    assert _vve_bic(loglik, n, g, d) == pytest.approx(bic, abs=1e-4)


def test_vve_loglik_monotone_over_em_iterations():
    from mrtotalvi._gloscope import _vve_fit

    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(size=(400, 3)), rng.normal(size=(300, 3)) * [2, 1, 0.5] + 3])
    z0 = rng.dirichlet(np.ones(3), size=len(x))  # soft random start, many iterations
    fit = _vve_fit(x, z0, tol=1e-10, max_iter=200)
    trace = np.asarray(fit["loglik_trace"])
    assert len(trace) > 5
    assert (np.diff(trace) >= -1e-7 * (1 + np.abs(trace[1:]))).all()


def test_vve_is_reproducible_and_order_invariant():
    x, ids = _three_samples()
    kw = {"gmm_model": "vve", "num_components": (1, 2, 3), "r": 500, "random_state": 7}
    d1, s1 = sample_divergence(x, ids, **kw)
    d2, s2 = sample_divergence(x, ids, samples=["c", "a", "b"], **kw)
    np.testing.assert_array_equal(d1, sample_divergence(x, ids, **kw)[0])
    perm = [s1.index(s) for s in s2]
    np.testing.assert_array_equal(d1[np.ix_(perm, perm)], d2)
    assert np.isfinite(d1).all()
    assert not np.array_equal(d1, sample_divergence(x, ids, **{**kw, "random_state": 8})[0])


@pytest.mark.parametrize("metric", ["KL", "JS"])
def test_vve_matches_full_on_shared_orientation_data(metric):
    # Data whose true model is VVE: the VVE and full divergences agree.
    rot, omega, mean = _vve_truth()
    rng = np.random.default_rng(5)

    def draw(shift, n=3000):
        return np.vstack(
            [mean[k] + shift + (rng.standard_normal((n, 2)) * np.sqrt(omega[k])) @ rot.T for k in range(2)]
        )

    x = np.vstack([draw(0.0), draw(1.0)])
    ids = np.repeat(["a", "b"], 6000)
    kw = {"num_components": (2,), "r": 20000, "random_state": 0, "dist_metric": metric}
    full = sample_divergence(x, ids, gmm_model="full", **kw)[0][0, 1]
    vve = sample_divergence(x, ids, gmm_model="vve", **kw)[0][0, 1]
    assert vve == pytest.approx(full, rel=0.1)


def test_vve_fit_at_iteration_cap_reports_loglik_of_returned_parameters():
    # Regression: stopping at max_iter left loglik and z from before the last M-step.
    from mrtotalvi._gloscope import _vve_estep, _vve_fit

    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(size=(400, 3)), rng.normal(size=(300, 3)) * [2, 1, 0.5] + 3])
    z0 = rng.dirichlet(np.ones(3), size=len(x))
    fit = _vve_fit(x, z0, tol=1e-12, max_iter=1)
    z, ll = _vve_estep(x, fit["pro"], fit["mean"], fit["rot"], fit["omega"])
    assert fit["loglik"] == pytest.approx(ll, abs=1e-9)
    np.testing.assert_allclose(fit["z"], z)


# --- model-based VVV hierarchical initialisation and the uncapped EM (G192-G194) ---------------------------------


def test_vvv_hc_merges_the_closest_pairs_first():
    # Closed form: with 5 points the 3-cluster partition joins the two tight pairs and leaves the far point alone.
    from mrtotalvi._gloscope import _vvv_hc

    t = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.0, 10.1], [-10.0, 10.0]])
    out = _vvv_hc(t, [2, 3, 4])
    assert len(set(out[4].tolist())) == 4
    g3 = out[3]
    assert g3[0] == g3[1] and g3[2] == g3[3] and len({g3[0], g3[2], g3[4]}) == 3
    assert len(set(out[2].tolist())) == 2
    # Nested: every 2-cluster group is a union of 3-cluster groups.
    assert {frozenset(np.flatnonzero(out[2] == v)) for v in set(out[2].tolist())} in (
        {frozenset({0, 1}), frozenset({2, 3, 4})},
        {frozenset({0, 1, 4}), frozenset({2, 3})},
        {frozenset({0, 1, 2, 3}), frozenset({4})},
    )


def test_vvv_hc_matches_r_mclust_hc_on_iris_two_groups():
    # R mclust 6.1.4 hc(iris[, 1:4], modelName = "VVV", use = "SVD"), hclass(, 2), called as a black box
    # (bench scripts/iris_hc.R): setosa without row 42 forms one group, every other row the second.
    from sklearn.datasets import load_iris

    from mrtotalvi._gloscope import _svd_transform, _vvv_hc

    r_labels = np.ones(150, dtype=int)
    r_labels[:50] = 0
    r_labels[41] = 1
    mine = _vvv_hc(_svd_transform(load_iris().data), [2])[2]
    assert len(set(mine.tolist())) == 2
    assert (mine == mine[0]).tolist() == (r_labels == r_labels[0]).tolist()


def test_vvv_hc_matches_r_mclust_hc_merge_tree_on_a_synthetic_fixture():
    # tests/data/hc_fixture_x.csv: 40 x 30, three clusters of unequal spread (bench hc_v4/10_make_fixture.py).
    # hc_fixture_r_labels.csv: R mclust 6.1.4 hclass(hc(x, "VVV", use = "VARS"), G), R as a black box
    # (bench hc_v4/11_fixture_r_labels.R). With the s0 term outside the division by n_k the partition at
    # G = 20 differs from R's (ARI 0.60), so this pins the criterion. The earlier start, Sigma_k = (W_k + s0 I) / (n_k + 1), fails it (ARI 0.04 at G = 2).
    from sklearn.metrics import adjusted_rand_score

    from mrtotalvi._gloscope import _vvv_hc

    here = Path(__file__).parent / "data"
    x = np.loadtxt(here / "hc_fixture_x.csv", delimiter=",")
    r = np.genfromtxt(here / "hc_fixture_r_labels.csv", delimiter=",", names=True, dtype=int)
    gs = [2, 3, 5, 8, 12, 20]
    mine = _vvv_hc(x, gs)
    for g in gs:
        assert adjusted_rand_score(r[f"G{g}"], mine[g]) == 1.0


def test_vvv_hc_puts_s0_inside_the_division_by_n():
    # One dimension, points 0, 1, 4, 9, 10, 20. The first merge is (0, 1) either way. The second merge is
    # {0, 1} + {4} or {9} + {10}. With w = tr(W_k) and s0 = tr(W) / (n d), "inside" costs n log[(w + s0) / n]
    # and "outside" costs n log[w / n + s0]; the two placements pick different second merges.
    from mrtotalvi._gloscope import _vvv_hc

    pts = np.array([0.0, 1.0, 4.0, 9.0, 10.0, 20.0])
    s0 = ((pts - pts.mean()) ** 2).sum() / len(pts)
    w01, w01_4, w9_10 = 0.5, 0.5 + 2 / 3 * 3.5**2, 0.5  # scatter traces of {0,1}, {0,1,4}, {9,10}

    def increase(term, w_new, n_new, w_old, n_old):
        return term(w_new, n_new) - sum(term(w, n) for w, n in zip(w_old, n_old, strict=True))

    inside = lambda w, n: n * np.log((w + s0) / n)
    outside = lambda w, n: n * np.log(w / n + s0)
    pick = {}
    for name, term in {"inside": inside, "outside": outside}.items():
        join_four = increase(term, w01_4, 3, [w01, 0.0], [2, 1])
        join_nine = increase(term, w9_10, 2, [0.0, 0.0], [1, 1])
        pick[name] = "four" if join_four < join_nine else "nine"
    assert pick == {"inside": "four", "outside": "nine"}
    out = _vvv_hc(pts[:, None], [4])[4]
    assert out[0] == out[1] == out[2] and len({out[2], out[3], out[4], out[5]}) == 4 and out[3] != out[4]


def test_vvv_hc_is_invariant_to_the_scale_of_its_input():
    # The criterion is exactly scale invariant, so the divisor of the SVD scaling (n or n - 1) cannot change a merge.
    from mrtotalvi._gloscope import _vvv_hc

    x = np.random.default_rng(1).normal(size=(60, 4)) * [1.0, 2.0, 3.0, 5.0]
    a, b = _vvv_hc(x, [3, 7]), _vvv_hc(x * np.sqrt(60 / 59), [3, 7])
    assert all((a[g] == b[g]).all() for g in a)


def test_vve_init_is_seeded_and_returns_responsibilities_per_component_count():
    from mrtotalvi._gloscope import _vve_init

    x, _ = _vve_data(n=800)
    a = _vve_init(x, [2, 3], np.random.default_rng(0))
    b = _vve_init(x, [2, 3], np.random.default_rng(0))
    assert set(a) == {2, 3}
    for g in a:
        assert a[g].shape == (len(x), g)
        np.testing.assert_allclose(a[g].sum(1), 1.0)
        np.testing.assert_array_equal(a[g], b[g])


def test_vve_em_has_no_iteration_cap_by_default():
    import inspect

    from mrtotalvi import _gloscope

    assert inspect.signature(_gloscope._vve_fit).parameters["max_iter"].default is None
    assert not hasattr(_gloscope, "_VVE_MAX_ITER")


# --- mclust 6.1.4 singularity guard (G198) -----------------------------------------------------------------------


def test_vve_singular_is_per_component_reciprocal_condition_number_below_eps():
    # mclust emControl()$eps = 2.220446e-16: a component fails when min(omega_k) / max(omega_k) < eps.
    # Components of very different scale are fine; only the spread inside one covariance counts.
    from mrtotalvi._gloscope import _vve_singular

    eps = np.finfo(float).eps
    assert not _vve_singular(np.array([[1.0, 1.0], [1e-20, 1e-20]]))  # global ratio 1e-20, per-component 1
    assert not _vve_singular(np.array([[1.0, eps], [1.0, 1.0]]))  # rcond exactly eps is not below eps
    assert _vve_singular(np.array([[1.0, 0.5 * eps], [1.0, 1.0]]))
    assert _vve_singular(np.array([[1.0, 1.0], [2.0, 0.0]]))  # exact zero variance
    assert _vve_singular(np.array([[1.0, 1.0], [2.0, -1e-3]]))
    assert _vve_singular(np.array([[1.0, np.nan], [1.0, 1.0]]))


def test_vve_fit_accepts_components_of_very_different_scale():
    # The old guard compared the smallest and largest variance over all components and rejected this fit.
    from mrtotalvi._gloscope import _vve_fit

    rng = np.random.default_rng(0)
    big = rng.normal(size=(300, 2)) * 1e4
    small = rng.normal(size=(300, 2)) * 1e-4 + [2e4, 0.0]
    x = np.vstack([big, small])
    z0 = np.repeat(np.eye(2), 300, axis=0)
    fit = _vve_fit(x, z0)
    assert np.isfinite(fit["loglik"])


def test_vve_fit_rejects_a_component_with_a_collapsed_dimension():
    # A component whose points all share one coordinate has covariance rank 1, so rcond is 0 < eps.
    from mrtotalvi._gloscope import _vve_fit, _VVEError

    rng = np.random.default_rng(1)
    flat = np.column_stack([rng.normal(size=200), np.full(200, 4.0)])
    round_ = rng.normal(size=(200, 2)) * 2 - 5
    z0 = np.repeat(np.eye(2), 200, axis=0)
    with pytest.raises(_VVEError):
        _vve_fit(np.vstack([flat, round_]), z0)


def test_gmm_vve_skips_a_singular_component_count():
    from mrtotalvi._gloscope import _gmm_vve

    rng = np.random.default_rng(2)
    x = np.vstack([np.column_stack([rng.normal(size=300), np.full(300, 4.0)]), rng.normal(size=(300, 2)) * 2 - 5])
    with pytest.raises(RuntimeError, match="No VVE fit succeeded"):
        _gmm_vve(x, (2,), 0)


def test_gmm_vve_error_lists_the_component_counts_tried():
    from mrtotalvi._gloscope import _gmm_vve

    rng = np.random.default_rng(2)
    x = np.vstack([np.column_stack([rng.normal(size=300), np.full(300, 4.0)]), rng.normal(size=(300, 2)) * 2 - 5])
    with pytest.raises(RuntimeError, match=r"component counts \[2\]"):
        _gmm_vve(x, (2,), 0)


def test_gmm_vve_records_the_component_counts_it_skipped(monkeypatch):
    import mrtotalvi._gloscope as g

    real = g._vve_fit

    def fail_at_three(x, z0, *a, **k):
        if z0.shape[1] == 3:
            raise g._VVEError("forced")
        return real(x, z0, *a, **k)

    monkeypatch.setattr(g, "_vve_fit", fail_at_three)
    x, _ = _three_samples()
    model = g._gmm_vve(x[:300], (1, 2, 3), 0)
    assert model.skipped_ == [3]


def test_sample_divergence_vve_gives_nan_and_warns_for_a_failing_sample(monkeypatch):
    import mrtotalvi._gloscope as g

    real = g._gmm_vve

    def fail_for_flat(x, num_components, random_state):
        if x.shape[0] == 200:
            raise RuntimeError("No VVE fit succeeded")
        return real(x, num_components, random_state)

    monkeypatch.setattr(g, "_gmm_vve", fail_for_flat)
    x, ids = _three_samples()
    keep = np.r_[np.flatnonzero(ids != "c"), np.flatnonzero(ids == "c")[:200]]
    with pytest.warns(UserWarning, match=r"\['c'\]"):
        d, _ = sample_divergence(x[keep], ids[keep], num_components=(1,), r=50, random_state=0, gmm_model="vve")
    assert np.isnan(d[2]).all() and np.isnan(d[:, 2]).all()
    assert np.isfinite(d[0, 1])


def test_sample_divergence_vve_warns_with_skipped_counts_per_sample(monkeypatch):
    import mrtotalvi._gloscope as g

    real = g._vve_fit

    def fail_at_two(x, z0, *a, **k):
        if z0.shape[1] == 2:
            raise g._VVEError("forced")
        return real(x, z0, *a, **k)

    monkeypatch.setattr(g, "_vve_fit", fail_at_two)
    x, ids = _three_samples()
    with pytest.warns(UserWarning, match=r"skipped component counts.*a: \[2\]"):
        sample_divergence(x, ids, num_components=(1, 2), r=50, random_state=0, gmm_model="vve")
