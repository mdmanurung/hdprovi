"""Posterior readout E[native | y, z, c, h] for protein_noise_model='ambient_isotype' (EXPERIMENTAL, G210)."""

from __future__ import annotations

import numpy as np
import pytest
import scvi
import torch
from scipy.stats import nbinom
from scvi import REGISTRY_KEYS

from mrtotalvi import MrTotalVI
from mrtotalvi._module import _posterior_native_additive
from mrtotalvi.preprocessing import estimate_adt_ambient
from tests._simulate_adt import ISOTYPES, simulate_citeseq

TRAIN = {"train_size": 0.7, "batch_size": 64, "accelerator": "cpu", "enable_progress_bar": False}
CASES = {
    "plain": {},
    "w": {"n_latent_protein_residual": 3, "protein_residual_heads": "fore_mixing"},
    "zp": {
        "n_latent_protein_only": 3,
        "protein_latent_combination": "concat",
        "protein_latent_heads": "fore_mixing",
        "protein_latent_prior": "standard",
    },
    "excess_form": {"native_form": "excess"},
    "z_base": {"protein_background_source": "z_base"},
}


def _nb_pmf(y, mu, theta):
    # Independent of the package: scipy's (n, p) form of the NB with mean mu.
    return nbinom.pmf(y, theta, theta / (theta + mu))


def _t(value):
    return torch.tensor([[float(value)]])


def _hand(y, ambient, nuisance, native, logit, split, theta=5.0):
    # Hand-built cell: background mean A + N, foreground mean A + N + S (efficiency already inside).
    return _posterior_native_additive(_t(y), _t(ambient + nuisance), _t(native), _t(theta), _t(logit), split)


def test_hand_built_share_matches_scipy():
    # A=1, N=2, S=7, theta=5, pi=sigmoid(0.4); y=4.
    pi = 1.0 / (1.0 + np.exp(-0.4))
    bg, fg = _nb_pmf(4, 3.0, 5.0), _nb_pmf(4, 10.0, 5.0)
    resp = (1 - pi) * fg / (pi * bg + (1 - pi) * fg)
    for split, share in (("whole", 1.0), ("excess", 7.0 / 10.0)):
        res, r, _ = _hand(4, 1.0, 2.0, 7.0, 0.4, split)
        assert res.item() < 4.0  # the share is below 1, so native sits below the count
        assert r.item() == pytest.approx(resp, abs=1e-6)
        assert res.item() == pytest.approx(resp * 4 * share, abs=1e-5)


def test_hand_built_matches_totalvi_form_when_nuisance_scales():
    # m_back=2, S=18 gives f=10: the totalVI design note (8.8268 excess, 9.8076 whole).
    assert _hand(10, 0.5, 1.5, 18.0, 0.0, "excess")[0].item() == pytest.approx(8.8268, abs=1e-3)
    assert _hand(10, 0.5, 1.5, 18.0, 0.0, "whole")[0].item() == pytest.approx(9.8076, abs=1e-3)


def test_hand_built_limits():
    for split in ("excess", "whole"):  # no native signal (an isotype column), for both splits
        assert _hand(5, 1.0, 1.0, 0.0, 0.0, split)[0].item() == 0.0
    assert _hand(0, 1.0, 1.0, 5.0, 0.0, "excess")[0].item() == 0.0  # a zero count has no native part
    res = _hand(30, 0.1, 0.1, 1000.0, -5.0, "excess")[0].item()
    assert res == pytest.approx(30.0, rel=0.02)  # foreground-dominated, native-dominated: nearly all of y


@pytest.fixture(scope="module")
def sim():
    adata, _, empties = simulate_citeseq(seed=0, cells_per_donor=40, n_empty=800)
    profile = estimate_adt_ambient(
        empties["raw_counts"],
        empties["raw_barcodes"],
        adata.obs_names,
        empties["feature_names"],
        adt_features=empties["adt_features"],
    )
    return adata, profile


@pytest.fixture(scope="module", params=list(CASES))
def fitted(request, sim):
    adata, profile = sim
    adata = adata.copy()
    MrTotalVI.setup_anndata(adata, protein_expression_obsm_key="protein", sample_key="donor", batch_key="batch")
    scvi.settings.seed = 0
    model = MrTotalVI(
        adata,
        sample_key="donor",
        ambient_profile=profile,
        n_latent=4,
        protein_noise_model="ambient_isotype",
        isotype_names=ISOTYPES,
        **CASES[request.param],
    )
    model.train(max_epochs=2, check_val_every_n_epoch=1, early_stopping=False, **TRAIN)
    return model, adata


def _read(model, adata, **kwargs):
    torch.manual_seed(0)
    return model.get_protein_noise_decomposition(adata, n_samples=4, **kwargs)


@pytest.mark.parametrize("split", ["excess", "whole"])
def test_readout_bounded_by_counts_and_drops_isotypes(fitted, split):
    model, adata = fitted
    out = _read(model, adata, readout="posterior", split=split)
    assert set(out) == {"native"}
    native = out["native"]
    assert not set(ISOTYPES) & set(native.columns)  # isotype columns are dropped, as in the decoder readout
    assert list(native.columns) == list(_read(model, adata)["native"].columns)
    names = list(model.protein_state_registry.column_names)
    counts = np.asarray(adata.obsm["protein"], dtype=float)[:, [names.index(c) for c in native.columns]]
    values = native.to_numpy()
    assert np.isfinite(values).all()
    assert (values >= 0).all()
    assert (values <= counts * (1 + 1e-5) + 1e-4).all()  # float32 rounding


def test_whole_is_at_least_excess(fitted):
    model, adata = fitted
    whole = _read(model, adata, readout="posterior", split="whole")["native"].to_numpy()
    excess = _read(model, adata, readout="posterior", split="excess")["native"].to_numpy()
    assert (whole >= excess - 1e-5).all()


@pytest.mark.parametrize("split", ["excess", "whole"])
def test_isotype_columns_are_nan_when_kept(fitted, split):
    model, adata = fitted
    kept = model._protein_decomposition(
        adata, None, 2, 64, drop_isotypes=False, posterior={"split": split, "background": "sampled"}
    )["native"]
    assert set(ISOTYPES) <= set(kept.columns)
    # target_mask zeroes S for a control, and both splits carry no native signal there
    assert (kept[list(ISOTYPES)].to_numpy() == 0).all()
    blanked = model._isotype_nan(kept, None)
    assert blanked[list(ISOTYPES)].isna().all().all()
    assert blanked.drop(columns=list(ISOTYPES)).notna().all().all()


def test_excess_is_below_the_count_where_signal_is_mixed(fitted):
    # A readout that returned y unchanged would pass the bounds check; excess must sit strictly below y.
    model, adata = fitted
    native = _read(model, adata, readout="posterior", split="excess")["native"]
    names = list(model.protein_state_registry.column_names)
    counts = np.asarray(adata.obsm["protein"], dtype=float)[:, [names.index(c) for c in native.columns]]
    assert (native.to_numpy() < counts - 1e-3).any()


@pytest.mark.parametrize("split", ["excess", "whole"])
def test_module_readout_equals_scipy_recomputation(fitted, split):
    # One draw: rebuild r * y * share from the module's own c, h, z draws with scipy's NB.
    model, adata = fitted
    module = model.module.eval()
    tensors = next(iter(model._make_data_loader(adata=adata, indices=np.arange(48), batch_size=48)))
    torch.manual_seed(7)
    got = module.protein_posterior_readout(tensors, n_samples=1, split=split).numpy().astype(float)
    torch.manual_seed(7)
    with torch.inference_mode(), module._zp_mean_decode_if_set():
        inf = module.inference(**module._get_inference_input(tensors), n_samples=1)
    with torch.inference_mode():
        gen = module.generative(**module._get_generative_input(tensors, inf))
    py_, eff = gen["py_"], gen["per_batch_efficiency"]
    m1 = (eff * py_["rate_back"]).double().numpy()
    m2 = (eff * py_["rate_fore"]).double().numpy()
    theta = py_["r"].double().numpy()
    pi = torch.sigmoid(py_["mixing"]).double().numpy()
    y = tensors[REGISTRY_KEYS.PROTEIN_EXP_KEY].double().numpy()
    bg, fg = pi * _nb_pmf(y, m1, theta), (1 - pi) * _nb_pmf(y, m2, theta)
    resp = fg / (bg + fg)
    share = (m2 - m1) / m2 if split == "excess" else (m2 > m1).astype(float)  # whole: 0 on isotype controls
    expected = np.squeeze(resp * y * share)
    assert (expected > 0.1).any()  # the comparison is not vacuous
    np.testing.assert_allclose(got, expected, rtol=2e-3, atol=2e-4)


def test_default_unchanged_and_lognormal_mean_refused(fitted):
    model, adata = fitted
    default = _read(model, adata)
    assert set(default) == {"native", "ambient", "nonspecific", "observed", "foreground_probability"}
    for key, frame in _read(model, adata, readout="decoder").items():
        assert default[key].equals(frame)
    with pytest.raises(ValueError, match="lognormal_mean"):
        model.get_protein_noise_decomposition(adata, n_samples=2, readout="posterior", background="lognormal_mean")
