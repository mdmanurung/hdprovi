"""Pytest configuration for the HDProVI test suite."""

import pytest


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
