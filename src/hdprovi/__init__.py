"""HDProVI — TotalVI with per-donor hierarchical latent space (MrVI-style)."""

from importlib.metadata import PackageNotFoundError, version

from ._autotune import run_autotune
from ._ensemble import combine_hdprovi_seed_results
from .model._hdprovi import HDProVI
from .module._hdprovae import HDProVAE

try:
    __version__ = version("hdprovi")
except PackageNotFoundError:  # source checkout without install
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "HDProVI",
    "HDProVAE",
    "combine_hdprovi_seed_results",
    "run_autotune",
]
