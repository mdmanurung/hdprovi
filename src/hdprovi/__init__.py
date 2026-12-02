"""HDProVI — TotalVI with per-donor hierarchical latent space (MrVI-style)."""

from importlib.metadata import PackageNotFoundError, version

from ._autotune import run_autotune
from ._model import HDProVI
from ._module import HDProVAE
from ._seed import combine_hdprovi_seed_results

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
