# Configuration file for the Sphinx documentation builder.
# `scverse_doc` sets the theme and shared defaults, see https://scverse-doc.readthedocs.io
# For the full list of options, see https://www.sphinx-doc.org/page/usage/configuration.html

import shutil
from datetime import datetime
from importlib.metadata import metadata
from pathlib import Path

from scverse_doc.registry import intersphinx

# NOTE: If you installed your project in editable mode, this might be stale.
#       If this is the case, reinstall it to refresh the metadata
info = metadata("hdprovi")
project = info["Name"]
author = info.get("Author") or info.get("Author-email", "hdprovi contributors").split("<")[0].strip()
copyright = f"{datetime.now():%Y}, {author}."
version = release = info["Version"]
urls = dict(pu.split(", ") for pu in info.get_all("Project-URL"))
source_repository = urls["Source"]

extensions = [
    "scverse_doc",
    "scverse_misc.sphinx_ext",
    "sphinxcontrib.bibtex",
    "sphinx_autodoc_typehints",
    "IPython.sphinxext.ipython_console_highlighting",
]

bibtex_bibfiles = ["references.bib"]
typehints_defaults = "braces"
always_use_bars_union = True  # use `|` instead of `Union` in types even when building with Python ≤3.14

templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]

# Exclude build outputs and repository-only contributor instructions from the rendered site.
exclude_patterns = ["_build", "contributing.md"]

# Core scverse packages (incl. scvi-tools) plus the libraries HDProVI's signatures name.
intersphinx_mapping = intersphinx() | {
    "xarray": ("https://docs.xarray.dev/en/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "lightning": ("https://lightning.ai/docs/pytorch/stable/", None),
}

# Links that cannot resolve: docstrings name private helpers,
# and inherited scvi-tools docstrings link to packages or bib keys this site does not load.
nitpick_ignore_regex = [
    (
        "py:.*",
        r"(hdprovi\.)?(module\.|model\.|diagnostics\.|preprocessing\.)?_(components|stats|hdprovae|hdprovi|arches|cohort|cohort_v2|cohort_mixin|counterfactual|counterfactual_mixin|diagnostics_mixin|io_mixin|v2_counterfactual|migration|pseudobulk|ambient|digest|latent|protein|plots|report|contracts|constants|ensemble|autotune)\..*",
    ),
    (
        "py:.*",
        r"EncoderUZ|EncoderXU_TotalVI|AmbientNuisanceEncoder|Module|ConditionalNormalization|NormalDistOutputNN|torch\.distributions\.Normal|_setup_hierarchy|_legacy_module_aliases|u_prior_mixture|super\(\)\..*",
    ),
    ("py:.*", r"annbatch\..*|scvi\.settings\..*|scvi\.autotune\..*|matplotlib\..*"),
]

xref_overrides = {
    # If building the documentation fails because a type annotation links to a private path
    # (e.g. `igraph._igraph.GraphBase`), map it to the documented name here.
    # For a missing link that can’t be fixed this way, add it to `nitpick_ignore` instead.
    #     "igraph._igraph.GraphBase": "igraph.GraphBase",
    "xarray.core.dataarray.DataArray": "xarray.DataArray",
    "xarray.core.dataset.Dataset": "xarray.Dataset",
    "mudata._core.mudata.MuData": "mudata.MuData",
}


def setup(app):
    """Give `scverse_doc` a committed copy of the scverse package list, so it downloads nothing.

    It fetches the list on every build, and the build failed when scverse.org served an empty file.
    It reuses a copy under the doctree folder that is less than a day old. Refresh
    `scverse-packages.json` (core entries of https://scverse.org/ecosystem-packages/packages.json)
    when a scverse package moves its docs.
    """
    cache = Path(app.doctreedir) / "__scverse__"
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "scverse-packages.json", cache / "scverse-packages.json")
