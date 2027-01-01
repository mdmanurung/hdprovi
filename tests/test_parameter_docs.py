"""Every named parameter of a public callable has an entry in its Parameters section."""

import inspect
import re

import pytest

import hdprovi
import hdprovi.diagnostics
import hdprovi.model
import hdprovi.preprocessing
from hdprovi import (
    AmbientProfile,
    DiagnosticReport,
    HDProVI,
    RnaAmbientProfile,
    WholeTranscriptomeDecoder,
)
from hdprovi.module import SplitAdditiveRNADecoder

# These always raise, whatever the arguments.
UNSUPPORTED = {"get_likelihood_parameters", "minify_adata"}

PUBLIC_CLASSES = (
    WholeTranscriptomeDecoder,
    AmbientProfile,
    RnaAmbientProfile,
    DiagnosticReport,
    SplitAdditiveRNADecoder,
)


def _documented(doc: str) -> set[str]:
    """Names listed in the numpydoc Parameters section of ``doc``."""
    match = re.search(r"^Parameters\n-+\n(.*?)(?=^\w[\w ]*\n-{3,}|\Z)", doc, re.S | re.M)
    lines = match.group(1).splitlines() if match else []
    heads = [line.split(":")[0] for line in lines if line and not line[0].isspace()]
    return {name.strip().lstrip("*") for head in heads for name in head.split(",")}


def _public_callables() -> dict[str, object]:
    found: dict[str, object] = {}
    for cls in HDProVI.__mro__:
        if not cls.__module__.startswith("hdprovi."):
            continue
        for name in vars(cls):
            if name.startswith("_") or name in UNSUPPORTED or f"HDProVI.{name}" in found:
                continue
            attr = getattr(HDProVI, name)
            if callable(attr):
                found[f"HDProVI.{name}"] = inspect.unwrap(getattr(attr, "__func__", attr))
    for pub_cls in PUBLIC_CLASSES:
        found[pub_cls.__name__] = pub_cls
        for cls in pub_cls.__mro__:
            if not cls.__module__.startswith("hdprovi."):
                continue
            for name in vars(cls):
                if name.startswith("_") or f"{pub_cls.__name__}.{name}" in found:
                    continue
                attr = getattr(pub_cls, name)
                if callable(attr):
                    found[f"{pub_cls.__name__}.{name}"] = inspect.unwrap(getattr(attr, "__func__", attr))
    for module in (hdprovi, hdprovi.diagnostics, hdprovi.model, hdprovi.preprocessing):
        for name in module.__all__:
            if inspect.isfunction(getattr(module, name)):
                found[f"{module.__name__}.{name}"] = getattr(module, name)
    return found


CALLABLES = _public_callables()


def test_the_list_of_callables_is_not_empty():
    assert len(CALLABLES) > 50


@pytest.mark.parametrize("name", sorted(CALLABLES))
def test_every_parameter_is_documented(name):
    function = CALLABLES[name]
    named = {
        p.name
        for p in inspect.signature(function).parameters.values()
        if p.name not in ("self", "cls") and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    missing = named - _documented(inspect.getdoc(function) or "")
    assert not missing, f"{name} does not document {sorted(missing)}"
