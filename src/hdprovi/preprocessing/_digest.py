"""Deterministic feature-axis hashing helpers for HDProVI."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence


def feature_digest(names: Sequence[Any]) -> str:
    """Return a SHA-256 digest of an ordered feature-name sequence.

    Parameters
    ----------
    names
        Feature names in order. The digest changes if names or their order change.

    Returns
    -------
    str
        Hexadecimal SHA-256 digest.
    """
    if isinstance(names, (str, bytes, bytearray)):
        raise TypeError("feature_digest expects a sequence of feature names, not a bare string or bytes.")
    joined = "\x1f".join(str(n) for n in names)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


__all__ = ["feature_digest"]
