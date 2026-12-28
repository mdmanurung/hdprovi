"""Custom exception hierarchy for HDProVI."""

from __future__ import annotations


class HDProVIError(Exception):
    """Base exception for HDProVI configuration, data, and serialization errors."""


class FeatureMismatchError(HDProVIError, ValueError):
    """Raised when protein or gene feature axes disagree in name or order."""


class AmbientProfileError(HDProVIError, ValueError):
    """Raised when an ambient profile fails validation, alignment, or broadcast rules."""


class MaskConfigurationError(HDProVIError, ValueError):
    """Raised when a sample-by-protein measurement mask is invalid or inconsistent."""


__all__ = [
    "AmbientProfileError",
    "FeatureMismatchError",
    "HDProVIError",
    "MaskConfigurationError",
]
