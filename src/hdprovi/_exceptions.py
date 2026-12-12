"""Custom exception hierarchy for HDProVI v2.0."""

from __future__ import annotations


class HDProVIError(Exception):
    """Base exception for HDProVI configuration, data, and serialization errors."""


class FeatureMismatchError(HDProVIError, ValueError):
    """Raised when protein or gene feature axes disagree in name or order."""


class AmbientProfileError(HDProVIError, ValueError):
    """Raised when an ambient profile fails validation, alignment, or broadcast rules."""


class MaskConfigurationError(HDProVIError, ValueError):
    """Raised when a sample-by-protein measurement mask is invalid or inconsistent."""


class CheckpointMigrationError(HDProVIError, ValueError):
    """Raised when a legacy checkpoint cannot be migrated cleanly to v2.0."""


__all__ = [
    "AmbientProfileError",
    "CheckpointMigrationError",
    "FeatureMismatchError",
    "HDProVIError",
    "MaskConfigurationError",
]
