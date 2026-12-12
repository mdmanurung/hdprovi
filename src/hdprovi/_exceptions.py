"""Custom exception hierarchy for HDProVI v2.0."""

from __future__ import annotations


class HDProVIError(Exception):
    """Base exception for HDProVI configuration, data, and serialization errors."""


class FeatureMismatchError(HDProVIError):
    """Raised when protein or gene feature axes disagree in name or order."""


class AmbientProfileError(HDProVIError):
    """Raised when an ambient profile fails validation, alignment, or broadcast rules."""


class MaskConfigurationError(HDProVIError):
    """Raised when a sample-by-protein measurement mask is invalid or inconsistent."""


class CheckpointMigrationError(HDProVIError):
    """Raised when a legacy checkpoint cannot be migrated cleanly to v2.0."""


__all__ = [
    "AmbientProfileError",
    "CheckpointMigrationError",
    "FeatureMismatchError",
    "HDProVIError",
    "MaskConfigurationError",
]
