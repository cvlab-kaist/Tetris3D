"""Trusted Shape-SLat sampled-audit and runtime fallback capability."""

from .contract import (
    BEHAVIOR,
    SCHEMA,
    TrustedV3ContractError,
    canonical_line,
    validate_artifact,
    validate_legacy_source_closure,
)
from .fallback import FallbackResolver, RequestedSlot

__all__ = [
    "BEHAVIOR",
    "SCHEMA",
    "FallbackResolver",
    "RequestedSlot",
    "TrustedV3ContractError",
    "canonical_line",
    "validate_artifact",
    "validate_legacy_source_closure",
]
