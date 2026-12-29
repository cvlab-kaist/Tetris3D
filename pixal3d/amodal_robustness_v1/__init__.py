"""Isolated robustness extensions for amodal SS and Shape-SLat training."""

from .config import (
    AmodalCompletionAttentionSpec,
    DepthPerturbationSpec,
    SyntheticOcclusionSpec,
)

__all__ = [
    "AmodalCompletionAttentionSpec",
    "DepthPerturbationSpec",
    "SyntheticOcclusionSpec",
]
