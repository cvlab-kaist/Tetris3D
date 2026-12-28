"""COMOB-v3 primitive-scaffold corpus implementation."""

from .primitives import (
    CATALOG,
    CONTAINABLE_KINDS,
    STANDABLE_KINDS,
    AnalyticTag,
    ApertureTag,
    ObjectBounds,
    PrimitiveInstance,
    TopPatch,
    generate_primitive,
    rescale_primitive,
)

__all__ = [
    "CATALOG",
    "CONTAINABLE_KINDS",
    "STANDABLE_KINDS",
    "AnalyticTag",
    "ApertureTag",
    "ObjectBounds",
    "PrimitiveInstance",
    "TopPatch",
    "generate_primitive",
    "rescale_primitive",
]
