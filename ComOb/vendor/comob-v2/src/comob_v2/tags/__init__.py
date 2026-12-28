"""Deterministic object-tag decisions."""

from comob_v2.tags.contract import (
    TAG_CONTRACT_SHA256,
    TagContract,
    load_tag_contract,
)
from comob_v2.tags.evaluator import (
    AssetEvidence,
    CavityEvidence,
    MassEvidence,
    PatchEvidence,
    PcaEvidence,
    ScaleEvidence,
    ShapeEvidence,
    StablePoseEvidence,
    TagDecision,
    materialize_tags,
)

__all__ = [
    "TAG_CONTRACT_SHA256",
    "AssetEvidence",
    "CavityEvidence",
    "MassEvidence",
    "PatchEvidence",
    "PcaEvidence",
    "ScaleEvidence",
    "ShapeEvidence",
    "StablePoseEvidence",
    "TagContract",
    "TagDecision",
    "load_tag_contract",
    "materialize_tags",
]
