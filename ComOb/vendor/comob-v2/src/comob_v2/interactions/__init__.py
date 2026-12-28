"""Authoritative interaction evidence reduction and five-way classification."""

from comob_v2.interactions.classifier import (
    Classification,
    classify_relations,
    matching_primary_predicates,
)
from comob_v2.interactions.relations import NodeRelations, PairRelations, SceneRelations

__all__ = [
    "Classification",
    "NodeRelations",
    "PairRelations",
    "SceneRelations",
    "classify_relations",
    "matching_primary_predicates",
]
