"""Complete reduced relation graph consumed by the final classifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable

from comob_v2.contracts.errors import ContractError

if TYPE_CHECKING:
    from comob_v2.interactions.evidence import PredicateResult


@dataclass(frozen=True, slots=True)
class NodeRelations:
    object_id: str
    ground: bool
    stable_ground: bool = False
    inclined: bool = False

    @classmethod
    def from_evidence(
        cls,
        object_id: str,
        *,
        ground: "PredicateResult",
        stable_ground: "PredicateResult",
        inclined: "PredicateResult",
    ) -> "NodeRelations":
        from comob_v2.interactions.evidence import Decision, PredicateResult

        rows = (ground, stable_ground, inclined)
        if any(type(row) is not PredicateResult for row in rows):
            raise ContractError("node relation reduction needs typed predicate evidence")
        if any(row.decision is Decision.AMBIGUOUS for row in rows):
            raise ContractError("node_predicate_ambiguous")
        return cls(object_id, ground.passes, stable_ground.passes, inclined.passes)

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.startswith("obj_"):
            raise ContractError("relation node needs a canonical object ID")
        if self.stable_ground and not self.ground:
            raise ContractError("STABLE_GROUND implies GROUND")
        if self.inclined and self.stable_ground:
            raise ContractError("INCLINED and STABLE_GROUND are mutually exclusive")


@dataclass(frozen=True, slots=True)
class PairRelations:
    source: str
    target: str
    observed_contact: bool = False
    lateral: bool = False
    oblique: bool = False
    support_source_to_target: bool = False
    support_target_to_source: bool = False
    lean_source_to_target: bool = False
    lean_target_to_source: bool = False
    full_contains_source_to_target: bool = False
    full_contains_target_to_source: bool = False
    rim_held_source_to_target: bool = False
    rim_held_target_to_source: bool = False

    def __post_init__(self) -> None:
        if self.source.encode("utf-8") >= self.target.encode("utf-8"):
            raise ContractError("pair endpoints must use canonical object-ID order")
        ordinary = self.lateral or any(
            (
                self.support_source_to_target,
                self.support_target_to_source,
                self.lean_source_to_target,
                self.lean_target_to_source,
                self.full_contains_source_to_target,
                self.full_contains_target_to_source,
                self.rim_held_source_to_target,
                self.rim_held_target_to_source,
            )
        )
        if ordinary and not self.observed_contact:
            raise ContractError("every pair relation implies OBSERVED_CONTACT")
        if self.oblique != (self.observed_contact and not ordinary):
            raise ContractError("OBLIQUE must be exactly the unlabeled observed contact state")
        if self.full_contains_source_to_target and self.rim_held_source_to_target:
            raise ContractError("FULL_CONTAINS and RIM_HELD are exclusive per direction")
        if self.full_contains_target_to_source and self.rim_held_target_to_source:
            raise ContractError("FULL_CONTAINS and RIM_HELD are exclusive per direction")
        if (self.lean_source_to_target or self.lean_target_to_source) and not self.lateral:
            raise ContractError("LEAN_EDGE implies LATERAL")
        if self.lateral and (
            self.support_source_to_target or self.support_target_to_source
        ):
            raise ContractError("LATERAL and SUPPORT normal bands are disjoint")

    def _directed(self, prefix: str, source: str, target: str) -> bool:
        if {source, target} != {self.source, self.target} or source == target:
            raise ContractError("directed pair lookup uses the wrong endpoints")
        suffix = "source_to_target" if source == self.source else "target_to_source"
        return bool(getattr(self, f"{prefix}_{suffix}"))

    def support(self, source: str, target: str) -> bool:
        return self._directed("support", source, target)

    def lean(self, source: str, target: str) -> bool:
        return self._directed("lean", source, target)

    def full_contains(self, source: str, target: str) -> bool:
        return self._directed("full_contains", source, target)

    def rim_held(self, source: str, target: str) -> bool:
        return self._directed("rim_held", source, target)

    def cavity_engaged(self, source: str, target: str) -> bool:
        return self.full_contains(source, target) or self.rim_held(source, target)


@dataclass(frozen=True, slots=True)
class SceneRelations:
    nodes: tuple[NodeRelations, ...]
    pairs: tuple[PairRelations, ...]

    @classmethod
    def build(
        cls,
        nodes: Iterable[NodeRelations],
        pairs: Iterable[PairRelations],
    ) -> "SceneRelations":
        node_rows = tuple(sorted(nodes, key=lambda row: row.object_id.encode("utf-8")))
        pair_rows = tuple(
            sorted(pairs, key=lambda row: (row.source.encode("utf-8"), row.target.encode("utf-8")))
        )
        return cls(node_rows, pair_rows)

    def __post_init__(self) -> None:
        if not 2 <= len(self.nodes) <= 5:
            raise ContractError("relation graph arity must be 2--5")
        ids = tuple(node.object_id for node in self.nodes)
        if ids != tuple(sorted(ids, key=lambda value: value.encode("utf-8"))):
            raise ContractError("relation nodes must be in canonical object-ID order")
        if len(set(ids)) != len(ids):
            raise ContractError("relation node IDs must be unique")
        expected_pairs = tuple(
            (ids[left], ids[right])
            for left in range(len(ids))
            for right in range(left + 1, len(ids))
        )
        actual_pairs = tuple((pair.source, pair.target) for pair in self.pairs)
        if actual_pairs != expected_pairs:
            raise ContractError("relation graph must contain every unordered pair exactly once")
        node_map = self.node_map
        for pair in self.pairs:
            for reference, subject, active in (
                (pair.source, pair.target, pair.lean_source_to_target),
                (pair.target, pair.source, pair.lean_target_to_source),
            ):
                if active and not (
                    node_map[reference].ground
                    and node_map[reference].stable_ground
                    and node_map[subject].ground
                    and node_map[subject].inclined
                    and not node_map[subject].stable_ground
                ):
                    raise ContractError("LEAN_EDGE node evidence is inconsistent")

    @property
    def object_ids(self) -> tuple[str, ...]:
        return tuple(node.object_id for node in self.nodes)

    @property
    def node_map(self) -> dict[str, NodeRelations]:
        return {node.object_id: node for node in self.nodes}

    @property
    def pair_map(self) -> dict[tuple[str, str], PairRelations]:
        return {(pair.source, pair.target): pair for pair in self.pairs}

    def pair(self, left: str, right: str) -> PairRelations:
        if left == right:
            raise ContractError("self-pairs have no relation row")
        key = tuple(sorted((left, right), key=lambda value: value.encode("utf-8")))
        try:
            return self.pair_map[key]  # type: ignore[index]
        except KeyError as exc:
            raise ContractError("unknown relation pair") from exc

    def directed_edges(self, relation: str) -> frozenset[tuple[str, str]]:
        if relation not in {"support", "lean", "full_contains", "rim_held", "cavity_engaged"}:
            raise ContractError("unknown directed relation")
        result: set[tuple[str, str]] = set()
        for pair in self.pairs:
            for source, target in ((pair.source, pair.target), (pair.target, pair.source)):
                if bool(getattr(pair, relation)(source, target)):
                    result.add((source, target))
        return frozenset(result)

    @property
    def observed_edges(self) -> frozenset[frozenset[str]]:
        return frozenset(
            frozenset((pair.source, pair.target))
            for pair in self.pairs
            if pair.observed_contact
        )
