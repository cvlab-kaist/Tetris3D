"""Requested-label-independent five-way primary classifier."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

from comob_v2.contracts.errors import ContractError
from comob_v2.interactions.relations import SceneRelations


PRIMARY_ORDER = ("leaning", "stacking", "containing", "touching", "piled")


def _only_ground(scene: SceneRelations, object_id: str) -> bool:
    return all(node.ground == (node.object_id == object_id) for node in scene.nodes)


def _no_directed(scene: SceneRelations, relation: str) -> bool:
    return not scene.directed_edges(relation)


def _touching(scene: SceneRelations) -> bool:
    if len(scene.nodes) != 2:
        return False
    pair = scene.pairs[0]
    return (
        all(node.ground and node.stable_ground for node in scene.nodes)
        and pair.observed_contact
        and pair.lateral
        and _no_directed(scene, "support")
        and _no_directed(scene, "lean")
        and _no_directed(scene, "cavity_engaged")
    )


def _leaning(scene: SceneRelations) -> bool:
    if len(scene.nodes) != 2:
        return False
    if not _no_directed(scene, "support") or not _no_directed(scene, "cavity_engaged"):
        return False
    lean_edges = scene.directed_edges("lean")
    if len(lean_edges) != 1:
        return False
    reference, subject = next(iter(lean_edges))
    nodes = scene.node_map
    return (
        nodes[reference].ground
        and nodes[reference].stable_ground
        and nodes[subject].ground
        and nodes[subject].inclined
        and not nodes[subject].stable_ground
    )


def _path_edges(order: tuple[str, ...]) -> frozenset[tuple[str, str]]:
    return frozenset(zip(order[:-1], order[1:], strict=True))


def _path_observed(order: tuple[str, ...]) -> frozenset[frozenset[str]]:
    return frozenset(
        frozenset((source, target)) for source, target in _path_edges(order)
    )


def _stack_orders(scene: SceneRelations) -> tuple[tuple[str, ...], ...]:
    if not 2 <= len(scene.nodes) <= 5:
        return ()
    if not _no_directed(scene, "lean") or not _no_directed(scene, "cavity_engaged"):
        return ()
    support = scene.directed_edges("support")
    nodes = scene.node_map
    matches: list[tuple[str, ...]] = []
    for order in permutations(scene.object_ids):
        if not _only_ground(scene, order[0]):
            continue
        if not nodes[order[0]].stable_ground:
            continue
        if support != _path_edges(order):
            continue
        if scene.observed_edges != _path_observed(order):
            continue
        matches.append(order)
    return tuple(matches)


def _stacking(scene: SceneRelations) -> bool:
    return bool(_stack_orders(scene))


def _containing_containers(scene: SceneRelations) -> tuple[str, ...]:
    if not 2 <= len(scene.nodes) <= 5 or not _no_directed(scene, "lean"):
        return ()
    support = scene.directed_edges("support")
    cavity = scene.directed_edges("cavity_engaged")
    matches: list[str] = []
    for container in scene.object_ids:
        if not _only_ground(scene, container):
            continue
        payloads = tuple(node for node in scene.object_ids if node != container)
        required = frozenset((container, payload) for payload in payloads)
        if cavity != required:
            continue
        # Multiple payloads may touch each other.  Containment is decided per
        # payload against the same grounded container; payload-payload contact
        # is neither required nor disqualifying.
        if any(source != container or target not in payloads for source, target in support):
            continue
        matches.append(container)
    return tuple(matches)


def _containing(scene: SceneRelations) -> bool:
    return bool(_containing_containers(scene))


def _undirected_connected(nodes: tuple[str, ...], edges: frozenset[frozenset[str]]) -> bool:
    reached = {nodes[0]}
    changed = True
    while changed:
        changed = False
        for edge in edges:
            if reached.intersection(edge) and not edge.issubset(reached):
                reached.update(edge)
                changed = True
    return reached == set(nodes)


def _acyclic(nodes: tuple[str, ...], edges: frozenset[tuple[str, str]]) -> bool:
    outgoing = {node: set() for node in nodes}
    indegree = {node: 0 for node in nodes}
    for source, target in edges:
        outgoing[source].add(target)
        indegree[target] += 1
    ready = sorted(node for node in nodes if indegree[node] == 0)
    visited = 0
    while ready:
        node = ready.pop(0)
        visited += 1
        for target in sorted(outgoing[node]):
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort()
    return visited == len(nodes)


def _reachable_from_ground(scene: SceneRelations, support: frozenset[tuple[str, str]]) -> bool:
    reached = {node.object_id for node in scene.nodes if node.ground}
    if not reached:
        return False
    changed = True
    while changed:
        changed = False
        for source, target in support:
            if source in reached and target not in reached:
                reached.add(target)
                changed = True
    return all(node.ground or node.object_id in reached for node in scene.nodes)


def _clean_support_path(scene: SceneRelations) -> bool:
    support = scene.directed_edges("support")
    return any(
        support == _path_edges(order) and scene.observed_edges == _path_observed(order)
        for order in permutations(scene.object_ids)
    )


def _piled(scene: SceneRelations) -> bool:
    if not 3 <= len(scene.nodes) <= 5:
        return False
    if not _no_directed(scene, "cavity_engaged"):
        return False
    support = scene.directed_edges("support")
    return (
        bool(support)
        and any(not node.ground for node in scene.nodes)
        and _undirected_connected(scene.object_ids, scene.observed_edges)
        and _acyclic(scene.object_ids, support)
        and _reachable_from_ground(scene, support)
        and not _clean_support_path(scene)
        and not _stacking(scene)
    )


MATCHERS = {
    "leaning": _leaning,
    "stacking": _stacking,
    "containing": _containing,
    "touching": _touching,
    "piled": _piled,
}


def matching_primary_predicates(scene: SceneRelations) -> tuple[str, ...]:
    """Evaluate every primary matcher; builder/request intent is not accepted."""

    return tuple(name for name in PRIMARY_ORDER if MATCHERS[name](scene))


@dataclass(frozen=True, slots=True)
class Classification:
    primary: str | None
    matches: tuple[str, ...]
    rejection_code: str | None


def classify_relations(scene: SceneRelations) -> Classification:
    matches = matching_primary_predicates(scene)
    if len(matches) == 1:
        return Classification(matches[0], matches, None)
    if not matches:
        return Classification(None, (), "interaction_unclassified")
    return Classification(None, matches, "interaction_ambiguous")


def require_requested_classification(scene: SceneRelations, requested: str) -> str:
    if requested not in MATCHERS:
        raise ContractError("unknown requested primary interaction")
    classification = classify_relations(scene)
    if classification.rejection_code is not None:
        raise ContractError(classification.rejection_code)
    if classification.primary != requested:
        raise ContractError("requested_interaction_collapsed")
    return requested
