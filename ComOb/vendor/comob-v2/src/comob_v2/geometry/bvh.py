"""Deterministic exact AABB hierarchy and complete paired traversal."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
from itertools import product
from typing import Iterable

from comob_v2.contracts.errors import ContractError
from comob_v2.geometry.exact import AABB, Triangle


BVH_LEAF_SIZE = 8


class CandidateLimitError(ContractError):
    """Fail-closed candidate-cap exhaustion."""


@dataclass(frozen=True, slots=True)
class BVHNode:
    node_id: int
    aabb: AABB
    minimum_face_id: int
    face_ids: tuple[int, ...]
    left_id: int | None = None
    right_id: int | None = None

    @property
    def is_leaf(self) -> bool:
        return self.left_id is None


@dataclass(frozen=True, slots=True)
class DeterministicBVH:
    triangles: tuple[Triangle, ...]
    nodes: tuple[BVHNode, ...]

    @classmethod
    def build(cls, triangles: Iterable[Triangle]) -> "DeterministicBVH":
        rows = tuple(sorted(triangles, key=lambda triangle: triangle.face_id))
        if not rows:
            raise ContractError("BVH needs at least one triangle")
        if len({triangle.face_id for triangle in rows}) != len(rows):
            raise ContractError("BVH triangle face IDs must be unique")
        by_face = {triangle.face_id: triangle for triangle in rows}
        mutable: list[BVHNode | None] = []

        def build_node(face_ids: tuple[int, ...]) -> int:
            node_id = len(mutable)
            mutable.append(None)
            boxes = tuple(by_face[face_id].aabb for face_id in face_ids)
            box = AABB.union(boxes)
            if len(face_ids) <= BVH_LEAF_SIZE:
                mutable[node_id] = BVHNode(
                    node_id, box, min(face_ids), tuple(sorted(face_ids))
                )
                return node_id
            centroids = {face_id: by_face[face_id].centroid for face_id in face_ids}
            ranges = tuple(
                max(centroids[face_id][axis] for face_id in face_ids)
                - min(centroids[face_id][axis] for face_id in face_ids)
                for axis in range(3)
            )
            largest = max(ranges)
            axis = next(index for index, value in enumerate(ranges) if value == largest)
            ordered = tuple(
                sorted(face_ids, key=lambda face_id: (centroids[face_id][axis], face_id))
            )
            split = len(ordered) // 2
            left_id = build_node(ordered[:split])
            right_id = build_node(ordered[split:])
            mutable[node_id] = BVHNode(
                node_id,
                box,
                min(face_ids),
                (),
                left_id,
                right_id,
            )
            return node_id

        root_id = build_node(tuple(triangle.face_id for triangle in rows))
        if root_id != 0 or any(node is None for node in mutable):
            raise ContractError("BVH preorder construction failed")
        return cls(rows, tuple(mutable))  # type: ignore[arg-type]

    @property
    def by_face_id(self) -> dict[int, Triangle]:
        return {triangle.face_id: triangle for triangle in self.triangles}


def enumerate_triangle_pairs(
    first: DeterministicBVH,
    second: DeterministicBVH,
    *,
    maximum_squared_distance: Fraction,
    candidate_limit: int,
) -> tuple[tuple[int, int], ...]:
    """Enumerate every below-threshold leaf pair in the approved total order.

    Reaching ``candidate_limit`` is failure, so a successful result contains at
    most ``candidate_limit - 1`` pairs and an exhausted heap proves completeness.
    """

    if maximum_squared_distance < 0 or candidate_limit <= 0:
        raise ContractError("invalid BVH traversal threshold or cap")

    def key(left_id: int, right_id: int) -> tuple[Fraction, int, int, int, int]:
        left = first.nodes[left_id]
        right = second.nodes[right_id]
        return (
            left.aabb.squared_distance(right.aabb),
            left.minimum_face_id,
            right.minimum_face_id,
            left.node_id,
            right.node_id,
        )

    queue: list[tuple[tuple[Fraction, int, int, int, int], int, int]] = []
    heapq.heappush(queue, (key(0, 0), 0, 0))
    emitted: list[tuple[int, int]] = []
    first_faces = first.by_face_id
    second_faces = second.by_face_id
    while queue:
        pair_key, left_id, right_id = heapq.heappop(queue)
        if pair_key[0] > maximum_squared_distance:
            continue
        left = first.nodes[left_id]
        right = second.nodes[right_id]
        if left.is_leaf and right.is_leaf:
            leaf_pairs = sorted(product(left.face_ids, right.face_ids))
            for face_a, face_b in leaf_pairs:
                if (
                    first_faces[face_a].aabb.squared_distance(second_faces[face_b].aabb)
                    <= maximum_squared_distance
                ):
                    emitted.append((face_a, face_b))
                    if len(emitted) >= candidate_limit:
                        raise CandidateLimitError("triangle_candidates_truncated")
            continue
        children_a = (
            (left.node_id,)
            if left.is_leaf
            else (left.left_id, left.right_id)
        )
        children_b = (
            (right.node_id,)
            if right.is_leaf
            else (right.left_id, right.right_id)
        )
        child_pairs = sorted(
            (
                (key(child_a, child_b), child_a, child_b)
                for child_a, child_b in product(children_a, children_b)
            ),
            key=lambda row: row[0],
        )
        for child in child_pairs:
            if child[0][0] <= maximum_squared_distance:
                heapq.heappush(queue, child)
    return tuple(emitted)
