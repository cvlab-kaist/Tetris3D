"""Correctness-first authoritative geometry reference implementation."""

from comob_v2.geometry.bvh import (
    CandidateLimitError,
    DeterministicBVH,
    enumerate_triangle_pairs,
)
from comob_v2.geometry.authority import MeshSnapshotAuthority, mesh_snapshot_digest
from comob_v2.geometry.exact import (
    AABB,
    Point2,
    Point3,
    Triangle,
    as_fraction,
    as_point2,
    as_point3,
    materialize_world_point,
    orient2d,
    orient3d,
)
from comob_v2.geometry.triangles import (
    TriangleDistance,
    TriangleIntersection,
    TriangleIntersectionKind,
    classify_triangle_intersection,
    triangle_distance,
)
from comob_v2.geometry.winding import (
    WindingClassification,
    WindingResult,
    classify_winding,
    generalized_winding_number,
)

__all__ = [
    "AABB",
    "CandidateLimitError",
    "DeterministicBVH",
    "MeshSnapshotAuthority",
    "Point2",
    "Point3",
    "Triangle",
    "TriangleDistance",
    "TriangleIntersection",
    "TriangleIntersectionKind",
    "WindingClassification",
    "WindingResult",
    "as_fraction",
    "as_point2",
    "as_point3",
    "classify_triangle_intersection",
    "classify_winding",
    "enumerate_triangle_pairs",
    "generalized_winding_number",
    "materialize_world_point",
    "mesh_snapshot_digest",
    "orient2d",
    "orient3d",
    "triangle_distance",
]
