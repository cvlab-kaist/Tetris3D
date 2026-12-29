"""Morton-sorted bounding volume hierarchy for dense previous-object meshes.

Keep the native float64 point-triangle kernel and its source/face tie order.
The hierarchy rejects only boxes farther than the 10/64 broad-phase bound
or the incumbent. The SS active band is 2/15, strictly inside that bound.
"""
import numpy as np
from numba import njit

from ..utils.slat_surface_field_numba_geometry import _closest_point_triangle_compiled, _positive_down

LEAF = 8


@njit(cache=True)
def _spread(code):
    n = code & 0x3ff
    n = (n | (n << 16)) & 0x30000ff
    n = (n | (n << 8)) & 0x300f00f
    n = (n | (n << 4)) & 0x30c30c3
    return (n | (n << 2)) & 0x9249249


@njit(cache=True)
def _codes(tri):
    result = np.zeros(len(tri), dtype=np.int64)
    for i in range(len(tri)):
        for d in range(3):
            center = (tri[i, 0, d] + tri[i, 1, d] + tri[i, 2, d]) / 3.
            key = min(1023, max(0, int((center + .75) * (1024. / 1.5))))
            result[i] |= _spread(key) << d
    return result


@njit(cache=True)
def _bounds(tri, order):
    first = 1
    while first * LEAF < len(tri):
        first *= 2
    lo = np.full((first * 2, 3), np.inf)
    hi = np.full((first * 2, 3), -np.inf)
    for j in range(len(tri)):
        leaf = first + j // LEAF
        for k in range(3):
            for d in range(3):
                value = tri[order[j], k, d] * 64.
                lo[leaf, d] = min(lo[leaf, d], value)
                hi[leaf, d] = max(hi[leaf, d], value)
    for node in range(first - 1, 0, -1):
        for d in range(3):
            lo[node, d] = min(lo[2 * node, d], lo[2 * node + 1, d])
            hi[node, d] = max(hi[2 * node, d], hi[2 * node + 1, d])
    return first, lo, hi


@njit(cache=True)
def _lower(point, lo, hi, node):
    total = 0.
    for d in range(3):
        q = point[d] * 64.
        gap = _positive_down(max(0., lo[node, d] - q, q - hi[node, d]))
        total = _positive_down(total + _positive_down(gap * gap))
    return total


@njit(cache=True)
def _query(points, tri, sources, faces):
    order = np.argsort(_codes(tri))
    first, lo, hi = _bounds(tri, order)
    dist = np.full(len(points), np.inf)
    winners = np.full(len(points), -1, dtype=np.int64)
    nearest = np.zeros((len(points), 3))
    stack = np.empty(64, dtype=np.int64)
    tests = 0
    for row in range(len(points)):
        query = points[row]
        stack[0] = 1
        size = 1
        while size:
            size -= 1
            node = stack[size]
            if _lower(query, lo, hi, node) > min(100., dist[row] * 4096. + 1.e-9):
                continue
            if node < first:
                left, right = 2 * node, 2 * node + 1
                if _lower(query, lo, hi, left) < _lower(query, lo, hi, right):
                    left, right = right, left
                stack[size], stack[size + 1] = left, right
                size += 2
                continue
            start = (node - first) * LEAF
            for j in range(start, min(start + LEAF, len(tri))):
                face = order[j]
                point, d2, status = _closest_point_triangle_compiled(query, tri[face])
                tests += 1
                if status:
                    raise ValueError('invalid closest-point query')
                prev = winners[row]
                if d2 < dist[row] or (d2 == dist[row] and (
                        prev < 0 or sources[face] < sources[prev] or
                        (sources[face] == sources[prev] and faces[face] < faces[prev]))):
                    dist[row] = d2
                    winners[row] = face
                    nearest[row] = point
    return dist, winners, nearest, tests


def query_bvh(points, prepared):
    """Return the exact closest point inside the SS band, independent of traversal order."""
    return _query(points, prepared.triangles, prepared.source_ordinals, prepared.face_indices)
