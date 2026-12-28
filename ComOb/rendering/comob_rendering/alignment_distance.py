"""Strict full-set distance fallback for quantization-boundary rejections."""
import numpy as np
from mathutils.kdtree import KDTree


def bidirectional_vertices_within(left, right, tolerance):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1:] != (3,)
            or right.shape[1:] != (3,) or not len(left) or not len(right)
            or not np.isfinite(left).all() or not np.isfinite(right).all()
            or not np.isfinite(tolerance) or tolerance <= 0):
        return False
    maximum_squared = tolerance * tolerance
    for source, reference in ((left, right), (right, left)):
        tree = KDTree(len(reference))
        for index, point in enumerate(reference):
            tree.insert(point, index)
        tree.balance()
        for point in source:
            _, index, _ = tree.find(point)
            # KDTree's float32 distance is only a search aid. The acceptance
            # test uses original float64 coordinates and the existing bound.
            delta = point - reference[index]
            if float(delta @ delta) > maximum_squared:
                return False
    return True
