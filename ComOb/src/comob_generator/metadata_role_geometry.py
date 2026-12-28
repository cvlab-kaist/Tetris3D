"""Supplement old height maps with actual triangle side-wall measurements."""
from __future__ import annotations

import numpy as np

from .source_tags import bits

RAY_COUNT = 64
LEVEL_FRACTIONS = (.2, .5, .8)


def canonical_frame(meta, arrays, vertices, faces):
    owner = arrays["cavity_owner"]
    cosine = np.zeros_like(arrays["cavity_height"])
    valid = owner >= 0
    chosen, inv = np.unique(owner[valid], return_inverse=True)
    tri = vertices[faces[chosen]]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cos = np.abs(normals[:, 2]) / np.maximum(np.linalg.norm(normals, axis=1), 1e-30)
    cosine[valid] = cos[inv]
    extent = bits(meta["cavity_frame"]["extent_f64_be_bits"])
    return {"quaternion": [1., 0., 0., 0.], "normal": [0., 0., 1.],
            "minimum": vertices.min(0).tolist(), "extent": extent, "top": meta["cavity_z_span"],
            "orientation_source": "canonical_not_simulation_validated"}, cosine


def section_segments(vertices, faces, z):
    """Intersection segments with a horizontal plane; no convex hull approximation."""
    heights = vertices[:, 2][faces]
    keep = (heights.min(axis=1) < z) & (heights.max(axis=1) > z)
    tri = vertices[faces[keep]]
    if not len(tri):
        return np.empty((0, 2, 2))
    points = np.full((len(tri), 3, 2), np.nan)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = tri[:, i], tri[:, j]
        hit = ((a[:, 2] <= z) & (b[:, 2] > z)) | ((b[:, 2] <= z) & (a[:, 2] > z))
        t = (z - a[hit, 2]) / (b[hit, 2] - a[hit, 2])
        points[hit, i] = a[hit, :2] + t[:, None] * (b[hit, :2] - a[hit, :2])
    valid = np.isfinite(points[:, :, 0])
    good = valid.sum(axis=1) == 2
    return points[good][valid[good]].reshape(-1, 2, 2)


def wall_measurements(meta, arrays, witness, vertices, faces):
    region = np.unpackbits(np.frombuffer(bytes.fromhex(witness["opening_mask_hex"]), dtype=np.uint8), bitorder="little").reshape(64, 64).astype(bool)
    extent = bits(meta["cavity_frame"]["extent_f64_be_bits"])
    minimum = vertices.min(0)
    height = arrays["cavity_height"]
    floor, spill = bits(witness["floor_f64_be_bits"]), bits(witness["spill_f64_be_bits"])
    depth = spill - floor
    col, row = witness["center_cell_xy"]
    center = (np.array([col, row]) + .5) / 64 * extent + minimum[:2]
    # A vase can be much wider below its neck. Restrict rays to this object's
    # bounds, not to the opening radius (which wrongly rejects bulbous vessels).
    corners = np.array([[x, y] for x in (vertices[:, 0].min(), vertices[:, 0].max())
                        for y in (vertices[:, 1].min(), vertices[:, 1].max())])
    max_distance = np.linalg.norm(corners-center, axis=1).max() + 1e-8
    directions = np.c_[np.cos(np.arange(RAY_COUNT)*2*np.pi/RAY_COUNT), np.sin(np.arange(RAY_COUNT)*2*np.pi/RAY_COUNT)]
    coverages, areas = [], []
    for fraction in LEVEL_FRACTIONS:
        segments = section_segments(vertices, faces, minimum[2] + (floor + fraction * depth)*extent)
        if not len(segments):
            coverages.append(0.)
            areas.append(0.)
            continue
        a = segments[:, 0] - center
        edge = segments[:, 1] - segments[:, 0]
        distances = []
        for d in directions:
            denominator = d[0]*edge[:, 1] - d[1]*edge[:, 0]
            ok = np.abs(denominator) > 1e-12
            t = np.full(len(a), np.inf)
            u = np.full(len(a), np.inf)
            t[ok] = (a[ok, 0]*edge[ok, 1] - a[ok, 1]*edge[ok, 0]) / denominator[ok]
            u[ok] = (a[ok, 0]*d[1] - a[ok, 1]*d[0]) / denominator[ok]
            valid = (t > 1e-8) & (t <= max_distance) & (u >= -1e-9) & (u <= 1+1e-9)
            distances.append(float(t[valid].min()) if valid.any() else np.inf)
        distances = np.asarray(distances)
        hits = np.isfinite(distances)
        coverages.append(float(np.mean(hits)))
        # The cross-section estimate is used only for fully enclosed sections.
        areas.append(float(.5*np.sin(2*np.pi/RAY_COUNT)*np.sum(distances*np.roll(distances, 1))) if hits.all() else 0.)
    box_volume = float(np.prod(meta["geometry"]["extent_xyz_normalized"]))
    visible_capacity = float(np.maximum(0, spill-height[region]).sum() / 4096 * extent**3)
    center_free = bool(height[row, col] < floor+.2*depth)
    interior_capacity = float(np.dot(areas, [.35, .3, .35]) * depth * extent) if center_free and min(coverages) == 1 else 0.
    capacity = max(visible_capacity, interior_capacity)
    return {"wall_coverage_by_height": coverages, "wall_coverage_min": min(coverages),
            "wall_ray_count": RAY_COUNT, "wall_height_fractions": list(LEVEL_FRACTIONS),
            "free_floor_fraction": float(np.mean(height[region] < floor+.2*depth)),
            "visible_capacity_normalized": visible_capacity, "section_capacity_estimate_normalized": interior_capacity,
            "section_areas_normalized": areas, "ray_origin_above_floor": center_free,
            "capacity_normalized": capacity, "capacity_bbox_fraction": capacity / max(box_volume, 1e-12),
            "method": "original_triangle_horizontal_sections"}
