"""Object-sized openings in perforated baskets, independent of label decisions."""
from __future__ import annotations

import numpy as np

from .metadata_role_geometry import section_segments, RAY_COUNT, LEVEL_FRACTIONS
from .source_tags import bits


def longest_gap(hits):
    if not hits.any():
        return len(hits)
    if hits.all():
        return 0
    longest = current = 0
    for hit in np.r_[hits, hits]:
        current = 0 if hit else current + 1
        longest = max(longest, current)
    return min(longest, len(hits))


def measure_gaps(meta, arrays, witness, vertices, faces):
    extent = bits(meta["cavity_frame"]["extent_f64_be_bits"])
    minimum = vertices.min(0)
    floor, depth = bits(witness["floor_f64_be_bits"]), bits(witness["depth_f64_be_bits"])
    col, row = witness["center_cell_xy"]
    center = (np.array([col, row]) + .5) / 64 * extent + minimum[:2]
    diameter = 2 * bits(witness["aperture_inradius_f64_be_bits"]) * extent
    directions = np.c_[np.cos(np.arange(RAY_COUNT)*2*np.pi/RAY_COUNT), np.sin(np.arange(RAY_COUNT)*2*np.pi/RAY_COUNT)]
    gaps, angles = [], []
    for fraction in LEVEL_FRACTIONS:
        segments = section_segments(vertices, faces, minimum[2] + (floor + fraction * depth)*extent)
        distances = []
        a = segments[:, 0] - center
        edge = segments[:, 1] - segments[:, 0]
        for d in directions:
            denominator = d[0]*edge[:, 1] - d[1]*edge[:, 0]
            ok = np.abs(denominator) > 1e-12
            t, u = np.full(len(a), np.inf), np.full(len(a), np.inf)
            t[ok] = (a[ok, 0]*edge[ok, 1] - a[ok, 1]*edge[ok, 0]) / denominator[ok]
            u[ok] = (a[ok, 0]*d[1] - a[ok, 1]*d[0]) / denominator[ok]
            valid = (t > 1e-8) & (u >= -1e-9) & (u <= 1+1e-9)
            distances.append(float(t[valid].min()) if valid.any() else np.inf)
        distances = np.asarray(distances)
        hits = np.isfinite(distances)
        run = longest_gap(hits)
        angle = min(np.pi, (run+1)*2*np.pi/RAY_COUNT) if run else 0.
        # A one-ray margin accounts for the angular discretization. This is a
        # directional gap estimate; later scene sampling must compare object size.
        radius = float(np.median(distances[hits])) if hits.any() else float(np.ptp(vertices, axis=0)[:2].max())
        gaps.append(float(2*radius*np.sin(angle/2)))
        angles.append(float(np.degrees(angle)))
    return {"side_gap_width_by_height_normalized": gaps, "side_gap_angle_by_height_degrees": angles,
            "side_gap_width_normalized_max": max(gaps), "side_gap_to_aperture_max": max(gaps)/max(diameter, 1e-12),
            "gap_measurement_method": "64_direction_section_gaps_with_one_ray_margin"}
