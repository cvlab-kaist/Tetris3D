"""Source-surface support and deep-container policy, independent of convex hulls."""
from __future__ import annotations

import math
import struct
import numpy as np
from scipy import ndimage

from comob_v2.tags.essential import _rotation_matrix
from comob_v2.tags.surface_cavity import _raster_top_surface

POLICY = "source-surface-quality-v2"


def surface_samples(vertices, faces, count=2048):
    """Deterministic area-weighted samples, independent of tessellation density."""
    triangles = np.asarray(vertices)[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    cdf = np.cumsum(areas)
    indices = np.searchsorted(cdf, (np.arange(count) + .5) / count * cdf[-1])
    rng = np.random.default_rng(7193)
    uv = rng.random((count, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    tri = triangles[indices]
    return tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])


def bits(value):
    return struct.unpack(">d", bytes.fromhex(value))[0]


def _quaternion(normal):
    normal = np.asarray(normal, dtype=float)
    if normal[2] < -1 + 1e-10:
        return [0., 1., 0., 0.]
    q = np.r_[1 + normal[2], np.cross(normal, [0., 0., 1.])]
    return (q / np.linalg.norm(q)).tolist()


def _rectangle(mask):
    """Largest axis-aligned rectangle containing only supported raster cells."""
    heights = np.zeros(mask.shape[1], dtype=int)
    best = (0, None)
    for row, values in enumerate(mask):
        heights = (heights + 1) * values
        stack = []
        for col, height in enumerate(np.r_[heights, 0]):
            start = col
            while stack and stack[-1][1] > height:
                left, old = stack.pop()
                area = int(old * (col - left))
                if area > best[0]:
                    best = area, (left, row + 1 - old, col, row + 1)
                start = left
            if not stack or stack[-1][1] < height:
                stack.append((start, height))
    return best[1]


def stack_provider(vertices, faces, stable, config):
    """Require an exposed, broad, flat source patch in a stable orientation.

    A raster cell belongs to the actual top triangle, never a hull face. The
    placement polygon is inscribed in the measured patch, so it cannot bridge
    a hole or the gap between disconnected feet/rim segments.
    """
    vertices = np.asarray(vertices, dtype=float)
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-30)
    stable_ups = [_rotation_matrix(tuple(w["final_quaternion_wxyz"]))[2]
                  for w in stable.get("witnesses", [])]
    directions = []
    # Area-weighted bins prevent a densely tessellated curved object from
    # acquiring a 'large plane' just by having many tiny triangles.
    for up in stable_ups:
        aligned = np.abs(normals @ up) >= math.cos(math.radians(12))
        n = normals[aligned].copy()
        n[(n @ up) < 0] *= -1
        if not len(n):
            continue
        keys, inverse = np.unique(np.round(n / .05).astype(int), axis=0, return_inverse=True)
        weights = np.bincount(inverse, weights=lengths[aligned])
        for index in np.argsort(-weights)[:4]:
            normal = np.sum(n[inverse == index] * lengths[aligned][inverse == index, None], axis=0)
            normal /= np.linalg.norm(normal)
            if all(normal @ other < .999 for other in directions):
                directions.append(normal)
    witnesses = []
    rejected = {"too_small": 0, "holes": 0, "not_exposed": 0}
    for normal in directions[:6]:
        quaternion = _quaternion(normal)
        rotation = _rotation_matrix(tuple(quaternion))
        points = vertices @ rotation.T
        minimum = points.min(0)
        extent = float(np.ptp(points, axis=0).max())
        normalized = (points - minimum) / extent
        # Use every original triangle, including faces omitted by the old
        # detector's 65k-face sampling. This is a bounded 64 x 64 raster.
        height, owner = _raster_top_surface(normalized, faces)
        occupied = np.isfinite(height)
        valid = owner >= 0
        aligned = np.zeros_like(valid)
        aligned[valid] = np.abs(normals[owner[valid]] @ normal) >= math.cos(math.radians(config["normal_degrees_max"]))
        top = float(normalized[:, 2].max())
        band = config["plane_band_fraction"] / extent
        near_top = occupied & aligned & (height >= top - config["top_band_fraction"] / extent)
        if not near_top.any():
            rejected["not_exposed"] += 1
            continue
        # Separate elevations; coplanar regions cannot be connected through
        # a curved slope or through a vertical step.
        levels = np.unique(np.round(height[near_top] / (2 * band)).astype(int))
        levels = sorted(levels, key=lambda k: -np.count_nonzero(near_top & (np.abs(height - k * 2 * band) <= band)))
        for level in levels[:4]:
            plane = float(np.median(height[near_top & (np.abs(height - level * 2 * band) <= band)]))
            mask = near_top & (np.abs(height - plane) <= band)
            labels, count = ndimage.label(mask)
            for component in range(1, count + 1):
                region = labels == component
                cells = int(region.sum())
                if cells < config["area_footprint_fraction_min"] * occupied.sum():
                    rejected["too_small"] += 1
                    continue
                filled = ndimage.binary_fill_holes(region)
                if (filled.sum() - cells) / max(1, filled.sum()) > config["hole_fraction_max"]:
                    rejected["holes"] += 1
                    continue
                rectangle = _rectangle(region)
                x0, y0, x1, y1 = rectangle
                # Half a cell inset avoids claiming unmeasured triangle edges.
                x0, y0, x1, y1 = x0 + .5, y0 + .5, x1 - .5, y1 - .5
                width, depth = (x1 - x0) / 64 * extent, (y1 - y0) / 64 * extent
                area = width * depth
                if min(width, depth) < config["usable_width_fraction_min"] or area < config["usable_area_min"]:
                    rejected["too_small"] += 1
                    continue
                polygon = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) / 64
                polygon = (np.c_[polygon, np.full(4, plane)] * extent + minimum) @ rotation
                square_side = min(x1-x0, y1-y0)
                square_xy = np.array([[x0,y0],[x0+square_side,y0],
                    [x0+square_side,y0+square_side],[x0,y0+square_side]]) / 64
                square = (np.c_[square_xy, np.full(4,plane)] * extent + minimum) @ rotation
                region_id = 'source-support-' + str(len(witnesses))
                witnesses.append({"orientation_quaternion_wxyz": quaternion,
                    "region_id": region_id, "physical_group_id": region_id,
                    "support_square_polygon_normalized": square.tolist(),
                    "sample_frame": {"quaternion": quaternion, "extent": extent, "minimum": minimum.tolist()},
                    "usable_sample_cells": np.flatnonzero(region).tolist(),
                    "usable_sample_heights": height[region].tolist(),
                    "usable_sample_headroom": [-1.] * cells,
                    "normal_object": normal.tolist(), "contact_origin_normalized": polygon.mean(0).tolist(),
                    "support_polygon_normalized": polygon.tolist(), "local_extent_normalized": min(width, depth),
                    "area_score_normalized": area, "region_area_normalized": cells / 4096 * extent**2,
                    "region_face_count": int(len(np.unique(owner[region]))),
                    "region_normal_cosine_min": math.cos(math.radians(config["normal_degrees_max"])),
                    "region_plane_band_fraction": config["plane_band_fraction"],
                    "hole_fraction": float((filled.sum() - cells) / max(1, filled.sum())),
                    "source_support_cells": cells, "geometry": "original_surface", "policy": POLICY})
    witnesses.sort(key=lambda w: -w["area_score_normalized"])
    witnesses = witnesses[:6]
    return {"eligible": bool(witnesses), "witnesses": witnesses, "policy": POLICY,
            "reason": None if witnesses else "no_broad_exposed_planar_source_support",
            "rejected_candidates": rejected, "thresholds": config}


def deep_containers(tag, vertices, config):
    height = float(np.ptp(vertices, axis=0)[2])
    kept, rejected = [], []
    for witness in tag.get("witnesses", []):
        extent = bits(witness["frame"]["extent_f64_be_bits"])
        depth = bits(witness["depth_f64_be_bits"]) * extent
        diameter = 2 * bits(witness["aperture_inradius_f64_be_bits"]) * extent
        measurements = {"depth_normalized": depth,
                        "depth_to_object_height": depth / max(height, 1e-12),
                        "depth_to_aperture_diameter": depth / max(diameter, 1e-12)}
        passing = (depth >= config["depth_normalized_min"]
                   and measurements["depth_to_object_height"] >= config["depth_object_height_fraction_min"]
                   and measurements["depth_to_aperture_diameter"] >= config["depth_aperture_fraction_min"])
        if passing:
            kept.append({**witness, "source_quality": {"policy": POLICY, **measurements}})
        else:
            rejected.append({"candidate_id": witness["candidate_id"], **measurements})
    return {**tag, "eligible": bool(kept), "witnesses": kept, "policy": POLICY,
            "reason": None if kept else "no_deep_enclosed_source_cavity",
            "rejected_shallow_candidates": rejected, "thresholds": config}


def refine(evaluated, vertices, faces, config):
    policy = config["source_geometry"]
    evaluated["stack_provider"] = stack_provider(vertices, faces, evaluated["stable_standing"], policy["stack_provider"])
    evaluated["can_contain"] = deep_containers(evaluated["can_contain"], vertices, policy["can_contain"])
    return evaluated
