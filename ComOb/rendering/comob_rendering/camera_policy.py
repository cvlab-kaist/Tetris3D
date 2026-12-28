"""Deterministic target-specific camera candidate generation."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


class CameraPolicyError(ValueError):
    """Raised when a camera policy or generated pose violates the contract."""


def _seed(scene_id: str, target_id: str, policy_version: str, run_seed: int) -> int:
    payload = (
        f"{policy_version}\0{run_seed}\0{scene_id}\0{target_id}".encode("utf-8")
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _intrinsics(resolution: int, fov_degrees: float) -> np.ndarray:
    if resolution <= 0 or not 0.0 < fov_degrees < 180.0:
        raise CameraPolicyError("invalid resolution/FoV")
    focal = (resolution / 2.0) / math.tan(math.radians(fov_degrees) / 2.0)
    return np.asarray(
        (
            (focal, 0.0, resolution / 2.0),
            (0.0, focal, resolution / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )


def _cam2world(position: np.ndarray, look_at: np.ndarray) -> np.ndarray:
    backward = position - look_at
    distance = float(np.linalg.norm(backward))
    if not np.isfinite(distance) or distance <= 1.0e-8:
        raise CameraPolicyError("camera position and look-at are degenerate")
    backward /= distance
    right = np.cross(-backward, np.asarray((0.0, 0.0, 1.0)))
    right_norm = float(np.linalg.norm(right))
    if right_norm <= 1.0e-8:
        raise CameraPolicyError("camera is too close to the world-up singularity")
    right /= right_norm
    up = np.cross(right, -backward)
    result = np.eye(4, dtype=np.float64)
    result[:3, 0] = right
    result[:3, 1] = up
    result[:3, 2] = backward
    result[:3, 3] = position
    gram_error = float(np.max(np.abs(result[:3, :3].T @ result[:3, :3] - np.eye(3))))
    if gram_error > 1.0e-10 or float(np.linalg.det(result[:3, :3])) < 0.999999:
        raise CameraPolicyError("generated camera rotation is not rigid")
    return result


def sample_target_candidates(
    *,
    scene_id: str,
    target_id: str,
    target_bounds_render: np.ndarray,
    floor_value_render: float,
    policy: dict[str, Any],
    run_seed: int,
    framing_bounds_render: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate a deterministic full candidate stream for one target.

    Batch size is intentionally absent from the RNG identity. Runtime code may consume
    this stream in any batch size without changing the candidate matrices.
    """

    if framing_bounds_render is not None:
        actual = np.asarray(target_bounds_render, dtype=np.float64)
        if actual.shape != (2, 3) or not np.isfinite(actual).all() or np.any(actual[1] <= actual[0]):
            raise CameraPolicyError('Invalid actual target bounds')
        result = sample_target_candidates(scene_id=scene_id, target_id=target_id,
            target_bounds_render=framing_bounds_render, floor_value_render=floor_value_render,
            policy=policy, run_seed=run_seed)
        center = actual.mean(axis=0)
        radius = float(np.linalg.norm(actual[1]-center))
        result['framing_bounds_render'] = result['target_bounds_render']
        result['framing_center_render'] = result['target_center_render']
        result['target_bounds_render'] = actual.tolist()
        result['target_center_render'] = center.tolist()
        result['framing_scope'] = 'complete_scene'
        for view in result['candidates']:
            view['framing_orbit_radius'] = view['radius']
            view['framing_radius_hyperparameter'] = view['radius_hyperparameter']
            view['target_radius'] = radius
            view['radius'] = float(np.linalg.norm(np.asarray(view['camera_position_render'])-center))
            view['radius_target_multiple'] = view['radius']/radius
        return result
    if policy.get('elevation_mixture'):
        mixture = policy['elevation_mixture']
        common = dict(scene_id=scene_id, target_id=target_id,
                      target_bounds_render=target_bounds_render,
                      floor_value_render=floor_value_render, run_seed=run_seed)
        base = {k: v for k, v in policy.items() if k != 'elevation_mixture'}
        high = sample_target_candidates(**common, policy={**base,
            'elevation_range_degrees': mixture['main_range_degrees']})
        low = sample_target_candidates(**common, policy={**base,
            'elevation_range_degrees': mixture['low_range_degrees']})
        count = len(high['candidates'])
        low_count = round(count * mixture['low_candidate_fraction'])
        order = sorted(range(count), key=lambda i: hashlib.sha256(
            f'elevation-mixture:{run_seed}:{scene_id}:{target_id}:{i}'.encode()).digest())
        indices = set(order[:low_count])
        high['candidates'] = [dict((low if i in indices else high)['candidates'][i],
            elevation_component='low' if i in indices else 'main') for i in range(count)]
        high['sampling'] = 'deterministic-elevation-mixture'
        high['elevation_mixture'] = mixture
        high['low_elevation_candidate_count'] = low_count
        high['generation_attempt_count'] += low['generation_attempt_count']
        return high
    bounds = np.asarray(target_bounds_render, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise CameraPolicyError("target bounds must be finite [2,3]")
    extent = bounds[1] - bounds[0]
    if np.any(extent <= 0.0):
        raise CameraPolicyError("target bounds must have positive extent")
    center = (bounds[0] + bounds[1]) / 2.0

    resolution = int(policy["resolution"])
    count = int(policy["candidate_count"])
    azimuth_bins = int(policy.get("azimuth_bins", 0))
    elevation_bins = int(policy.get("elevation_bins", 0))
    radii = np.asarray(policy["radius_hyperparameters"], dtype=np.float64)
    elevation = np.asarray(policy["elevation_range_degrees"], dtype=np.float64)
    fov = np.asarray(policy["fov_range_degrees"], dtype=np.float64)
    radius_jitter = float(policy.get("radius_jitter_fraction", 0.0))
    look_jitter = float(policy.get("look_at_jitter_fraction", 0.0))
    camera_floor_margin = float(policy.get("camera_floor_margin", 0.0))
    version = str(policy["policy_version"])
    if (
        count < 1
        or radii.ndim != 1
        or len(radii) < 1
        or np.any(~np.isfinite(radii))
        or np.any(radii <= 0.0)
        or elevation.shape != (2,)
        or fov.shape != (2,)
        or not elevation[0] < elevation[1]
        or not 0.0 < fov[0] < fov[1] < 180.0
        or radius_jitter < 0.0
        or look_jitter < 0.0
    ):
        raise CameraPolicyError("invalid camera candidate policy")
    stratified = azimuth_bins > 0 or elevation_bins > 0
    if stratified and (
        azimuth_bins < 1
        or elevation_bins < 1
        or count != azimuth_bins * elevation_bins
    ):
        raise CameraPolicyError(
            "stratified candidate_count must equal azimuth_bins * elevation_bins"
        )

    seed = _seed(scene_id, target_id, version, run_seed)
    rng = np.random.default_rng(seed)
    target_scale = float(np.max(extent))
    # Frame every target the same, whatever its size in the scene. The scene is
    # normalised as a whole, so a small object stays small: at a fixed absolute
    # distance the measured frame coverage spanned 44x between the smallest and
    # largest targets (median 1.6% vs 13.7%). Scaling the orbit by the target's
    # own bounding-sphere radius makes `radius_hyperparameters` a multiple of
    # that radius instead of an absolute distance, so coverage stops depending
    # on how the object compares to its scene.
    target_radius = float(np.linalg.norm(bounds[1] - center))
    if not math.isfinite(target_radius) or target_radius <= 0.0:
        raise CameraPolicyError("target has no positive extent")
    candidates: list[dict[str, Any]] = []
    attempts = 0
    maximum_attempts = max(count * 32, 256)
    if stratified:
        cells: list[tuple[int, int] | None] = [
            (azimuth_bin, elevation_bin)
            for azimuth_bin in range(azimuth_bins)
            for elevation_bin in range(elevation_bins)
        ]
        rng.shuffle(cells)
        radius_indices = np.resize(np.arange(len(radii), dtype=np.int64), count)
        rng.shuffle(radius_indices)
        sin_elevation = np.sin(np.radians(elevation))
    else:
        cells = [None] * count
        radius_indices = np.empty(count, dtype=np.int64)
        sin_elevation = None
    stratified_fallback_count = 0
    for candidate_slot, cell in enumerate(cells):
        accepted = False
        cell_attempts = 0
        while not accepted and attempts < maximum_attempts:
            attempts += 1
            cell_attempts += 1
            if cell is None or cell_attempts > 32:
                if cell is not None and cell_attempts == 33:
                    stratified_fallback_count += 1
                azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
                elevation_deg = float(rng.uniform(elevation[0], elevation[1]))
                azimuth_bin = None
                elevation_bin = None
            else:
                azimuth_bin, elevation_bin = cell
                azimuth = float(
                    rng.uniform(
                        2.0 * math.pi * azimuth_bin / azimuth_bins,
                        2.0 * math.pi * (azimuth_bin + 1) / azimuth_bins,
                    )
                )
                assert sin_elevation is not None
                sine = float(
                    rng.uniform(
                        sin_elevation[0]
                        + (sin_elevation[1] - sin_elevation[0])
                        * elevation_bin
                        / elevation_bins,
                        sin_elevation[0]
                        + (sin_elevation[1] - sin_elevation[0])
                        * (elevation_bin + 1)
                        / elevation_bins,
                    )
                )
                elevation_deg = math.degrees(math.asin(np.clip(sine, -1.0, 1.0)))
            elevation_rad = math.radians(elevation_deg)
            base_radius_index = (
                int(radius_indices[candidate_slot])
                if stratified and cell_attempts <= 32
                else int(rng.integers(0, len(radii)))
            )
            base_radius = float(radii[base_radius_index])
            radius = base_radius * float(
                rng.uniform(1.0 - radius_jitter, 1.0 + radius_jitter)
            )
            direction = np.asarray(
                (
                    math.cos(elevation_rad) * math.cos(azimuth),
                    math.cos(elevation_rad) * math.sin(azimuth),
                    math.sin(elevation_rad),
                ),
                dtype=np.float64,
            )
            position = center + radius * target_radius * direction
            if position[2] <= float(floor_value_render) + camera_floor_margin:
                continue
            jitter = rng.uniform(-1.0, 1.0, size=3) * look_jitter * target_scale
            look_at = center + jitter
            try:
                camera = _cam2world(position, look_at)
            except CameraPolicyError:
                continue
            fov_degrees = float(rng.uniform(fov[0], fov[1]))
            k = _intrinsics(resolution, fov_degrees)
            index = len(candidates)
            candidates.append(
                {
                    "candidate_index": index,
                    "cam2world": camera.tolist(),
                    "intrinsics_K": k.tolist(),
                    "fov_degrees": fov_degrees,
                    "azimuth_degrees": math.degrees(azimuth) % 360.0,
                    "elevation_degrees": elevation_deg,
                    "azimuth_bin": azimuth_bin,
                    "elevation_bin": elevation_bin,
                    "radius": radius * target_radius,
                    "radius_target_multiple": radius,
                    "target_radius": target_radius,
                    "radius_hyperparameter_index": base_radius_index,
                    "radius_hyperparameter": base_radius,
                    "look_at_render": look_at.tolist(),
                    "camera_position_render": position.tolist(),
                }
            )
            accepted = True
        if not accepted:
            break
    if len(candidates) != count:
        raise CameraPolicyError(
            f"only generated {len(candidates)}/{count} candidates after {attempts} attempts"
        )
    return {
        "schema": "comob-target-camera-candidates-v1",
        "policy_version": version,
        "scene_id": scene_id,
        "target_object_id": target_id,
        "seed": seed,
        "run_seed": int(run_seed),
        "resolution": [resolution, resolution],
        "camera_convention": "cam2world OpenGL/Blender: -Z forward, +Y up",
        "projection_authority": "sample-horizontal-fov-then-derive-square-K",
        "candidate_count": count,
        "generation_attempt_count": attempts,
        "sampling": "equal-area-elevation-stratified" if stratified else "random",
        "azimuth_bins": azimuth_bins if stratified else None,
        "elevation_bins": elevation_bins if stratified else None,
        "stratified_fallback_count": stratified_fallback_count,
        "target_bounds_render": bounds.tolist(),
        "target_center_render": center.tolist(),
        "candidates": candidates,
    }


def closer_scene_candidates(document, scene, config):
    """Move along each existing camera axis within all full-object bounds."""
    from copy import deepcopy
    from itertools import product

    policy = config['camera_policy']
    resolution = int(config['resolution'])
    margin = max(8.0, float(config['view_safety']['target_border_margin_pixels']) + 4.0)
    bounds = [np.asarray(row['render_world_bounds'], dtype=np.float64) for row in scene['objects']]
    points = np.asarray([[b[x, 0], b[y, 1], b[z, 2]] for b in bounds for x, y, z in product((0, 1), repeat=3)])
    floor = min(b[0, 2] for b in bounds)
    target_center = np.asarray(document['target_center_render'])
    frame_center = np.asarray(document.get('framing_center_render', document['target_center_render']))
    frame_bounds = np.asarray(document.get('framing_bounds_render', document['target_bounds_render']))
    frame_radius = np.linalg.norm(frame_bounds[1] - frame_bounds.mean(axis=0))
    result = deepcopy(document)
    result['candidates'] = []
    for source in document['candidates']:
        pose = np.asarray(source['cam2world'], dtype=np.float64)
        camera = (points - pose[:3, 3]) @ pose[:3, :3]
        depth = -camera[:, 2]
        k = np.asarray(source['intrinsics_K'], dtype=np.float64)
        assert np.allclose(k[:2, 2], resolution / 2) and k[0, 0] == k[1, 1]
        minimum_depth = np.max(np.abs(camera[:, :2]), axis=1) * k[0, 0] / (resolution / 2 - margin)
        distance = min(float(np.min(depth - minimum_depth)), float(np.min(depth) - policy['near_clip']))
        if pose[2, 2] > 1e-10:
            distance = min(distance, (pose[2, 3] - floor - policy['camera_floor_margin']) / pose[2, 2])
        distance = min(distance, float(np.linalg.norm(pose[:3, 3] - np.asarray(source['look_at_render']))) - policy['near_clip'])
        distance *= 0.999
        if distance <= 0.01 * float(source['radius']):
            continue
        new_pose = pose.copy()
        new_pose[:3, 3] -= distance * pose[:3, 2]
        translated = (points - new_pose[:3, 3]) @ new_pose[:3, :3]
        new_depth = -translated[:, 2]
        if new_depth.max() >= policy['far_clip']:
            continue
        orbit = new_pose[:3, 3] - frame_center
        elevation = math.degrees(math.atan2(orbit[2], float(np.linalg.norm(orbit[:2]))))
        mixture = policy.get('elevation_mixture', {})
        component = source.get('elevation_component')
        allowed = mixture.get('low_range_degrees' if component == 'low' else 'main_range_degrees', policy['elevation_range_degrees'])
        if not allowed[0] <= elevation <= allowed[1]:
            continue
        pixels = translated[:, :2] / new_depth[:, None] * k[0, 0] + resolution / 2
        assert pixels.min() >= margin - 1e-6 and pixels.max() <= resolution - margin + 1e-6
        assert new_depth.min() > policy['near_clip']
        assert new_pose[2, 3] >= floor + policy['camera_floor_margin'] - 1e-8
        view = deepcopy(source)
        view['source_candidate_index'] = source['candidate_index']
        view['candidate_index'] = len(result['candidates'])
        view['cam2world'] = new_pose.tolist()
        view['camera_position_render'] = new_pose[:3, 3].tolist()
        view['radius'] = float(np.linalg.norm(new_pose[:3, 3] - target_center))
        view['radius_target_multiple'] = view['radius'] / source['target_radius']
        view['framing_orbit_radius'] = float(np.linalg.norm(new_pose[:3, 3] - frame_center))
        view['framing_radius_hyperparameter'] = view['framing_orbit_radius'] / frame_radius
        view['radius_hyperparameter'] = view['framing_radius_hyperparameter']
        view['framing_dolly_distance'] = distance
        view['source_azimuth_degrees'] = source['azimuth_degrees']
        view['source_elevation_degrees'] = source['elevation_degrees']
        view['azimuth_degrees'] = math.degrees(math.atan2(orbit[1], orbit[0])) % 360
        view['elevation_degrees'] = elevation
        view['azimuth_bin'] = None
        view['elevation_bin'] = None
        # Rotation, focal length, and principal point are unchanged.
        result['candidates'].append(view)
    result['candidate_count'] = len(result['candidates'])
    result['sampling'] = 'experimental-full-object-box-constrained-dolly'
    result['framing_fallback'] = {'margin_pixels': margin, 'minimum_fov_degrees': policy['fov_range_degrees'][0], 'orientation_and_intrinsics_unchanged': True}
    return result
