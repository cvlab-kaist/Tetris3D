"""Deterministic, on-demand source convex decomposition with durable caching."""
from __future__ import annotations

from functools import lru_cache
import fcntl
import io
import json
import os
from pathlib import Path
import time

import coacd
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from comob_v2.contracts.errors import ContractError

from .common import ROOT, atomic_bytes, digest, json_bytes
from .source_tags import bits

OPTIONS = dict(threshold=.025, preprocess_mode="auto", preprocess_resolution=50,
               resolution=1500, mcts_nodes=4, mcts_iterations=20, mcts_max_depth=3,
               pca=False, merge=True, decimate=True, max_ch_vertex=128)
POLICY = "source-coacd-v2"


def _native_cache_path(root, legacy_root, surface_id):
    """Prefer current work; reuse a stricter search already done at the same tolerance."""
    for options in (OPTIONS, {**OPTIONS, 'mcts_nodes': 8, 'mcts_iterations': 60}):
        key = digest(dict(policy=POLICY, options=options, surface_id=surface_id, coacd='1.0.12'))
        for directory in (root, legacy_root):
            path = directory / f'{key}.npz'
            if path.exists():
                return path
    return None


def _convex_equations(vertices):
    """Keep tiny, near-parallel source facets without widening the hull."""
    try:
        return ConvexHull(vertices).equations
    except QhullError as original:
        center=vertices.mean(0)
        extent=float(np.ptp(vertices,axis=0).max())
        if extent<=0:raise ContractError('collision_cavity_nonvolumetric_part') from original
        local=(vertices-center)/extent
        for options in ('Qs','Qx Qs'):
            try:hull=ConvexHull(local,qhull_options=options)
            except QhullError:continue
            equations=hull.equations.copy()
            equations[:,3]=equations[:,3]*extent-equations[:,:3]@center
            # Unit normals retain the original canonical-distance tolerance.
            # Reject a numerically widened/inconsistent hull; never perturb
            # vertices or opt into Qhull's allow-wide behavior.
            if all(np.max(block@equations[:,:3].T+equations[:,3])<=1e-9
                   for block in np.array_split(vertices,max(1,(len(vertices)+127)//128))):
                return equations
        raise ContractError('collision_cavity_hull_precision_failure') from original


def _cavity_free_space(parts, witness):
    mask = np.unpackbits(np.frombuffer(bytes.fromhex(witness["opening_mask_hex"]), dtype=np.uint8),
                         bitorder="little").reshape(64, 64).astype(bool)
    from scipy import ndimage
    core = ndimage.binary_erosion(mask, iterations=2)
    rows, cols = np.nonzero(core)
    if not len(rows):
        raise ContractError("collision_cavity_has_no_resolved_interior")
    chosen = np.arange(0, len(rows), max(1, len(rows) // 256))
    xy = np.c_[(cols[chosen] + .5) / 64, (rows[chosen] + .5) / 64]
    floor, spill = bits(witness["floor_f64_be_bits"]), bits(witness["spill_f64_be_bits"])
    frame = witness["frame"]
    extent = bits(frame["extent_f64_be_bits"])
    minimum = np.array([bits(x) for x in frame["minimum_f64_be_bits"]])
    basis = np.array([bits(x) for x in frame["basis_f64_be_bits"]]).reshape(3, 3)
    # Check both the usable interior and its entry. A decomposition that
    # closes the cavity cannot be used to certify containment.
    query = np.concatenate([np.c_[xy, np.full(len(xy), z)] for z in
                            (floor + .6 * (spill - floor), spill + .015)])
    query = (query * extent + minimum) @ basis
    filled = np.zeros(len(query), dtype=bool)
    for v, f in parts:
        eq = _convex_equations(v)
        filled |= np.all(query @ eq[:, :3].T + eq[:, 3] <= 1e-7, axis=1)
    fraction = float(np.mean(filled))
    if fraction > .10:
        raise ContractError(f"collision_fills_source_cavity:fraction={fraction:.5f}")
    return fraction


def materialize(row, vertices, faces, *, strict_cavity=True, envelope_vertices=None):
    part_limit=int(os.environ.get('COMOB_MAX_COLLISION_PARTS','1024'))
    if part_limit<1:raise ValueError('Collision part limit must be positive')
    from comob_v2.pipeline.prepared_collision import load as load_prepared
    prepared=load_prepared(row,Path(os.environ.get('COMOB_COLLISION_CACHE_ROOT',str(ROOT/'pools/collision-cache-v2'))))
    if prepared is not None:
        if len(prepared[0])>part_limit:raise ContractError(f'source_decomposition_part_count:{len(prepared[0])}')
        return prepared
    if os.environ.get('COMOB_COLLISION_BACKEND') == 'cuacd':
        from comob_v2.pipeline import cuacd_backend as gpu
        gpu_root = Path(os.environ.get('COMOB_COLLISION_CACHE_ROOT',str(ROOT/'pools/collision-cache-v2')))
        if gpu.native_path(gpu_root,row.surface_id).exists() or os.environ.get('COMOB_CUACD_BUILD')=='1':
            return gpu.materialize(row,vertices,faces,gpu_root,strict_cavity=strict_cavity,envelope_vertices=envelope_vertices)
        if _native_cache_path(gpu_root,ROOT/'pools/collision-cache-v2',row.surface_id) is None:
            raise ContractError('gpu_collision_requires_preparation')
    surface_id = row.surface_id
    identity = dict(policy=POLICY, options=OPTIONS, surface_id=surface_id, coacd="1.0.12")
    key = digest(identity)
    legacy_root = ROOT / "pools/collision-cache-v2"
    root = Path(os.environ.get('COMOB_COLLISION_CACHE_ROOT',str(legacy_root)))
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.npz"
    with (root / f"{key}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = _native_cache_path(root, legacy_root, surface_id)
        if cached is not None:
            with np.load(cached, allow_pickle=False) as data:
                meta = json.loads(data["metadata"].tobytes())
                expected = dict(policy=meta['policy'], options=meta['options'], surface_id=surface_id, coacd='1.0.12')
                if digest(expected) != cached.stem or meta['surface_id'] != surface_id:
                    raise ContractError('collision_cache_identity_mismatch')
                parts = tuple((data[f"v{i}"].copy(), data[f"f{i}"].copy()) for i in range(meta["parts"]))
        else:
            started = time.monotonic()
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
            if mesh.is_watertight and mesh.is_convex:
                hull = mesh.convex_hull
                parts = ((np.asarray(hull.vertices), np.asarray(hull.faces)),)
                method = "exact_source_convex_hull"
            else:
                coacd.set_log_level("error")
                try:
                    result = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)),
                                            seed=int(key[:8], 16), **OPTIONS)
                except (RuntimeError, ValueError) as exc:
                    raise ContractError(f"source_decomposition_failed:{type(exc).__name__}:{exc}") from exc
                parts = tuple((np.asarray(v, dtype=float), np.asarray(f, dtype=np.int32)) for v, f in result)
                method = "source_coacd"
            if not parts:
                raise ContractError(f"source_decomposition_part_count:{len(parts)}")
            meta = {**identity, "parts": len(parts), "method": method, "cache_key": key,
                    "build_seconds": time.monotonic() - started}
            stream = io.BytesIO()
            arrays = {"metadata": np.frombuffer(json_bytes(meta), dtype=np.uint8)}
            for i, (v, f) in enumerate(parts):
                arrays.update({f"v{i}": v, f"f{i}": f})
            np.savez_compressed(stream, **arrays)
            atomic_bytes(path, stream.getvalue())
    from .collision_bounds import cached_clip
    raw_path=cached if cached is not None else path
    parts,meta=cached_clip(parts,vertices,meta,root,raw_path,envelope_vertices=envelope_vertices)
    # Native results are durable even if downstream resource validation fails.
    # A larger compound budget keeps detailed source geometry intact.
    if len(parts)>part_limit:raise ContractError(f'source_decomposition_part_count:{len(parts)}')
    # The geometry cache can be shared across tag policies; validation cannot.
    cavity = row.record.get("can_contain", {})
    if cavity.get("eligible"):
        validations = []
        for witness in cavity["witnesses"]:
            entry = {"region_id": witness.get("region_id", witness["candidate_id"])}
            try:
                entry.update(valid=True, obstructed_fraction=_cavity_free_space(parts, witness))
            except ContractError as exc:
                entry.update(valid=False, reason=str(exc))
            validations.append(entry)
        if strict_cavity and not any(entry["valid"] for entry in validations):
            raise ContractError("collision_fills_all_source_cavities")
        meta = {**meta, "cavity_validations": validations,
                "cavity_obstructed_fraction": [entry["obstructed_fraction"] for entry in validations if entry["valid"]]}
    return parts, meta
