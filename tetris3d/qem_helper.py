"""CPU-only QEM carrier for inference context; never rewrites the output GLB."""

import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--faces", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        raise ValueError("Final generated mesh changed before context simplification")
    scene = trimesh.load(io.BytesIO(raw), file_type="glb", force="scene", process=False)
    mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    bounds = np.array([vertices.min(axis=0), vertices.max(axis=0)])
    original_vertices, original_faces = len(vertices), len(faces)
    if len(faces) > args.faces:
        center = bounds.mean(axis=0)
        scale = float(np.max(bounds[1] - bounds[0]))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Degenerate source geometry")
        vertices, faces = fast_simplification.simplify(
            np.ascontiguousarray((vertices - center) / scale),
            np.ascontiguousarray(faces),
            target_count=args.faces,
            agg=7.0,
            preserve_border=True,
        )
        vertices = vertices * scale + center
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int64)
    if (
        not len(faces)
        or not np.isfinite(vertices).all()
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Invalid QEM proxy")
    meta = dict(
        policy="generated_context_qem_v1",
        source=str(args.source.resolve()),
        source_sha256=args.sha256,
        target_faces=args.faces,
        original_vertices=original_vertices,
        original_faces=original_faces,
        proxy_vertices=len(vertices),
        proxy_faces=len(faces),
        source_bounds=bounds.tolist(),
        proxy_bounds=np.array([vertices.min(axis=0), vertices.max(axis=0)]).tolist(),
        backend="fast_simplification",
        backend_version=fast_simplification.__version__,
        aggressiveness=7.0,
        preserve_border=True,
        coordinates="world; source transform applied before QEM",
        output_mesh_modified=False,
        elapsed_seconds=time.monotonic() - started,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, vertices=vertices, faces=faces, metadata=np.array(json.dumps(meta, sort_keys=True))
        )
    temporary.replace(args.output)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
