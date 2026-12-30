from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PYTHON = os.environ.get("TETRIS3D_QEM_PYTHON", sys.executable)

POLICY = "generated_context_qem_v1"

DEFAULT_FACES = 50000

_CACHE = {}


def clear_scene_cache():
    """Release in-memory arrays after the scene worker has stopped."""
    _CACHE.clear()


def proxy_arrays(path, digest, *, face_budget=DEFAULT_FACES, cache_root=None):
    """A source-content key binds the cache; existing final geometry stays intact."""
    path = Path(path)
    st = path.stat()
    identity = (str(path.resolve()), st.st_ino, st.st_size, st.st_mtime_ns, digest, face_budget)
    if identity in _CACHE:
        return _CACHE[identity]
    root = Path(cache_root) if cache_root else path.parent / "_condition_proxy"
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{digest}.{POLICY}.f{face_budget}.npz"
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            slots = [(root / f"cpu_builder_{i}.lock").open("a") for i in range(2)]
            held = None
            try:
                while held is None:
                    for slot in slots:
                        try:
                            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            held = slot
                            break
                        except BlockingIOError:
                            pass
                    if held is None:
                        time.sleep(0.2)
                command = [
                    PYTHON,
                    "-u",
                    "-B",
                    str(HERE / "qem_helper.py"),
                    "--source",
                    str(path),
                    "--sha256",
                    digest,
                    "--faces",
                    str(face_budget),
                    "--output",
                    str(target),
                ]
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    PYTHONDONTWRITEBYTECODE="1",
                )
                result = subprocess.run(
                    command,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if result.returncode:
                    raise RuntimeError(f"Context QEM failed: {result.stderr[-5000:]}")
            finally:
                for slot in slots:
                    slot.close()
        with np.load(target, allow_pickle=False) as saved:
            vertices, faces = saved["vertices"].copy(), saved["faces"].copy()
            meta = json.loads(str(saved["metadata"]))
        if (
            meta["source_sha256"] != digest
            or meta["target_faces"] != face_budget
            or meta["policy"] != POLICY
            or not len(faces)
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("Invalid context proxy cache identity")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError("Generated source mesh no longer matches its receipt")
        after = path.stat()
        if (after.st_ino, after.st_size, after.st_mtime_ns) != identity[1:4]:
            raise ValueError("Generated source changed while preparing context")
        vertices.setflags(write=False)
        faces.setflags(write=False)
        meta.update(
            proxy_path=str(target.resolve()),
            proxy_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
        _CACHE[identity] = (vertices, faces, meta)
        return _CACHE[identity]


def generated_context(completed, target_instance):
    from pixal3d.inference.occluded_amodal import LiveOccludedAmodalMesh
    from pixal3d.utils.slat_surface_field_geometry import SurfaceSourceMesh

    live, sources, receipts = [], [], []
    for row in completed:
        if row["instance_id"] == target_instance or not row.get("complete"):
            raise ValueError("Target or incomplete output cannot condition another object")
        vertices, faces, meta = proxy_arrays(row["decimated_world"], row["decimated_sha256"])
        live.append(
            LiveOccludedAmodalMesh.create(
                instance_id=row["instance_id"], vertices_world=vertices, faces=faces
            )
        )
        sources.append(SurfaceSourceMesh(row["object_id"], vertices, faces, np.eye(4)))
        receipts.append(
            dict(
                instance_id=row["instance_id"],
                object_id=row["object_id"],
                mesh_path=meta["proxy_path"],
                sha256=meta["proxy_sha256"],
                faces=len(faces),
                source="previous_generated_slat_condition_proxy",
                original_mesh_path=str(row["decimated_world"]),
                original_mesh_sha256=row["decimated_sha256"],
                original_faces=meta["original_faces"],
                condition_proxy=dict(meta),
            )
        )
    return live, sources, receipts
