"""Sealed join index for geometry, dual-DINO, and SS-latent sidecars."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from pixal3d.utils.adaptive_scene_conditioning_contract import canonical_json_bytes
from pixal3d.utils.storage_guard import ensure_min_free_space

from .dino_dual_sidecar import (
    DUAL_DINO_ROOM_SCHEMA,
    DUAL_DINO_RUN_SCHEMA,
)
from .dino_sidecar import load_geometry_room_spec, sha256_bytes, sha256_file
from .ss_latent_sidecar import (
    SS_LATENT_OBJECT_SCHEMA,
    SS_LATENT_ROOM_SCHEMA,
    SS_LATENT_RUN_SCHEMA,
)


TRAINING_INDEX_SCHEMA = "3dfront-scene-object-training-index-v1"
TRAINING_RECORD_SCHEMA = "3dfront-scene-object-training-record-v1"
RECORDS_FILENAME = "records.jsonl"


class SceneObjectTrainingIndexError(RuntimeError):
    """Raised when one immutable sidecar cannot be joined unambiguously."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SceneObjectTrainingIndexError(f"cannot read JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SceneObjectTrainingIndexError(f"JSON root must be an object: {path}")
    return value


def _identity_wrapper(path: Path) -> tuple[dict[str, Any], str]:
    wrapper = _read_json(path)
    identity = wrapper.get("identity")
    digest = wrapper.get("run_identity_sha256")
    if not isinstance(identity, Mapping) or not isinstance(digest, str):
        raise SceneObjectTrainingIndexError(f"invalid run identity wrapper: {path}")
    if sha256_bytes(canonical_json_bytes(identity)) != digest:
        raise SceneObjectTrainingIndexError(f"run identity digest mismatch: {path}")
    return dict(identity), digest


def _latent_pairs(latent_root: Path, scene_id: str) -> dict[str, dict[str, Any]]:
    room_root = latent_root / scene_id
    room = _read_json(room_root / "manifest.json")
    if (
        room.get("schema_version") != SS_LATENT_ROOM_SCHEMA
        or room.get("complete") is not True
        or room.get("scene_id") != scene_id
    ):
        raise SceneObjectTrainingIndexError(f"invalid SS-latent room: {scene_id}")
    pairs: dict[str, dict[str, Any]] = {}
    for manifest_path in sorted(
        (room_root / "objects").glob("*/manifest.json"),
        key=lambda path: path.as_posix().encode("utf-8"),
    ):
        value = _read_json(manifest_path)
        if (
            value.get("schema_version") != SS_LATENT_OBJECT_SCHEMA
            or value.get("complete") is not True
            or value.get("scene_id") != scene_id
            or value.get("object_id") != manifest_path.parent.name
        ):
            raise SceneObjectTrainingIndexError(
                f"invalid SS-latent object manifest: {manifest_path}"
            )
        rows = value.get("pairs")
        if not isinstance(rows, list) or value.get("pair_count") != len(rows):
            raise SceneObjectTrainingIndexError(
                f"invalid SS-latent pair table: {manifest_path}"
            )
        for row in rows:
            if not isinstance(row, Mapping):
                raise SceneObjectTrainingIndexError("SS-latent pair row is invalid")
            key = row.get("pair_key")
            relative = row.get("npz_path")
            digest = row.get("npz_sha256")
            view_index = row.get("view_index")
            relative_path = Path(relative) if isinstance(relative, str) else None
            if (
                not isinstance(key, str)
                or key in pairs
                or isinstance(view_index, bool)
                or not isinstance(view_index, int)
                or relative_path is None
                or relative_path.parts
                != ("ss_latent", f"{view_index:04d}.npz")
                or not isinstance(digest, str)
                or len(digest) != 64
            ):
                raise SceneObjectTrainingIndexError("unsafe SS-latent pair row")
            path = manifest_path.parent / relative_path
            if not path.is_file():
                raise SceneObjectTrainingIndexError(f"latent payload is missing: {path}")
            pairs[key] = {
                "latent_sha256": digest,
                "latent_size_bytes": row.get("npz_size_bytes"),
            }
    if room.get("pair_count") != len(pairs):
        raise SceneObjectTrainingIndexError(
            f"SS-latent room pair count mismatch: {scene_id}"
        )
    return pairs


def build_scene_object_training_index(
    geometry_root: str | Path,
    dino_root: str | Path,
    latent_root: str | Path,
    output_root: str | Path,
    *,
    split: str = "train",
    require_full_dino: bool = True,
    room_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build one deterministic, atomic pair index over the three sidecars."""
    if split not in ("train", "evaluation"):
        raise ValueError("split must be train or evaluation")
    geometry = Path(geometry_root).expanduser().resolve()
    dino = Path(dino_root).expanduser().resolve()
    latent = Path(latent_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise SceneObjectTrainingIndexError(f"output already exists: {output}")

    geometry_manifest_path = geometry / "manifest.json"
    geometry_manifest = _read_json(geometry_manifest_path)
    if geometry_manifest.get("complete") is not True:
        raise SceneObjectTrainingIndexError("geometry corpus is incomplete")
    dataset_root = Path(str(geometry_manifest.get("dataset_root", ""))).resolve()
    dino_identity, dino_identity_sha = _identity_wrapper(dino / "run_identity.json")
    if (
        dino_identity.get("schema_version") != DUAL_DINO_RUN_SCHEMA
        or Path(str(dino_identity.get("geometry_root", ""))).resolve() != geometry
    ):
        raise SceneObjectTrainingIndexError("DINO identity does not join geometry")
    dino_manifest_path = dino / "manifest.json"
    dino_manifest = _read_json(dino_manifest_path)
    if (
        dino_manifest.get("schema_version") != DUAL_DINO_RUN_SCHEMA
        or dino_manifest.get("complete") is not True
        or dino_manifest.get("run_identity_sha256") != dino_identity_sha
    ):
        raise SceneObjectTrainingIndexError("DINO root manifest is incomplete or foreign")
    if require_full_dino and dino_identity.get("run_mode") != "full":
        raise SceneObjectTrainingIndexError("production index requires a full DINO run")

    latent_identity_path = latent / "run_identity.json"
    latent_identity = _read_json(latent_identity_path)
    if (
        latent_identity.get("schema_version") != SS_LATENT_RUN_SCHEMA
        or latent_identity.get("latent_shape") != [8, 16, 16, 16]
    ):
        raise SceneObjectTrainingIndexError("SS-latent identity is invalid")

    published_rooms = dino_manifest.get("rooms")
    if not isinstance(published_rooms, list):
        raise SceneObjectTrainingIndexError("DINO room table is missing")
    room_table: dict[str, Mapping[str, Any]] = {}
    for row in published_rooms:
        if not isinstance(row, Mapping) or row.get("status") not in (
            "completed",
            "resume-validated",
        ):
            raise SceneObjectTrainingIndexError("DINO room table contains an invalid row")
        scene_id = row.get("scene_id")
        if not isinstance(scene_id, str) or scene_id in room_table:
            raise SceneObjectTrainingIndexError("DINO room ids are invalid or duplicate")
        room_table[scene_id] = row
    selected = sorted(
        room_table if room_ids is None else set(room_ids),
        key=lambda value: value.encode("utf-8"),
    )
    if any(scene_id not in room_table for scene_id in selected):
        raise SceneObjectTrainingIndexError("requested room is absent from DINO run")

    output.parent.mkdir(parents=True, exist_ok=True)
    ensure_min_free_space(output, estimated_write_bytes=1024 ** 3)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.stage-", dir=output.parent))
    records_path = stage / RECORDS_FILENAME
    record_digest = hashlib.sha256()
    record_count = 0
    indexed_room_count = 0
    try:
        with records_path.open("xb") as handle:
            for scene_id in selected:
                geometry_room = load_geometry_room_spec(
                    geometry, dataset_root, scene_id, verify_pair_files=False
                )
                dino_room_path = dino / scene_id / "manifest.json"
                dino_room = _read_json(dino_room_path)
                expected_room_sha = room_table[scene_id].get("manifest_sha256")
                if (
                    dino_room.get("schema_version") != DUAL_DINO_ROOM_SCHEMA
                    or dino_room.get("complete") is not True
                    or dino_room.get("run_identity_sha256") != dino_identity_sha
                    or sha256_file(dino_room_path) != expected_room_sha
                    or dino_room.get("geometry_room_manifest_sha256")
                    != geometry_room.room_manifest_sha256
                ):
                    raise SceneObjectTrainingIndexError(
                        f"DINO room join failed: {scene_id}"
                    )
                dino_rows = dino_room.get("pairs")
                if not isinstance(dino_rows, list):
                    raise SceneObjectTrainingIndexError("DINO pair table is invalid")
                dino_keys = {
                    row.get("pair_key")
                    for row in dino_rows
                    if isinstance(row, Mapping)
                    and isinstance(row.get("pair_key"), str)
                }
                if (
                    len(dino_keys) != len(dino_rows)
                    or dino_room.get("pair_count") != len(dino_rows)
                ):
                    raise SceneObjectTrainingIndexError(
                        f"DINO pair keys are invalid or duplicate: {scene_id}"
                    )
                latent_rows = _latent_pairs(latent, scene_id)
                geometry_keys = {pair.pair_key for pair in geometry_room.pairs}
                if dino_keys != geometry_keys or set(latent_rows) != geometry_keys:
                    raise SceneObjectTrainingIndexError(
                        f"geometry/DINO/latent pair sets differ: {scene_id}"
                    )
                if geometry_room.split != split:
                    continue
                indexed_room_count += 1
                for pair in geometry_room.pairs:
                    record = {
                        "schema_version": TRAINING_RECORD_SCHEMA,
                        "pair_key": pair.pair_key,
                        "scene_id": pair.scene_id,
                        "object_id": pair.object_id,
                        "view_index": pair.view_index,
                        "split": pair.split,
                        "crop_sha256": pair.crop_sha256,
                        "condition_sha256": pair.condition_sha256,
                        **latent_rows[pair.pair_key],
                    }
                    payload = canonical_json_bytes(record) + b"\n"
                    handle.write(payload)
                    record_digest.update(payload)
                    record_count += 1

        manifest = {
            "schema_version": TRAINING_INDEX_SCHEMA,
            "complete": True,
            "split": split,
            "geometry_root": str(geometry),
            "geometry_manifest_sha256": sha256_file(geometry_manifest_path),
            "dataset_root": str(dataset_root),
            "dino_root": str(dino),
            "dino_manifest_sha256": sha256_file(dino_manifest_path),
            "dino_run_identity_sha256": dino_identity_sha,
            "dino_identity": dino_identity.get("model_runtime_identity"),
            "latent_root": str(latent),
            "latent_run_identity_sha256": sha256_file(latent_identity_path),
            "room_count": indexed_room_count,
            "record_count": record_count,
            "records_filename": RECORDS_FILENAME,
            "records_sha256": record_digest.hexdigest(),
        }
        if not isinstance(manifest["dino_identity"], Mapping):
            raise SceneObjectTrainingIndexError("DINO model identity is missing")
        (stage / "manifest.json").write_bytes(canonical_json_bytes(manifest))
        os.replace(stage, output)
        return manifest
    except Exception:
        import shutil

        shutil.rmtree(stage, ignore_errors=True)
        raise


__all__ = [
    "RECORDS_FILENAME",
    "TRAINING_INDEX_SCHEMA",
    "TRAINING_RECORD_SCHEMA",
    "SceneObjectTrainingIndexError",
    "build_scene_object_training_index",
]
