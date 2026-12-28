#!/usr/bin/env python3
"""Seal a COMOB render corpus with pair, file, camera, and geometry identity.

Collection fans out over worker processes (--workers, default 32): the original
single-threaded walk read ~25 GB of per-scene JSON at ~12 MB/s and then spent
tens of minutes building ~950k pair dicts in one interpreter, which put a
366k-scene seal at 40+ minutes with no visible progress. Workers now return
canonically-serialized JSONL lines, so the parent only merges bytes, keeps a
progress line on stderr, and stays at a few hundred MB of memory instead of
12 GB. Every published record and manifest field is unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import sys
import time
from typing import Any, Iterable


WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from comob_rendering.view_selection import visibility_percent_classification  # noqa: E402


class CorpusSealError(RuntimeError):
    """Raised when a corpus cannot be inventoried without ambiguity."""


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CorpusSealError(f"JSON root is not an object: {path}")
    return value


def _sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl_lines(path: Path, lines: Iterable[bytes]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    digest = hashlib.sha256()
    count = 0
    with temporary.open("wb") as handle:
        for line in lines:
            handle.write(line)
            digest.update(line)
            count += 1
    temporary.replace(path)
    return {
        "path": path.name,
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
        "record_count": count,
    }


# Payload suffixes whose content hashing is skipped. Hashing every published
# image made sealing read the whole ~1 TB corpus (~3 h at the measured
# 90 MB/s) for a provenance record nobody consumes: the downstream pilot does
# its own exact pair/hash sealing, and the operator ruled the corpus immutable
# (2026-08-23). Existence and size are still asserted for every artifact, and
# small JSON contracts keep their content hashes.
_UNHASHED_PAYLOAD_SUFFIXES = {".webp", ".exr", ".png"}


def _file_record(path: Path, *, corpus_root: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise CorpusSealError(f"published artifact is missing or a symlink: {path}")
    heavy = path.suffix.lower() in _UNHASHED_PAYLOAD_SUFFIXES
    return {
        "path": path.relative_to(corpus_root).as_posix(),
        "sha256": None if heavy else _sha256(path),
        "bytes": path.stat().st_size,
    }


def _implementation_record(path: Path) -> dict[str, Any]:
    absolute = path.resolve(strict=True)
    try:
        relative = absolute.relative_to(WORKSPACE).as_posix()
    except ValueError as exc:
        raise CorpusSealError(
            f"implementation file is outside the workspace: {absolute}"
        ) from exc
    return {
        "path": relative,
        "sha256": _sha256(absolute),
        "bytes": absolute.stat().st_size,
    }


def _camera_contract(config: dict[str, Any]) -> dict[str, Any]:
    resolution = int(config["resolution"])
    return {
        "schema": "comob-camera-model-v1",
        "resolution": [resolution, resolution],
        "projection_model": "perspective-pinhole-no-distortion",
        "intrinsics_scope": "per-view (FoV/K are independently sampled)",
        "cam2world": {
            "semantics": "camera-to-normalized-render-world rigid 4x4 affine",
            "vector_convention": "column-vector",
            "camera_axes": "OpenGL/Blender: -Z forward, +Y up, +X right",
        },
        "pixel_grid": {
            "stored_array_origin": "top-left",
            "stored_array_axes": "+column right, +row down",
            "continuous_coordinate_origin": "top-left image edge",
            "pixel_center": "(column + 0.5, row + 0.5)",
            "principal_point": [resolution / 2.0, resolution / 2.0],
            "intrinsics_mapping": (
                "u_edge=fx*x_camera/(-z_camera)+cx; "
                "v_edge=cy-fy*y_camera/(-z_camera)"
            ),
        },
        "distortion": {"model": "none", "coefficients": []},
        "clip": {
            "near": float(config["camera_policy"]["near_clip"]),
            "far": float(config["camera_policy"]["far_clip"]),
            "unit": "normalized-scene unit",
        },
        "depth": {
            "semantics": "camera planar-z (-p_camera.z)",
            "unit": "normalized-scene unit",
            "dtype_channels": "float32 RGB, bitwise-identical channels",
            "background": float(config["rendering"]["depth_background"]),
        },
    }


# ---------------------------------------------------------------------------
# Worker-side collection. Each worker handles whole scenes and returns
# serialized JSONL lines plus counters; the parent only merges.
# ---------------------------------------------------------------------------

_W: dict[str, Any] = {}


def _init_worker(payload: dict[str, Any]) -> None:
    global _W
    _W = dict(payload)
    _W["corpus_root"] = Path(payload["corpus_root"])
    _W["rendering_root"] = Path(payload["rendering_root"])
    _W["cache_root"] = Path(payload["cache_root"]).resolve()


@lru_cache(maxsize=4096)
def _primitive_sha(path_str: str) -> str:
    return _sha256(Path(path_str))


def _scene_geometry_rows(scene: dict[str, Any]) -> list[tuple[str, bytes]]:
    corpus_root: Path = _W["corpus_root"]
    cache_root: Path = _W["cache_root"]
    verify_external: bool = _W["verify_external"]
    rows: list[tuple[str, bytes]] = []
    for row in scene["objects"]:
        geometry = row["geometry"]
        path = Path(geometry["path"])
        record: dict[str, Any] = {
            "kind": geometry["kind"],
            "mesh_array_sha256": row["mesh_array_sha256"],
        }
        if geometry["kind"] == "comob-v2-composition-cache":
            absolute = (path if path.is_absolute() else corpus_root / path).resolve()
            if not absolute.is_relative_to(corpus_root):
                raise CorpusSealError(f"portable release geometry escaped corpus: {absolute}")
            declared_relative = geometry.get("resolver_relative_path")
            if declared_relative is None:
                try:
                    relative = absolute.relative_to(cache_root)
                except ValueError as exc:
                    raise CorpusSealError(
                        f"external geometry escaped source_cache_root: {absolute}"
                    ) from exc
            else:
                relative = Path(str(declared_relative))
                if relative.is_absolute() or ".." in relative.parts:
                    raise CorpusSealError(
                        f"unsafe geometry resolver path: {declared_relative}"
                    )
                if (cache_root / relative).resolve() != absolute:
                    raise CorpusSealError(
                        f"geometry resolver root/path mismatch: {absolute}"
                    )
            if not absolute.is_file() or absolute.is_symlink():
                raise CorpusSealError(f"external geometry is unavailable: {absolute}")
            declared_sha = str(geometry["sha256"])
            if verify_external and _sha256(absolute) != declared_sha:
                raise CorpusSealError(f"external geometry hash mismatch: {absolute}")
            record.update(
                {
                    "resolver_root_key": "corpus_root",
                    "resolver_relative_path": relative.as_posix(),
                    "file_sha256": declared_sha,
                    "file_bytes": absolute.stat().st_size,
                    # Keep corpus identity invariant when the optional
                    # seal-time verification pass is enabled.  This SHA
                    # was obtained by reading the source file during scene
                    # preparation; --verify-external-geometry only checks
                    # it again and is recorded in the root manifest.
                    "file_hash_origin": "prepare-time-content-read",
                    "vertices_key": geometry["vertices_key"],
                    "faces_key": geometry["faces_key"],
                    "vertices_grid_denominator": geometry[
                        "vertices_grid_denominator"
                    ],
                }
            )
        elif geometry["kind"] == "content-addressed-primitive-npz":
            if path.is_absolute() or ".." in path.parts:
                raise CorpusSealError(f"unsafe primitive geometry path: {path}")
            absolute = (corpus_root / path).resolve()
            if not absolute.is_file() or absolute.is_symlink():
                raise CorpusSealError(f"primitive geometry is unavailable: {absolute}")
            record.update(
                {
                    "resolver_root_key": "corpus_root",
                    "resolver_relative_path": path.as_posix(),
                    "file_sha256": _primitive_sha(str(absolute)),
                    "file_bytes": absolute.stat().st_size,
                    "file_hash_origin": "seal-time-content-read",
                    "primitive_kind": geometry["primitive_kind"],
                    "parameters": geometry["parameters"],
                }
            )
        else:
            raise CorpusSealError(f"unsupported geometry kind: {geometry['kind']!r}")
        blob = _canonical_bytes(record)
        geometry_id = hashlib.sha256(blob).hexdigest()
        record["geometry_id"] = geometry_id
        rows.append((geometry_id, _canonical_bytes(record) + b"\n"))
    return rows


def _collect_scenes(scene_ids: list[str]) -> dict[str, Any]:
    corpus_root: Path = _W["corpus_root"]
    rendering_root: Path = _W["rendering_root"]
    visible_range = _W["visible_range"]
    percent_bins: int = _W["percent_bins"]
    failure_by_target: dict[str, dict[str, Any]] = _W["failure_by_target"]

    pair_lines: list[tuple[str, bytes]] = []
    target_lines: list[tuple[tuple[str, str], bytes]] = []
    geometry_rows: list[tuple[str, bytes]] = []
    unaccounted: list[dict[str, str]] = []
    pair_status: Counter = Counter()
    target_status: Counter = Counter()
    artifact_bytes = 0
    artifact_files = 0
    planned_targets = 0

    for scene_id in scene_ids:
        scene_path = rendering_root / scene_id / "mesh_instances.json"
        if not scene_path.is_file():
            raise CorpusSealError(f"prepared scene contract is missing: {scene_path}")
        scene = _json(scene_path)
        geometry_rows.extend(_scene_geometry_rows(scene))
        scene_file = _file_record(scene_path, corpus_root=corpus_root)
        floor_path = scene_path.parent / "virtual_floor.json"
        floor_file = _file_record(floor_path, corpus_root=corpus_root)
        for target_id in sorted(str(value) for value in scene["target_object_ids"]):
            planned_targets += 1
            target_dir = scene_path.parent / "targets" / target_id
            done_path = target_dir / "done.json"
            rejected_path = target_dir / "rejected.json"
            retryable_path = target_dir / "last_failure.json"
            cameras_path = target_dir / "cameras.json"
            failure = failure_by_target.get(f"{scene_id}|{target_id}")
            status: str
            reason: Any = None
            done: dict[str, Any] | None = None
            if done_path.is_file():
                done = _json(done_path)
                status = "accepted" if done.get("complete") else "rejected"
                reason = done.get("validation", {}).get("final_failures")
            elif rejected_path.is_file():
                status = "rejected"
                reason = _json(rejected_path).get("status", "candidate_budget_exhausted")
            elif retryable_path.is_file():
                status = "retryable_failure"
                retryable = _json(retryable_path)
                reason = {
                    "error_type": retryable.get("error_type"),
                    "error": retryable.get("error"),
                    "attempt_count": retryable.get("attempt_count"),
                }
                unaccounted.append(
                    {
                        "scene_id": scene_id,
                        "target_id": target_id,
                        "reason": "retryable failure remains pending",
                    }
                )
            elif failure is not None:
                status = "rejected"
                reason = {
                    "error_type": failure.get("error_type"),
                    "error": failure.get("error"),
                }
            else:
                status = "unaccounted"
                reason = "no done/rejected/batch-failure record"
                unaccounted.append(
                    {"scene_id": scene_id, "target_id": target_id, "reason": str(reason)}
                )

            camera_file = (
                _file_record(cameras_path, corpus_root=corpus_root)
                if cameras_path.is_file()
                else None
            )
            views = []
            if done is not None:
                views = list(done.get("validation", {}).get("views", []))
            elif cameras_path.is_file():
                views = list(_json(cameras_path).get("views", []))

            target_record = {
                "scene_id": scene_id,
                "target_id": target_id,
                "status": status,
                "reason": reason,
                "selected_view_count": len(views),
                "scene_contract": scene_file,
                "virtual_floor": floor_file,
                "camera_contract": camera_file,
                "done": (
                    _file_record(done_path, corpus_root=corpus_root)
                    if done_path.is_file()
                    else None
                ),
            }
            target_lines.append(
                ((scene_id, target_id), _canonical_bytes(target_record) + b"\n")
            )
            target_status[status] += 1

            for view in views:
                index = int(view["view_index"])
                pair_key = f"{scene_id}/{target_id}/{index:04d}"
                record: dict[str, Any] = {
                    "pair_key": pair_key,
                    "scene_id": scene_id,
                    "target_id": target_id,
                    "view_index": index,
                    "status": status if status != "unaccounted" else "rejected",
                }
                if status == "accepted":
                    artifacts = {
                        "scene_rgb": _file_record(
                            target_dir / "scene" / f"rgb_{index:04d}.webp",
                            corpus_root=corpus_root,
                        ),
                        "scene_depth": _file_record(
                            target_dir / "scene" / f"depth_{index:04d}.exr",
                            corpus_root=corpus_root,
                        ),
                        "scene_instance": _file_record(
                            target_dir / "scene" / f"instance_{index:04d}.png",
                            corpus_root=corpus_root,
                        ),
                        "target_rgba": _file_record(
                            target_dir / "target" / f"rgb_{index:04d}.webp",
                            corpus_root=corpus_root,
                        ),
                    }
                    for artifact in artifacts.values():
                        artifact_bytes += int(artifact["bytes"])
                        artifact_files += 1
                    visible_pixels = int(view["visible_pixels"])
                    amodal_pixels = int(view["amodal_pixels"])
                    record.update(
                        {
                            "artifacts": artifacts,
                            "visible_pixels": visible_pixels,
                            "amodal_pixels": amodal_pixels,
                            "visibility": visibility_percent_classification(
                                visible_pixels=visible_pixels,
                                amodal_pixels=amodal_pixels,
                                visible_range=visible_range,
                                percent_bins=percent_bins,
                            ),
                            "visible_outside_amodal_pixels": int(
                                view["visible_outside_amodal_pixels"]
                            ),
                        }
                    )
                else:
                    reason_bytes = _canonical_bytes(reason)
                    record["rejection"] = {
                        "target_status": status,
                        "reason_sha256": hashlib.sha256(reason_bytes).hexdigest(),
                    }
                pair_lines.append((pair_key, _canonical_bytes(record) + b"\n"))
                pair_status[record["status"]] += 1

    return {
        "pair_lines": pair_lines,
        "target_lines": target_lines,
        "geometry_rows": geometry_rows,
        "unaccounted": unaccounted,
        "pair_status": pair_status,
        "target_status": target_status,
        "artifact_bytes": artifact_bytes,
        "artifact_files": artifact_files,
        "planned_targets": planned_targets,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument(
        "--verify-external-geometry",
        action="store_true",
        help="rehash external geometry instead of trusting prepare-time SHA-256",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "publish an explicitly incomplete progress manifest and exit zero; "
            "downstream adapters still require complete=true and sealed=true"
        ),
    )
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1:
        parser.error("--workers and --chunk-size must be positive")

    corpus_root = args.corpus_root.resolve()
    config_path = args.config.resolve()
    config = _json(config_path)
    run_path = corpus_root / "run_config.json"
    receipt_path = corpus_root / "render_batch_receipt.json"
    selection_path = corpus_root / "smoke_scene_ids.json"
    for required in (run_path, receipt_path, selection_path):
        if not required.is_file():
            raise CorpusSealError(f"required root receipt is missing: {required}")
    run = _json(run_path)
    receipt = _json(receipt_path)
    selection = _json(selection_path)
    dataset_name = str(config["dataset_name"])
    rendering_root = corpus_root / "rendering" / dataset_name
    prepared_scene_ids = sorted(str(row["scene_id"]) for row in run.get("receipts", []))
    if len(prepared_scene_ids) != len(set(prepared_scene_ids)):
        raise CorpusSealError("duplicate scene_id in preparation receipts")

    init_payload = {
        "corpus_root": str(corpus_root),
        "rendering_root": str(rendering_root),
        "cache_root": str(corpus_root),
        "verify_external": bool(args.verify_external_geometry),
        "visible_range": config["view_selection"]["visible_fraction_range"],
        "percent_bins": int(
            config["view_selection"].get("visibility_percent_bins", 100)
        ),
        "failure_by_target": {
            f"{row['scene_id']}|{row['target_id']}": {
                "error_type": row.get("error_type"),
                "error": row.get("error"),
            }
            for row in receipt.get("failures", [])
        },
    }

    pair_lines: list[tuple[str, bytes]] = []
    target_lines: list[tuple[tuple[str, str], bytes]] = []
    geometry_by_id: dict[str, bytes] = {}
    unaccounted: list[dict[str, str]] = []
    pair_status: Counter = Counter()
    target_status: Counter = Counter()
    artifact_bytes = 0
    artifact_files = 0
    planned_targets = 0

    batches = [
        prepared_scene_ids[i : i + args.chunk_size]
        for i in range(0, len(prepared_scene_ids), args.chunk_size)
    ]
    started = time.monotonic()
    scenes_done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(init_payload,),
    ) as executor:
        pending = {executor.submit(_collect_scenes, batch): len(batch) for batch in batches}
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                size = pending.pop(future)
                result = future.result()
                pair_lines.extend(result["pair_lines"])
                target_lines.extend(result["target_lines"])
                for geometry_id, line in result["geometry_rows"]:
                    geometry_by_id.setdefault(geometry_id, line)
                unaccounted.extend(result["unaccounted"])
                pair_status.update(result["pair_status"])
                target_status.update(result["target_status"])
                artifact_bytes += result["artifact_bytes"]
                artifact_files += result["artifact_files"]
                planned_targets += result["planned_targets"]
                scenes_done += size
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = scenes_done / elapsed
            remaining = (len(prepared_scene_ids) - scenes_done) / max(rate, 1e-9)
            print(
                f"[seal] {scenes_done:,}/{len(prepared_scene_ids):,} scenes "
                f"({scenes_done / len(prepared_scene_ids) * 100:5.1f}%) "
                f"{rate:6.0f}/s eta {remaining:5.0f}s",
                file=sys.stderr,
                flush=True,
            )

    camera_path = corpus_root / "camera_contract.json"
    _atomic_json(camera_path, _camera_contract(config))
    pair_lines.sort(key=lambda row: row[0])
    pair_inventory = _write_jsonl_lines(
        corpus_root / "pair_inventory.jsonl", (line for _, line in pair_lines)
    )
    target_lines.sort(key=lambda row: row[0])
    target_inventory = _write_jsonl_lines(
        corpus_root / "target_inventory.jsonl", (line for _, line in target_lines)
    )
    geometry_inventory = _write_jsonl_lines(
        corpus_root / "geometry_resolver.jsonl",
        (geometry_by_id[key] for key in sorted(geometry_by_id)),
    )

    selected_scene_count = int(selection["selected_count"])
    prepared_scene_count = len(prepared_scene_ids)
    prepare_rejected_count = int(run.get("rejected_scene_count", 0))
    scenes_accounted = prepared_scene_count + prepare_rejected_count
    unprepared_scene_count = max(selected_scene_count - scenes_accounted, 0)
    selected_target_count = int(run.get("selected_target_count", planned_targets))
    prepared_target_count = planned_targets
    prepare_rejected_target_count = int(run.get("rejected_target_count", 0))
    unprepared_target_count = max(
        selected_target_count
        - prepared_target_count
        - prepare_rejected_target_count,
        0,
    )
    preparation_complete = bool(run.get("preparation_complete", run.get("complete")))
    targets_accounted = int(target_status["accepted"] + target_status["rejected"])
    complete = bool(
        preparation_complete
        and scenes_accounted == selected_scene_count
        and unprepared_scene_count == 0
        and targets_accounted == planned_targets
        and not unaccounted
    )
    manifest = {
        "schema": "comob-render-corpus-manifest-v1",
        "complete": complete,
        "sealed": complete,
        "partial_manifest_allowed": bool(args.allow_partial),
        "dataset_name": dataset_name,
        "identity": {
            "render_config": _file_record(config_path, corpus_root=corpus_root),
            "run_config": _file_record(run_path, corpus_root=corpus_root),
            "render_batch_receipt": _file_record(
                receipt_path, corpus_root=corpus_root
            ),
            "render_progress": (
                _file_record(corpus_root / "render_progress.json", corpus_root=corpus_root)
                if (corpus_root / "render_progress.json").is_file()
                else None
            ),
            "camera_contract": _file_record(camera_path, corpus_root=corpus_root),
            "pair_inventory": pair_inventory,
            "target_inventory": target_inventory,
            "geometry_resolver_inventory": geometry_inventory,
            "implementation": {
                path.relative_to(WORKSPACE).as_posix(): _implementation_record(path)
                for path in (
                    Path(__file__),
                    WORKSPACE / "tools" / "render_comob_smoke.py",
                    WORKSPACE / "comob_rendering" / "blender_render_target.py",
                    WORKSPACE / "comob_rendering" / "blender_worker.py",
                    WORKSPACE / "comob_rendering" / "camera_policy.py",
                    WORKSPACE / "comob_rendering" / "gpu_visibility.py",
                    WORKSPACE / "comob_rendering" / "scene_prep.py",
                    WORKSPACE / "comob_rendering" / "source_catalog.py",
                    WORKSPACE / "comob_rendering" / "view_selection.py",
                )
            },
        },
        "counts": {
            "selected_source_scenes": selected_scene_count,
            "prepared_scenes": prepared_scene_count,
            "unprepared_source_scenes": unprepared_scene_count,
            "prepare_rejected_scenes": prepare_rejected_count,
            "selected_targets": selected_target_count,
            "prepared_targets": prepared_target_count,
            "prepare_rejected_targets": prepare_rejected_target_count,
            "unprepared_targets": unprepared_target_count,
            "planned_targets": planned_targets,
            "accepted_targets": int(target_status["accepted"]),
            "rejected_targets": int(target_status["rejected"]),
            "retryable_failure_targets": int(target_status["retryable_failure"]),
            "unaccounted_targets": int(
                target_status["unaccounted"] + target_status["retryable_failure"]
            )
            + unprepared_target_count,
            "accepted_pairs": int(pair_status["accepted"]),
            "rejected_pairs": int(pair_status["rejected"]),
            "published_artifact_files": artifact_files,
            "published_artifact_bytes": artifact_bytes,
            "unique_geometry_records": len(geometry_by_id),
        },
        "rejections_are_accounted_outcomes": True,
        "batch_receipt_complete": bool(receipt.get("complete")),
        "unaccounted_targets": unaccounted,
        "prepare_rejected_scenes": run.get("rejected_scenes", []),
        "visibility_policy": {
            "candidate_order": ["primary", "high_visible_fallback"],
            "accepted_union": "ceil-bin passes lower bound through 100%",
            "classification": "integer-percent-floor-ceil-v1",
            "percent_bins": init_payload["percent_bins"],
            "configured_fraction_range": init_payload["visible_range"],
        },
        "geometry_portability": {
            "self_contained": True,
            "policy": "content-hash-corpus-root-v1",
            "external_files_rehashed_at_seal": bool(
                args.verify_external_geometry
            ),
            "required_resolver_roots": {},
            "resolution": (
                "resolve root + relative path, verify file_sha256, then verify "
                "mesh_array_sha256 after decoding"
            ),
        },
    }
    _atomic_json(corpus_root / "manifest.json", manifest)
    # The manifest embeds the full prepare_rejected_scenes list (31k+ rows for
    # an operator cutoff), so echo only the decision surface instead of the
    # multi-megabyte document the old version dumped.
    summary = {
        "complete": complete,
        "sealed": complete,
        "counts": manifest["counts"],
        "unaccounted_targets": len(unaccounted),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if complete or args.allow_partial else 1


if __name__ == "__main__":
    raise SystemExit(main())
