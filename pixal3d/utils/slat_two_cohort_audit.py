"""Deterministic source-audit primitives for Shape-SLat two-cohort v2."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import unicodedata
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from .slat_occluded_amodal_contract import canonical_json_bytes
from .slat_two_cohort_contract import (
    AUDIT_REJECTION_EVIDENCE_SCHEMA,
    AUDIT_REJECTION_OBSERVED_SCHEMA,
)


SOURCE_REFERENCE_KEYS = (
    "base_manifest", "base_record", "scene_camera", "scene_rgb", "scene_owner",
    "target_rgba", "object_manifest", "geometry_condition", "latent",
    "latent_snapshot", "surface_entry", "surface_shard", "geometry_manifest",
)

PREDICATES = (
    ("camera_reference_identity", "invalid_scene_view", "SourceIdentityFailure", "file_identity_observed_v1"),
    ("camera_decode_schema", "invalid_scene_view", "DecodeFailure", "camera_decode_observed_v2"),
    ("scene_rgb_reference_identity", "invalid_scene_view", "SourceIdentityFailure", "file_identity_observed_v1"),
    ("scene_rgb_decode_schema", "invalid_scene_view", "DecodeFailure", "raster_decode_observed_v2"),
    ("scene_owner_reference_identity", "invalid_scene_view", "SourceIdentityFailure", "file_identity_observed_v1"),
    ("scene_owner_decode_schema", "invalid_scene_view", "DecodeFailure", "raster_decode_observed_v2"),
    ("raster_alignment", "invalid_scene_view", "ShapeDtypeFailure", "raster_alignment_observed_v1"),
    ("owner_label_declared", "undeclared_owner_label", "ContractViolation", "owner_label_observed_v1"),
    ("base_pair_identity", "invalid_pair", "MissingInventory", "indexed_match_observed_v2"),
    ("latent_pair_identity", "invalid_pair", "ContractViolation", "pair_contract_observed_v2"),
    ("surface_pair_identity", "invalid_pair", "ContractViolation", "pair_contract_observed_v2"),
    ("geometry_pair_identity", "invalid_pair", "ContractViolation", "pair_contract_observed_v2"),
    ("target_inventory_identity", "invalid_pair", "ContractViolation", "target_inventory_observed_v1"),
    ("target_rgba_reference_identity", "invalid_pair", "SourceIdentityFailure", "file_identity_observed_v1"),
    ("target_rgba_decode_schema", "invalid_pair", "DecodeFailure", "raster_decode_observed_v2"),
    ("sealed_transform_projection", "invalid_pair", "ShapeDtypeFailure", "transform_projection_observed_v1"),
    ("amodal_nonempty", "empty_amodal", "ContractViolation", "amodal_nonempty_observed_v1"),
    ("visible_inside_amodal", "visible_outside_amodal", "ContractViolation", "visible_inside_observed_v1"),
)

PREDICATE_LITERALS = {
    "camera_reference_identity": "camera regular-file identity matches sealed scene-view evidence",
    "camera_decode_schema": "camera JSON decodes and contains this view and declared object inventory",
    "scene_rgb_reference_identity": "scene RGB regular-file identity matches sealed scene-view evidence",
    "scene_rgb_decode_schema": "scene RGB decodes to aligned contiguous uint8 HxWx3",
    "scene_owner_reference_identity": "owner regular-file identity matches sealed scene-view evidence",
    "scene_owner_decode_schema": "owner decodes to aligned contiguous integer HxW",
    "raster_alignment": "scene RGB HxW equals owner HxW",
    "owner_label_declared": "unique(owner) subset {0} union declared_instance_ids",
    "base_pair_identity": "surface pair key has exactly one byte-identical base record",
    "latent_pair_identity": "latent inventory and decoded coords/feats match sealed pair identity",
    "surface_pair_identity": "surface entry/shard/cache matches sealed pair and latent identity",
    "geometry_pair_identity": "geometry manifest/object/condition match sealed pair identity",
    "target_inventory_identity": "target is declared and target_instance_id equals its positive owner label",
    "target_rgba_reference_identity": "target RGBA regular-file identity matches sealed pair evidence",
    "target_rgba_decode_schema": "target RGBA decodes to aligned contiguous uint8 HxWx4",
    "sealed_transform_projection": "local_to_world,crop affine,and R64 projection equal sealed geometry",
    "amodal_nonempty": "count_nonzero(alpha8 > 127) > 0",
    "visible_inside_amodal": "not any((owner == target_instance_id) & ~(alpha8 > 127))",
}

_FATAL_ERRNOS = {
    errno.EACCES, errno.EPERM, errno.EIO, errno.ESTALE, errno.ELOOP,
    errno.EMFILE, errno.ENFILE,
}


class AuditRunFatal(RuntimeError):
    """Ambiguous source state: discard/quarantine the complete invocation."""


class SLatTwoCohortAuditError(RuntimeError):
    """Deterministic contract error in an otherwise stable audit input."""


def _identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(value.st_dev), int(value.st_ino), int(value.st_mode),
        int(value.st_size), int(value.st_mtime_ns),
    )


def _raise_os_fatal(exc: OSError, *, context: str) -> None:
    if exc.errno in _FATAL_ERRNOS or exc.errno not in {
        errno.ENOENT, errno.ENOTDIR,
    }:
        raise AuditRunFatal(f"{context}: errno={exc.errno}") from exc


def _canonical_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value or path.is_absolute() or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise SLatTwoCohortAuditError("file reference is not canonical relative POSIX")
    return path


def root_reference(path: str | Path) -> dict[str, Any]:
    raw = Path(path)
    if raw.is_symlink():
        raise SLatTwoCohortAuditError("source root cannot be a symlink")
    resolved = raw.resolve(strict=True)
    if raw.absolute() != resolved or not resolved.is_dir():
        raise SLatTwoCohortAuditError("source root is not a canonical directory")
    cursor = Path(resolved.anchor)
    for part in resolved.parts[1:]:
        cursor = cursor / part
        if stat.S_ISLNK(os.lstat(cursor).st_mode):
            raise SLatTwoCohortAuditError("source root contains a symlink")
    return {
        "absolute_realpath": str(resolved),
        "st_dev": int(os.stat(resolved, follow_symlinks=False).st_dev),
    }


def observed_file_state(root: str | Path, relative_path: str) -> dict[str, Any]:
    """Return one stable allowed state or raise ``AuditRunFatal`` on ambiguity."""
    root_path = Path(root).resolve(strict=True)
    relative = _canonical_relative(relative_path)
    parent_identity = _identity(os.lstat(root_path))
    cursor = root_path
    for index, part in enumerate(relative.parts):
        cursor = cursor / part
        leaf = index == len(relative.parts) - 1
        try:
            before = os.lstat(cursor)
        except OSError as exc:
            if exc.errno in {errno.ENOENT, errno.ENOTDIR}:
                if _identity(os.lstat(cursor.parent)) != parent_identity:
                    raise AuditRunFatal("source ancestor changed during ENOENT probe")
                try:
                    os.lstat(cursor)
                except OSError as repeat:
                    if repeat.errno == exc.errno:
                        return {
                            "state": "missing", "size_bytes": None,
                            "sha256": None, "st_dev": None,
                        }
                    _raise_os_fatal(repeat, context="repeated source lstat")
                    raise AuditRunFatal("source missing state changed") from repeat
                raise AuditRunFatal("source appeared during missing probe") from exc
            _raise_os_fatal(exc, context="source lstat")
            raise AuditRunFatal("unclassified source lstat") from exc
        mode = before.st_mode
        if stat.S_ISLNK(mode):
            if _identity(os.lstat(cursor)) != _identity(before):
                raise AuditRunFatal("source symlink changed during probe")
            return {
                "state": "symlink", "size_bytes": None,
                "sha256": None, "st_dev": None,
            }
        if not leaf and not stat.S_ISDIR(mode):
            if _identity(os.lstat(cursor)) != _identity(before):
                raise AuditRunFatal("source ancestor changed during probe")
            return {
                "state": "non_regular", "size_bytes": None,
                "sha256": None, "st_dev": None,
            }
        if not leaf:
            parent_identity = _identity(before)
            continue
        if not stat.S_ISREG(mode):
            if _identity(os.lstat(cursor)) != _identity(before):
                raise AuditRunFatal("source leaf changed during probe")
            return {
                "state": "non_regular", "size_bytes": None,
                "sha256": None, "st_dev": None,
            }
        try:
            descriptor = os.open(
                cursor,
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
            )
        except OSError as exc:
            raise AuditRunFatal(f"source open changed/failed: errno={exc.errno}") from exc
        digest = hashlib.sha256()
        total = 0
        try:
            fd_before = os.fstat(descriptor)
            while True:
                try:
                    payload = os.read(descriptor, 8 * 1024 * 1024)
                except OSError as exc:
                    raise AuditRunFatal(f"source read failed: errno={exc.errno}") from exc
                if not payload:
                    break
                total += len(payload)
                digest.update(payload)
            fd_after = os.fstat(descriptor)
        finally:
            os.close(descriptor)
        try:
            after = os.lstat(cursor)
        except OSError as exc:
            raise AuditRunFatal("source vanished after descriptor read") from exc
        if not (
            _identity(before) == _identity(fd_before)
            == _identity(fd_after) == _identity(after)
            and total == int(before.st_size)
        ):
            raise AuditRunFatal("source identity/read changed during probe")
        return {
            "state": "regular", "size_bytes": total,
            "sha256": digest.hexdigest(), "st_dev": int(before.st_dev),
        }
    raise AssertionError("empty relative path passed validation")


def file_reference(
    *, root_label: str, root: str | Path, relative_path: str
) -> dict[str, Any]:
    state = observed_file_state(root, relative_path)
    if state["state"] != "regular":
        raise SLatTwoCohortAuditError("file reference is not regular")
    return {
        "root_label": root_label,
        "relative_path": relative_path,
        "size_bytes": state["size_bytes"],
        "sha256": state["sha256"],
        "st_dev": state["st_dev"],
    }


def file_identity_observed(
    expected_file: Mapping[str, Any], *, roots: Mapping[str, Path]
) -> tuple[dict[str, Any], bool]:
    label = str(expected_file["root_label"])
    state = observed_file_state(roots[label], str(expected_file["relative_path"]))
    value = {"expected_file": dict(expected_file), "observed_file_state": state}
    passed = state["state"] == "regular" and all(
        state[key] == expected_file[key] for key in ("size_bytes", "sha256", "st_dev")
    )
    return value, passed


def indexed_entry_ref(
    *, container_file: Mapping[str, Any], payload_preimage: bytes, ordinal: int
) -> dict[str, Any]:
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise SLatTwoCohortAuditError("inventory ordinal is invalid")
    return {
        "container_file": dict(container_file),
        "payload_sha256": hashlib.sha256(payload_preimage).hexdigest(),
        "ordinal": ordinal,
    }


def canonical_entry_preimage(value: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(dict(value))


def geometry_entry_preimage(pair: Mapping[str, Any], view_key: str) -> bytes:
    if not view_key.isdigit() or str(int(view_key)) != view_key:
        raise SLatTwoCohortAuditError("geometry view key is not canonical decimal")
    return canonical_json_bytes({"pair": dict(pair), "view_key": view_key})


def camera_decode_observed(payload: bytes, requested_view_index: int) -> dict[str, Any]:
    """Evaluate the exact twenty-code camera first-failure oracle."""
    declared: list[str] | None = None
    try:
        text = payload.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        code = "utf8_decode_failed"
        return _camera_value(payload, requested_view_index, code, declared)
    try:
        root = json.loads(text)
    except json.JSONDecodeError:
        return _camera_value(payload, requested_view_index, "json_decode_failed", declared)
    if not isinstance(root, dict):
        return _camera_value(payload, requested_view_index, "root_not_object", declared)
    if root.get("resolution") != [768, 768]:
        return _camera_value(payload, requested_view_index, "resolution_mismatch", declared)
    objects = root.get("objects_rendered")
    if not isinstance(objects, list):
        return _camera_value(payload, requested_view_index, "objects_not_array", declared)
    if not objects:
        return _camera_value(payload, requested_view_index, "objects_empty", declared)
    declared = []
    for value in objects:
        if (
            not isinstance(value, str) or not value
            or unicodedata.normalize("NFC", value) != value
            or "/" in value or "\\" in value
        ):
            declared = None
            return _camera_value(payload, requested_view_index, "object_id_invalid", declared)
        declared.append(value)
    if len(set(declared)) != len(declared):
        declared = None
        return _camera_value(payload, requested_view_index, "object_id_duplicate", declared)
    views = root.get("views")
    if not isinstance(views, list):
        return _camera_value(payload, requested_view_index, "views_not_array", declared)
    if len(views) != 8:
        return _camera_value(payload, requested_view_index, "view_count_mismatch", declared)
    if (
        isinstance(requested_view_index, bool)
        or not isinstance(requested_view_index, int)
        or not 0 <= requested_view_index < 8
    ):
        return _camera_value(payload, requested_view_index, "requested_view_missing", declared)
    try:
        intrinsics = np.asarray(root.get("intrinsics_K"), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return _camera_value(
            payload, requested_view_index, "intrinsics_not_float64_array", declared
        )
    if intrinsics.shape != (3, 3):
        return _camera_value(payload, requested_view_index, "intrinsics_shape_mismatch", declared)
    if not bool(np.isfinite(intrinsics).all()):
        return _camera_value(payload, requested_view_index, "intrinsics_nonfinite", declared)
    for index, row in enumerate(views):
        if not isinstance(row, dict):
            return _camera_value(payload, requested_view_index, "view_row_not_object", declared)
        if row.get("index") != index:
            return _camera_value(payload, requested_view_index, "view_index_mismatch", declared)
        try:
            cam2world = np.asarray(row.get("cam2world"), dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return _camera_value(
                payload, requested_view_index, "cam2world_not_float64_array", declared
            )
        if cam2world.shape != (4, 4):
            return _camera_value(payload, requested_view_index, "cam2world_shape_mismatch", declared)
        if not bool(np.isfinite(cam2world).all()):
            return _camera_value(payload, requested_view_index, "cam2world_nonfinite", declared)
    return _camera_value(payload, requested_view_index, "pass", declared)


def _camera_value(
    payload: bytes, requested_view_index: int, code: str, declared: list[str] | None
) -> dict[str, Any]:
    return {
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "requested_view_index": requested_view_index,
        "subfailure_code": code,
        "declared_object_ids": declared,
        "contract_pass": code == "pass",
    }


_RASTER_DECODERS = {
    "scene_rgb": "pillow-scene-rgb-webp-convert-rgb-v1",
    "owner": "pillow-owner-png-native-v1",
    "target_rgba": "pillow-target-rgba-webp-native-v1",
}


def raster_decode_observed(payload: bytes, *, kind: str) -> dict[str, Any]:
    """Evaluate decoder-specific format/mode/dtype/shape in fixed order."""
    if kind not in _RASTER_DECODERS:
        raise SLatTwoCohortAuditError("unknown raster decoder kind")
    base = {
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "decoder": _RASTER_DECODERS[kind],
        "open_ok": False,
        "source_format": None,
        "source_mode": None,
        "array_conversion_ok": False,
        "decoded_dtype": None,
        "decoded_shape": None,
        "subfailure_code": "open_failed",
        "contract_pass": False,
    }
    try:
        image = Image.open(io.BytesIO(payload))
    except (OSError, ValueError, SyntaxError):
        return base
    base.update(
        open_ok=True,
        source_format=image.format,
        source_mode=image.mode,
    )
    expected_format = "PNG" if kind == "owner" else "WEBP"
    if image.format != expected_format:
        base["subfailure_code"] = "format_mismatch"
        return base
    if kind == "target_rgba" and image.mode != "RGBA":
        base["subfailure_code"] = "mode_mismatch"
        return base
    try:
        if kind == "scene_rgb":
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        elif kind == "owner":
            array = np.asarray(image).copy()
        else:
            array = np.asarray(image, dtype=np.uint8).copy()
    except (OSError, ValueError, TypeError, OverflowError):
        base["subfailure_code"] = "array_conversion_failed"
        return base
    base.update(
        array_conversion_ok=True,
        decoded_dtype=str(array.dtype),
        decoded_shape=list(array.shape),
    )
    dtype_ok = (
        array.dtype == np.uint8
        if kind != "owner"
        else array.dtype.kind in {"i", "u"}
    )
    if not dtype_ok:
        base["subfailure_code"] = "dtype_mismatch"
        return base
    expected_shape = (768, 768) if kind == "owner" else (
        (768, 768, 3) if kind == "scene_rgb" else (768, 768, 4)
    )
    if array.shape != expected_shape:
        base["subfailure_code"] = "shape_mismatch"
        return base
    base["subfailure_code"] = "pass"
    base["contract_pass"] = True
    return base


def pair_contract_observed(
    *,
    contract_name: str,
    predicate_code: str,
    pair_key: str,
    source_references: Mapping[str, Any],
    inventory_entries: Sequence[Mapping[str, Any]],
    contract_pass: bool,
) -> dict[str, Any]:
    if contract_name not in {"latent", "surface", "geometry"}:
        raise SLatTwoCohortAuditError("pair contract name differs")
    ordered = sorted(
        (dict(row) for row in inventory_entries),
        key=lambda row: (
            row["container_file"]["root_label"].encode("utf-8"),
            row["container_file"]["relative_path"].encode("utf-8"),
            int(row["ordinal"]),
        ),
    )
    preimage = {
        "schema_version": "pixal3d_slat_two_cohort_pair_predicate_input_v2",
        "predicate_code": predicate_code,
        "pair_key": pair_key,
        "source_references": dict(source_references),
        "inventory_entries": ordered,
    }
    return {
        "contract_name": contract_name,
        "pair_key": pair_key,
        "inventory_match_count": len(ordered),
        "inventory_entries": ordered,
        "input_identity_sha256": hashlib.sha256(
            canonical_json_bytes(preimage)
        ).hexdigest(),
        "contract_pass": bool(contract_pass),
    }


def empty_source_references() -> dict[str, None]:
    return {key: None for key in SOURCE_REFERENCE_KEYS}


def rejection_evidence(
    *,
    pair_key: str,
    base_index: int,
    failed_predicate_code: str,
    source_references: Mapping[str, Any],
    value: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Build one exact first-failure evidence object and its canonical digest."""
    by_code = {row[0]: (index + 1, *row[1:]) for index, row in enumerate(PREDICATES)}
    if failed_predicate_code not in by_code:
        raise SLatTwoCohortAuditError("unknown rejection predicate")
    ordinal, reason, exception_class, value_schema = by_code[failed_predicate_code]
    if not isinstance(source_references, Mapping) or set(source_references) != set(
        SOURCE_REFERENCE_KEYS
    ):
        raise SLatTwoCohortAuditError("rejection source reference map differs")
    validated = [row[0] for row in PREDICATES[: ordinal - 1]]
    evidence = {
        "schema_version": AUDIT_REJECTION_EVIDENCE_SCHEMA,
        "pair_key": pair_key,
        "base_index": int(base_index),
        "reason": reason,
        "predicate_code": failed_predicate_code,
        "predicate_literal": PREDICATE_LITERALS[failed_predicate_code],
        "exception_class": exception_class,
        "source_references": dict(source_references),
        "observed": {
            "schema_version": AUDIT_REJECTION_OBSERVED_SCHEMA,
            "stage_ordinal": ordinal,
            "validated_prefix_codes": validated,
            "value_schema": value_schema,
            "value": dict(value),
        },
    }
    return evidence, hashlib.sha256(canonical_json_bytes(evidence)).hexdigest()


__all__ = [
    "AuditRunFatal", "PREDICATES", "PREDICATE_LITERALS",
    "SOURCE_REFERENCE_KEYS", "SLatTwoCohortAuditError",
    "camera_decode_observed", "canonical_entry_preimage", "empty_source_references",
    "file_identity_observed", "file_reference", "geometry_entry_preimage",
    "indexed_entry_ref", "observed_file_state", "pair_contract_observed",
    "raster_decode_observed", "rejection_evidence", "root_reference",
]
