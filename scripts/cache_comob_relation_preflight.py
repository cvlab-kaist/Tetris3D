#!/usr/bin/env python3
"""Cache an expensive CoMoB relation audit against immutable SquashFS images."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from pixal3d.datasets import comob_simulation_relations as relation_module
from pixal3d.datasets.comob_simulation_relations import (
    PHYSICAL_RELATION_NAMES,
    ComobSimulationRelationIndex,
)

from tetris3d.corpora import load_descriptor

RECEIPT_SCHEMA = "pixal3d-comob-relation-preflight-receipt-v1"
VALIDATOR_SCHEMA = "pixal3d-comob-relation-preflight-validator-v1"
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
RELATION_NAMES = tuple(PHYSICAL_RELATION_NAMES[index] for index in sorted(PHYSICAL_RELATION_NAMES))
IMAGE_IDENTITY_KEYS = (
    "name",
    "path",
    "size_bytes",
    "mtime_ns",
    "st_dev",
    "st_ino",
)


class RelationAuditError(RuntimeError):
    """Raised when an audit cannot prove the relation corpus identity."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _descriptor_corpora_sha256(path: Path) -> str:
    """Bind corpus semantics while ignoring the job-specific dataset root."""

    if path.is_symlink() or not path.is_file():
        raise RelationAuditError("runtime corpus descriptor must be a regular file")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RelationAuditError("runtime corpus descriptor is unreadable") from exc
    if not isinstance(value, Mapping) or set(value) != {
        "schema_version",
        "dataset_root",
        "corpora",
    }:
        raise RelationAuditError("runtime corpus descriptor schema differs")
    return _canonical_sha256(
        {
            "schema_version": value["schema_version"],
            "corpora": value["corpora"],
        }
    )


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.is_symlink():
        raise RelationAuditError(f"receipt cannot be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    if temporary.exists() or temporary.is_symlink():
        raise RelationAuditError(f"temporary receipt already exists: {temporary}")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o660,
    )
    try:
        os.fchmod(descriptor, 0o660)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary.exists():
            temporary.unlink()


def _validator_identity(*, descriptor_path: Path | None = None) -> dict[str, Any]:
    module_path = Path(relation_module.__file__).resolve(strict=True)
    helper_path = Path(__file__).resolve(strict=True)
    identity = {
        "schema_version": VALIDATOR_SCHEMA,
        "relation_module_sha256": _sha256(module_path),
        "receipt_helper_sha256": _sha256(helper_path),
        "accepted_storage_schemas": sorted(
            {
                relation_module.SIMULATION_RELATION_INDEX_SCHEMA,
                relation_module.NORMALIZED_SIMULATION_RELATION_INDEX_SCHEMA,
            }
        ),
        "physical_relation_vocabulary": {
            str(key): value for key, value in sorted(PHYSICAL_RELATION_NAMES.items())
        },
    }
    if descriptor_path is not None:
        identity["descriptor_corpora_sha256"] = _descriptor_corpora_sha256(descriptor_path)
    return identity


def _image_identity(
    *,
    name: str,
    path: Path,
    image_root: Path,
    include_sha256: bool,
) -> dict[str, Any]:
    raw = path.expanduser()
    if raw.is_symlink():
        raise RelationAuditError(f"relation image cannot be a symlink: {raw}")
    try:
        resolved = raw.resolve(strict=True)
        resolved.relative_to(image_root)
    except (OSError, ValueError) as exc:
        raise RelationAuditError(f"relation image must resolve inside image root: {raw}") from exc
    before = resolved.stat()
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_size <= 0
        or resolved.suffix != ".sqfs"
        or resolved.name.endswith(".sqfs.partial")
    ):
        raise RelationAuditError(f"relation image is not a final non-empty SquashFS file: {resolved}")
    identity = {
        "name": name,
        "path": str(resolved),
        "size_bytes": int(before.st_size),
        "mtime_ns": int(before.st_mtime_ns),
        "st_dev": int(before.st_dev),
        "st_ino": int(before.st_ino),
    }
    if include_sha256:
        identity["sha256"] = _sha256(resolved)
        after = resolved.stat()
        if any(
            getattr(before, field) != getattr(after, field)
            for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns")
        ):
            raise RelationAuditError(f"relation image changed while hashing: {resolved}")
    return identity


def _parse_image_rows(
    assignments: Sequence[str],
) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    names: set[str] = set()
    for assignment in assignments:
        name, separator, raw_path = assignment.partition("=")
        if (
            separator != "="
            or NAME_PATTERN.fullmatch(name) is None
            or name in names
            or not raw_path
            or "\n" in raw_path
            or "\t" in raw_path
        ):
            raise RelationAuditError(f"invalid or duplicate relation image assignment: {assignment!r}")
        names.add(name)
        result.append((name, Path(raw_path)))
    return result


def _validate_cached_audit(value: object, corpus_names: Sequence[str]) -> bool:
    if not isinstance(value, Mapping) or set(value) != {
        "corpora",
        "counts",
        "relation_row_count",
    }:
        return False
    rows = value.get("corpora")
    counts = value.get("counts")
    if (
        not isinstance(rows, list)
        or [row.get("name") for row in rows if isinstance(row, Mapping)] != list(corpus_names)
        or not isinstance(counts, Mapping)
        or set(counts) != set(RELATION_NAMES)
        or any(type(count) is not int or count < 0 for count in counts.values())
        or type(value.get("relation_row_count")) is not int
        or value["relation_row_count"] != sum(counts.values())
    ):
        return False
    required_row_keys = {
        "name",
        "storage_schema_version",
        "scene_count",
        "target_count",
        "training_pair_count",
        "relation_row_count",
        "counts",
    }
    for row in rows:
        if (
            not isinstance(row, Mapping)
            or set(row) != required_row_keys
            or not isinstance(row.get("storage_schema_version"), str)
            or type(row.get("scene_count")) is not int
            or row["scene_count"] <= 0
            or type(row.get("relation_row_count")) is not int
            or row["relation_row_count"] <= 0
            or not isinstance(row.get("counts"), Mapping)
            or set(row["counts"]) != set(RELATION_NAMES)
            or any(type(count) is not int or count < 0 for count in row["counts"].values())
            or row["relation_row_count"] != sum(row["counts"].values())
        ):
            return False
        for optional_count in ("target_count", "training_pair_count"):
            count = row[optional_count]
            if count is not None and (type(count) is not int or count <= 0):
                return False
    return sum(row["relation_row_count"] for row in rows) == value["relation_row_count"]


def _cache_matches(
    receipt: object,
    *,
    validator: Mapping[str, Any],
    corpus_names: Sequence[str],
    current_images: Sequence[Mapping[str, Any]],
) -> bool:
    if not isinstance(receipt, Mapping) or set(receipt) != {
        "schema_version",
        "audited_at",
        "validator",
        "corpus_order",
        "images",
        "audit",
    }:
        return False
    if (
        receipt.get("schema_version") != RECEIPT_SCHEMA
        or receipt.get("validator") != validator
        or receipt.get("corpus_order") != list(corpus_names)
        or not isinstance(receipt.get("audited_at"), str)
        or not _validate_cached_audit(receipt.get("audit"), corpus_names)
    ):
        return False
    accepted_schemas = validator.get("accepted_storage_schemas")
    if not isinstance(accepted_schemas, list) or any(
        row["storage_schema_version"] not in accepted_schemas for row in receipt["audit"]["corpora"]
    ):
        return False
    stored_images = receipt.get("images")
    if not isinstance(stored_images, list) or len(stored_images) != len(current_images):
        return False
    for stored, current in zip(stored_images, current_images):
        if (
            not isinstance(stored, Mapping)
            or set(stored) != set(IMAGE_IDENTITY_KEYS) | {"sha256"}
            or not _is_sha256(stored.get("sha256"))
            or any(stored.get(key) != current.get(key) for key in IMAGE_IDENTITY_KEYS)
        ):
            return False
    return True


def _audit_relations(
    corpora: Sequence[Mapping[str, Any]],
    *,
    index_factory: Callable[..., Any],
) -> dict[str, Any]:
    total_counts = {name: 0 for name in RELATION_NAMES}
    rows = []
    for corpus in corpora:
        name = str(corpus["name"])
        index = index_factory(corpus["simulation_relation_index_path"])
        try:
            identity = dict(index.identity)
            statistics = dict(index.relation_type_statistics())
        finally:
            index.close()
        counts = statistics.get("counts")
        if (
            not isinstance(counts, Mapping)
            or set(counts) != set(RELATION_NAMES)
            or any(type(count) is not int or count < 0 for count in counts.values())
        ):
            raise RelationAuditError(f"corpus[{name}] relation histogram schema differs")
        relation_row_count = statistics.get("relation_row_count")
        if (
            type(relation_row_count) is not int
            or relation_row_count <= 0
            or relation_row_count != sum(counts.values())
            or relation_row_count != identity.get("relation_row_count")
        ):
            raise RelationAuditError(f"corpus[{name}] relation histogram count differs")
        normalized_counts = {
            relation_name: int(counts[relation_name]) for relation_name in RELATION_NAMES
        }
        for relation_name, count in normalized_counts.items():
            total_counts[relation_name] += count
        rows.append(
            {
                "name": name,
                "storage_schema_version": str(
                    identity.get(
                        "storage_schema_version",
                        identity.get("schema_version", ""),
                    )
                ),
                "scene_count": int(identity["scene_count"]),
                "target_count": (
                    None if identity.get("target_count") is None else int(identity["target_count"])
                ),
                "training_pair_count": (
                    None
                    if identity.get("training_pair_count") is None
                    else int(identity["training_pair_count"])
                ),
                "relation_row_count": int(relation_row_count),
                "counts": normalized_counts,
            }
        )
    result = {
        "corpora": rows,
        "counts": total_counts,
        "relation_row_count": sum(total_counts.values()),
    }
    if not _validate_cached_audit(result, [str(row["name"]) for row in corpora]):
        raise RelationAuditError("relation audit result is internally inconsistent")
    return result


def audit_or_reuse(
    *,
    corpora: Sequence[Mapping[str, Any]],
    image_rows: Sequence[tuple[str, Path]],
    image_root: Path,
    receipt_path: Path,
    force: bool = False,
    index_factory: Callable[..., Any] = ComobSimulationRelationIndex,
    validator: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return ``("cached"|"audited", receipt)`` under an exclusive lock."""

    corpus_names = [str(corpus["name"]) for corpus in corpora]
    image_names = [name for name, _ in image_rows]
    if image_names != corpus_names or len(corpus_names) != len(set(corpus_names)):
        raise RelationAuditError("relation image order/names differ from the runtime descriptor")
    root = image_root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise RelationAuditError("relation image root is not a directory")
    receipt = receipt_path.expanduser()
    if not receipt.is_absolute():
        raise RelationAuditError("relation audit receipt path must be absolute")
    if receipt.is_symlink() or (receipt.exists() and not receipt.is_file()):
        raise RelationAuditError("relation audit receipt must be a regular file")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    validator_value = dict(validator or _validator_identity())

    lock_path = receipt.with_name(receipt.name + ".lock")
    if lock_path.is_symlink():
        raise RelationAuditError("relation audit lock cannot be a symlink")
    lock_flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        lock_flags |= os.O_NOFOLLOW
    lock_fd = os.open(lock_path, lock_flags, 0o660)
    try:
        os.fchmod(lock_fd, 0o660)
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        current_images = [
            _image_identity(
                name=name,
                path=path,
                image_root=root,
                include_sha256=False,
            )
            for name, path in image_rows
        ]
        cached_value: object = None
        if receipt.is_file() and not receipt.is_symlink():
            try:
                cached_value = json.loads(receipt.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                cached_value = None
        if not force and _cache_matches(
            cached_value,
            validator=validator_value,
            corpus_names=corpus_names,
            current_images=current_images,
        ):
            cached = dict(cached_value)
            audit = cached["audit"]
            print(
                "[COMOB-RELATION-AUDIT] cache-hit "
                f"receipt={receipt} rows={audit['relation_row_count']:,} "
                + " ".join(f"{name}={audit['counts'][name]:,}" for name in RELATION_NAMES),
                flush=True,
            )
            return "cached", cached

        reason = "forced" if force else "missing-or-identity-mismatch"
        print(
            f"[COMOB-RELATION-AUDIT] cache-miss reason={reason}; "
            "running full read-only relation validation",
            flush=True,
        )
        hashed_images = [
            _image_identity(
                name=name,
                path=path,
                image_root=root,
                include_sha256=True,
            )
            for name, path in image_rows
        ]
        audit = _audit_relations(corpora, index_factory=index_factory)
        final_images = [
            _image_identity(
                name=name,
                path=path,
                image_root=root,
                include_sha256=False,
            )
            for name, path in image_rows
        ]
        for hashed, final in zip(hashed_images, final_images):
            if any(hashed[key] != final[key] for key in IMAGE_IDENTITY_KEYS):
                raise RelationAuditError(f"relation image changed during audit: {hashed['path']}")
        value = {
            "schema_version": RECEIPT_SCHEMA,
            "audited_at": datetime.now(timezone.utc).isoformat(),
            "validator": validator_value,
            "corpus_order": corpus_names,
            "images": hashed_images,
            "audit": audit,
        }
        _atomic_json(receipt, value)
        print(
            "[COMOB-RELATION-AUDIT] complete "
            f"receipt={receipt} rows={audit['relation_row_count']:,} "
            + " ".join(f"{name}={audit['counts'][name]:,}" for name in RELATION_NAMES),
            flush=True,
        )
        return "audited", value
    finally:
        os.close(lock_fd)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--corpus-descriptor", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--relation-image", action="append", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    try:
        data_root = args.data_root.expanduser().resolve(strict=True)
        descriptor_path = args.corpus_descriptor.expanduser().resolve(strict=True)
        descriptor_root, corpora = load_descriptor(
            descriptor_path,
            dataset_root_override=data_root,
        )
        if descriptor_root != data_root:
            raise RelationAuditError("runtime descriptor root differs")
        audit_or_reuse(
            corpora=corpora,
            image_rows=_parse_image_rows(args.relation_image),
            image_root=args.image_root,
            receipt_path=args.receipt,
            force=bool(args.force),
            validator=_validator_identity(descriptor_path=descriptor_path),
        )
    except (
        OSError,
        ValueError,
        RelationAuditError,
        relation_module.ComobSimulationRelationError,
    ) as exc:
        raise SystemExit(f"[COMOB-RELATION-AUDIT][ERROR] {exc}") from exc


if __name__ == "__main__":
    main()
