"""Resolve COMOB item IDs back to their immutable appearance sources.

The composition cache intentionally stores only canonical triangle geometry.
Rendering RGB therefore has to re-open the original Trellis/3D-FRONT payload
to recover UVs, materials, and images.  This module keeps that lookup outside
the geometry contract and records the exact source identity used by Blender.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import struct
import unicodedata
import zipfile
from typing import Iterable


_HASH_PREFIX = b"COMOB-V2-HASH\0"
_PARTITION = {
    "HSSD": "HSSD",
    "ObjaverseXL_github": "OBJAVERSE_GITHUB",
    "ObjaverseXL_sketchfab": "OBJAVERSE_SKETCHFAB",
}


class AppearanceSourceError(ValueError):
    """An original material-bearing asset could not be resolved exactly."""


def _bytes_field(value: bytes) -> bytes:
    return b"B" + struct.pack(">I", len(value)) + value


def _text_field(value: str) -> bytes:
    encoded = unicodedata.normalize("NFC", value).encode("utf-8", "strict")
    return b"S" + struct.pack(">I", len(encoded)) + encoded


def _u64_field(value: int) -> bytes:
    if isinstance(value, bool) or not 0 <= value < 2**64:
        raise AppearanceSourceError("source identity contains an invalid u64")
    return b"U" + struct.pack(">Q", value)


def _hash(domain: str, fields: Iterable[bytes]) -> bytes:
    domain_bytes = domain.encode("utf-8", "strict")
    encoded = tuple(fields)
    frame = b"".join(
        (
            _HASH_PREFIX,
            struct.pack(">H", len(domain_bytes)),
            domain_bytes,
            struct.pack(">H", len(encoded)),
            *encoded,
        )
    )
    return hashlib.sha256(frame).digest()


def _shared_suffix(path: str) -> str:
    marker = "/shared/"
    if marker not in path:
        raise AppearanceSourceError("Trellis locator has no /shared/ component")
    suffix = path.split(marker, 1)[1]
    parts = suffix.split("/")
    if not suffix or any(part in {"", ".", ".."} for part in parts):
        raise AppearanceSourceError("Trellis locator is not a safe relative path")
    return suffix


def _trellis_item_id(
    *, manifest_digest: bytes, ordinal: int, raw_record: bytes, record: dict[str, str]
) -> tuple[str, str, str, str | None]:
    try:
        partition = _PARTITION[record["source"]]
        declared_digest = bytes.fromhex(record["sha256"])
        declared_size = int(record["size_bytes"])
    except (KeyError, ValueError) as exc:
        raise AppearanceSourceError("invalid Trellis manifest identity row") from exc
    archive = record["archive_path"]
    member = record["member_path"] or None
    locator = archive or record["local_path"]
    suffix = _shared_suffix(locator)
    fields = [
        _bytes_field(manifest_digest),
        _u64_field(ordinal),
        _bytes_field(hashlib.sha256(raw_record).digest()),
        _text_field(partition),
        _bytes_field(declared_digest),
        _u64_field(declared_size),
        _bytes_field(suffix.encode("utf-8", "strict")),
    ]
    if member is None:
        domain = "trellis-direct-source-id-v1"
        route_name = suffix
    else:
        domain = "trellis-archive-source-id-v1"
        fields.append(_bytes_field(member.encode("utf-8", "strict")))
        route_name = member
    return "src_" + _hash(domain, fields).hex(), partition, suffix, member


def _existing_payload(
    suffix: str,
    roots: tuple[Path, ...],
    *,
    member_path: str | None = None,
    archive_members_cache: dict[Path, frozenset[str] | None] | None = None,
) -> Path:
    """Resolve a payload, preferring a ZIP that actually contains its member.

    The Trellis roots can contain different snapshots of the same GitHub ZIP.
    Merely choosing the first existing container can therefore select a valid
    but incomplete archive even when a later root has the requested member.
    If no candidate contains the member, return a readable candidate so the
    caller's per-scene availability gate can record a granular rejection.
    """

    candidates = tuple(root / suffix for root in roots)
    existing = tuple(path.resolve() for path in candidates if path.is_file())
    if not existing:
        raise AppearanceSourceError(
            f"source payload is absent from all Trellis roots: {suffix}"
        )
    if member_path is None:
        return existing[0]

    cache = archive_members_cache if archive_members_cache is not None else {}
    first_readable: Path | None = None
    for path in existing:
        if path not in cache:
            try:
                with zipfile.ZipFile(path) as archive:
                    cache[path] = frozenset(archive.namelist())
            except (OSError, zipfile.BadZipFile):
                cache[path] = None
        members = cache[path]
        if members is None:
            continue
        if first_readable is None:
            first_readable = path
        if member_path in members:
            return path
    return first_readable or existing[0]


def resolve_appearance_sources(
    item_ids: Iterable[str],
    *,
    trellis_manifest: Path,
    front_groups: Path,
    front_root: Path,
    trellis_roots: Iterable[Path],
) -> dict[str, dict[str, object]]:
    """Resolve only the requested real-object IDs, rejecting incomplete joins."""

    wanted = set(item_ids)
    if not wanted or any(not value for value in wanted):
        raise AppearanceSourceError("appearance lookup needs non-empty item IDs")
    roots = tuple(path.resolve() for path in trellis_roots)
    if not roots:
        raise AppearanceSourceError("at least one Trellis source root is required")
    archive_members_cache: dict[Path, frozenset[str] | None] = {}
    data = trellis_manifest.read_bytes()
    if not data.endswith(b"\n") or b"\r" in data:
        raise AppearanceSourceError("Trellis manifest must use strict LF records")
    lines = data.splitlines()
    if not lines:
        raise AppearanceSourceError("Trellis manifest is empty")
    try:
        header = next(csv.reader([lines[0].decode("utf-8", "strict")]))
    except (UnicodeError, csv.Error) as exc:
        raise AppearanceSourceError("Trellis manifest header is invalid") from exc
    manifest_digest = hashlib.sha256(data).digest()
    result: dict[str, dict[str, object]] = {}
    for ordinal, raw_record in enumerate(lines[1:]):
        try:
            fields = next(csv.reader([raw_record.decode("utf-8", "strict")]))
        except (UnicodeError, csv.Error) as exc:
            raise AppearanceSourceError("Trellis manifest row is invalid") from exc
        if len(fields) != len(header):
            raise AppearanceSourceError("Trellis manifest field count changed")
        record = dict(zip(header, fields, strict=True))
        item_id, partition, suffix, member = _trellis_item_id(
            manifest_digest=manifest_digest,
            ordinal=ordinal,
            raw_record=raw_record,
            record=record,
        )
        if item_id not in wanted:
            continue
        route_name = member or suffix
        route_suffix = Path(route_name).suffix.lower()
        result[item_id] = {
            "schema": "comob-appearance-source-v1",
            "kind": "trellis",
            "item_id": item_id,
            "partition": partition,
            "container_path": str(
                _existing_payload(
                    suffix,
                    roots,
                    member_path=member,
                    archive_members_cache=archive_members_cache,
                )
            ),
            "container_sha256": (
                record["sha256"] if member is None else None
            ),
            "member_path": member,
            "route_suffix": route_suffix,
            "declared_payload_sha256": record["sha256"],
            "declared_payload_size": int(record["size_bytes"]),
            "manifest_sha256": manifest_digest.hex(),
        }
    unresolved = wanted - set(result)
    if unresolved:
        front_root = front_root.resolve()
        with front_groups.open("r", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                item_id = record.get("front_group_id")
                if item_id not in unresolved:
                    continue
                representative = record["representative"]
                room_path = front_root / representative["room_relative_path"]
                if not room_path.is_file():
                    raise AppearanceSourceError(
                        f"3D-FRONT room is unavailable: {room_path}"
                    )
                result[item_id] = {
                    "schema": "comob-appearance-source-v1",
                    "kind": "front-occurrence",
                    "item_id": item_id,
                    "partition": "3D_FRONT",
                    "container_path": str(room_path.resolve()),
                    "container_sha256": representative["room_sha256"],
                    "route_suffix": ".glb",
                    "node_name": representative["node_name"],
                    "room_instance_path": representative["room_instance_path"],
                    "uuid": representative["uuid"],
                }
                unresolved.remove(item_id)
                if not unresolved:
                    break
    if unresolved:
        raise AppearanceSourceError(
            "appearance sources are unresolved: " + ", ".join(sorted(unresolved))
        )
    return result
