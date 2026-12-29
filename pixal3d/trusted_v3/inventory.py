from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from types import FunctionType
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from ..datasets.fixed_grid_complete_partial import _validate_receipt_object
from ..datasets import fixed_grid_occluded_amodal as _fixed_grid_source
from ..utils.slat_occluded_amodal_contract import (
    array_payload_sha256,
    split_pair_key,
)
from ..utils import slat_occluded_amodal_join as _frozen_join
from .contract import (
    DOMAINS,
    TrustedV3ContractError,
    canonical_line,
    domain_digest,
    file_identity,
    pair_key_bytes,
    relative_file_ref,
    u8,
    u64,
    validate_artifact,
    with_self_digest,
)
from .path_io import (
    SecureFileSnapshot,
    ensure_real_directory,
    read_secure_regular_file,
    stat_secure_regular_file,
)


DEFAULT_BASE_INDEX_ROOT = Path(
    "datasets/3d-front/"
    "dataset_v1_scene_objects_training_index_scene_rayfill_v1"
)
DEFAULT_SCIENCE_RECEIPT = Path(
    "datasets/3d-front/metadata/"
    "receipts/"
    "complete_partial_filter_receipt_v2.json"
)
DEFAULT_LATENT_SNAPSHOT = Path(
    "datasets/3d-front/"
    "shape_latents/partial_completed_rooms_manifest_v1.json"
)
DEFAULT_SURFACE_INDEX = Path(
    "datasets/3d-front/"
    "slat_surface_field_bounded_cutoff10_v3/index.json"
)
DEFAULT_GEOMETRY_MANIFEST = Path(
    "datasets/3d-front/"
    "scene_objects/manifest.json"
)
DEFAULT_V1_JOIN_ROOT = Path(
    "datasets/3d-front/slat_occluded_amodal_join_v1"
)

CONTAINER_CODE = {
    "base": 1,
    "science": 2,
    "latent": 3,
    "surface": 4,
    "geometry": 5,
    "raw": 6,
    "v1_join": 7,
}
_FEATS_METADATA_DOMAIN = b"PIXAL3D-TRUSTED-V3-FEATS-BINDING\x00v1\x00"
_PROJECTION_METADATA_DOMAIN = b"PIXAL3D-TRUSTED-V3-PROJECTION-BINDING\x00v1\x00"


@dataclass(frozen=True)
class InventoryPaths:
    base_index_root: Path = DEFAULT_BASE_INDEX_ROOT
    science_receipt: Path = DEFAULT_SCIENCE_RECEIPT
    latent_snapshot: Path = DEFAULT_LATENT_SNAPSHOT
    surface_index: Path = DEFAULT_SURFACE_INDEX
    geometry_manifest: Path = DEFAULT_GEOMETRY_MANIFEST
    v1_join_root: Path = DEFAULT_V1_JOIN_ROOT


@dataclass(frozen=True)
class EntryRecord:
    ordinal: int
    sha256: str


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(
        read_secure_regular_file(path).payload.decode("utf-8")
    )
    if not isinstance(value, dict):
        raise TrustedV3ContractError(f"JSON root is not an object: {path}")
    return value


def _container(
    root_name: str,
    manifest_path: Path,
    root: Path,
    *,
    snapshot: SecureFileSnapshot | None = None,
) -> dict[str, Any]:
    code = CONTAINER_CODE[root_name]
    identity = (
        file_identity(manifest_path)
        if snapshot is None
        else {
            "size_bytes": int(snapshot.size_bytes),
            "sha256": snapshot.sha256,
            "st_dev": int(snapshot.device),
        }
    )
    root = ensure_real_directory(root)
    relative = manifest_path.relative_to(root)
    relative_text = PurePosixPath(relative).as_posix()
    digest = domain_digest(
        "container",
        u8(code),
        len(root_name.encode("utf-8")).to_bytes(4, "big") + root_name.encode("utf-8"),
        len(relative_text.encode("utf-8")).to_bytes(4, "big")
        + relative_text.encode("utf-8"),
        u64(identity["size_bytes"]),
        bytes.fromhex(identity["sha256"]),
    )
    return {
        "container_code": code,
        "root_name": root_name,
        "manifest_path": relative_text,
        "manifest_size_bytes": identity["size_bytes"],
        "manifest_sha256": identity["sha256"],
        "manifest_identity_sha256": digest,
    }


def _entry_digest(code: int, *parts: bytes) -> str:
    return hashlib.sha256(DOMAINS["entry"] + u8(code) + b"".join(parts)).hexdigest()


def _raw_file_ref(
    *, root: Path, relative_path: str, size_bytes: int, sha256: str
) -> dict[str, Any]:
    root = ensure_real_directory(root)
    path = root / relative_path
    path.relative_to(root)
    observed = stat_secure_regular_file(path)
    if int(observed.size_bytes) != int(size_bytes):
        raise TrustedV3ContractError(f"sealed raw file size differs: {relative_path}")
    return {
        "relative_path": relative_path,
        "size_bytes": int(size_bytes),
        "sha256": str(sha256),
        "st_dev": int(observed.device),
    }


class _SecureManifestReader:
    """Reuse frozen parsers while replacing every manifest read atomically."""

    def __init__(self) -> None:
        self._snapshots: dict[Path, tuple[Any, ...]] = {}

    @staticmethod
    def _identity(snapshot: SecureFileSnapshot) -> tuple[Any, ...]:
        return (
            snapshot.sha256,
            int(snapshot.size_bytes),
            int(snapshot.device),
            int(snapshot.inode),
            int(snapshot.mode),
            int(snapshot.mtime_ns),
        )

    @staticmethod
    def _path(path: str | Path) -> Path:
        value = Path(path)
        if not value.is_absolute():
            raise TrustedV3ContractError("manifest path is not absolute")
        return value

    def snapshot(self, path: str | Path) -> SecureFileSnapshot:
        value = self._path(path)
        observed = read_secure_regular_file(value)
        identity = self._identity(observed)
        prior = self._snapshots.get(value)
        if prior is not None and prior != identity:
            raise TrustedV3ContractError(
                f"manifest changed between parse and identity bind: {value}"
            )
        self._snapshots[value] = identity
        return observed

    def json(self, path: str | Path) -> dict[str, Any]:
        value = self._path(path)
        try:
            parsed = json.loads(self.snapshot(value).payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrustedV3ContractError(f"cannot parse manifest JSON: {value}") from exc
        if not isinstance(parsed, dict):
            raise TrustedV3ContractError(f"manifest JSON root differs: {value}")
        return parsed

    def stable_snapshot(
        self, path: str | Path
    ) -> tuple[SecureFileSnapshot, dict[str, Any]]:
        snapshot = self.snapshot(path)
        return snapshot, {
            "size_bytes": int(snapshot.size_bytes),
            "sha256": snapshot.sha256,
            "st_dev": int(snapshot.device),
        }

    def file_identity(self, path: str | Path) -> dict[str, Any]:
        return self.stable_snapshot(path)[1]

    def confined_child(self, root: Path, *parts: str) -> Path:
        sealed_root = ensure_real_directory(root)
        relative = PurePosixPath(*parts)
        if (
            relative.is_absolute()
            or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise TrustedV3ContractError("manifest hierarchy path is unsafe")
        candidate = sealed_root.joinpath(*relative.parts)
        self.snapshot(candidate)
        return candidate

    def read_base_index(
        self,
        root: Path,
        *,
        expected_manifest_sha256: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
        sealed_root = ensure_real_directory(root)
        manifest_snapshot = self.snapshot(sealed_root / "manifest.json")
        if manifest_snapshot.sha256 != expected_manifest_sha256:
            raise TrustedV3ContractError("base manifest differs from receipt")
        manifest = _fixed_grid_source._read_json(
            manifest_snapshot.payload, label="trusted base manifest"
        )
        if (
            manifest.get("schema_version")
            != _fixed_grid_source.TRAINING_INDEX_SCHEMA
            or manifest.get("complete") is not True
            or manifest.get("split") != "train"
            or not _fixed_grid_source._is_sha256(
                manifest.get("records_sha256")
            )
            or not isinstance(manifest.get("record_count"), int)
            or int(manifest["record_count"]) <= 0
        ):
            raise TrustedV3ContractError("base training index differs")
        records_name = _fixed_grid_source._safe_relative(
            manifest.get("records_filename", "records.jsonl"),
            name="records_filename",
        )
        records_path = sealed_root.joinpath(*PurePosixPath(records_name).parts)
        records_snapshot = self.snapshot(records_path)
        if records_snapshot.sha256 != manifest["records_sha256"]:
            raise TrustedV3ContractError("base records SHA differs")
        if not records_snapshot.payload.endswith(b"\n"):
            raise TrustedV3ContractError("base records framing differs")
        records: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, line in enumerate(records_snapshot.payload.splitlines()):
            record = _fixed_grid_source._base_record(
                _fixed_grid_source._read_json(
                    line, label=f"trusted base record:{index}"
                ),
                index=index,
            )
            key = str(record["pair_key"])
            if key in seen:
                raise TrustedV3ContractError("base pair key is duplicated")
            seen.add(key)
            records.append(record)
        if len(records) != int(manifest["record_count"]):
            raise TrustedV3ContractError("base record count differs")
        return manifest, records, records_snapshot.sha256

    @staticmethod
    def _clone(
        function: Callable[..., Any], globals_table: dict[str, Any]
    ) -> Callable[..., Any]:
        cloned = FunctionType(
            function.__code__,
            globals_table,
            function.__name__,
            function.__defaults__,
            function.__closure__,
        )
        cloned.__kwdefaults__ = function.__kwdefaults__
        return cloned

    def loaders(self) -> tuple[Callable[..., Any], ...]:
        globals_table = dict(vars(_frozen_join))
        globals_table.update(
            {
                "_read_json": self.json,
                "_file_identity": self.file_identity,
                "_stable_snapshot": self.stable_snapshot,
                "_confined_child": self.confined_child,
                "_read_base_index": self.read_base_index,
            }
        )
        globals_table["_json_with_identity"] = self._clone(
            _frozen_join._json_with_identity, globals_table
        )
        return tuple(
            self._clone(function, globals_table)
            for function in (
                _frozen_join._load_receipt_bound_base_index,
                _frozen_join._load_latent_inventory,
                _frozen_join._load_surface_inventory,
                _frozen_join._load_geometry_inventory,
            )
        )

    def revalidate(self) -> None:
        """Detect any manifest replacement after its first bound snapshot."""
        for path, expected in tuple(self._snapshots.items()):
            if self._identity(read_secure_regular_file(path)) != expected:
                raise TrustedV3ContractError(
                    f"manifest changed before inventory closure: {path}"
                )


class TrustedCandidateInventory:
    """Authenticate source manifests once and expose lightweight pair metadata."""

    def __init__(self, paths: InventoryPaths = InventoryPaths()) -> None:
        raw_paths = {name: Path(value) for name, value in vars(paths).items()}
        for name in ("base_index_root", "v1_join_root"):
            ensure_real_directory(raw_paths[name])
        self.paths = InventoryPaths(**raw_paths)
        self._manifest_reader = _SecureManifestReader()
        self.receipt = self._manifest_reader.json(self.paths.science_receipt)

        latent_header = self._manifest_reader.json(self.paths.latent_snapshot)
        geometry_header = self._manifest_reader.json(self.paths.geometry_manifest)
        ensure_real_directory(Path(latent_header["source_latent_root"]))
        ensure_real_directory(Path(geometry_header["output_root"]))
        ensure_real_directory(self.paths.surface_index.parent)
        (
            load_base,
            load_latent,
            load_surface,
            load_geometry,
        ) = self._manifest_reader.loaders()
        (
            self.base_manifest,
            self.base_records,
            self.base_hierarchy,
        ) = load_base(
            self.paths.base_index_root, self.receipt
        )
        _validate_receipt_object(self.receipt, records=self.base_records)
        (
            self.latent_root,
            self.latent_rows,
            self.latent_hierarchy,
        ) = load_latent(self.paths.latent_snapshot)
        self.surface_root, self.surface_rows = load_surface(
            self.paths.surface_index
        )
        self.geometry_root, self.geometry_rows = load_geometry(
            self.paths.geometry_manifest
        )
        self.raw_root = ensure_real_directory(self.base_manifest["dataset_root"])
        self.surface_payload_root = self.paths.surface_index.parent
        ensure_real_directory(self.latent_root)
        ensure_real_directory(self.surface_payload_root)
        ensure_real_directory(self.geometry_root)

        self.base_by_key: dict[str, dict[str, Any]] = {}
        self.base_entries: dict[str, EntryRecord] = {}
        self.base_line_sha256: dict[str, str] = {}
        records_path = self.paths.base_index_root / self.base_manifest["records_filename"]
        records_payload = self._manifest_reader.snapshot(records_path).payload
        for ordinal, raw in enumerate(records_payload.splitlines(keepends=True)):
            if not raw.endswith(b"\n") or raw == b"\n":
                raise TrustedV3ContractError("base index line framing differs")
            row = self.base_records[ordinal]
            key = str(row["pair_key"])
            if key in self.base_by_key:
                raise TrustedV3ContractError("base pair key is duplicated")
            self.base_by_key[key] = row
            self.base_entries[key] = EntryRecord(
                ordinal=ordinal,
                sha256=_entry_digest(1, canonical_line(row)),
            )
            self.base_line_sha256[key] = hashlib.sha256(raw).hexdigest()

        science_rows = self.receipt["raw_source_evidence"]["science_eligible_pairs"]
        self.science_by_key = {str(row["pair_key"]): row for row in science_rows}
        self.science_entries = {
            str(row["pair_key"]): EntryRecord(
                ordinal=ordinal,
                sha256=_entry_digest(2, canonical_line(row)),
            )
            for ordinal, row in enumerate(science_rows)
        }
        scene_rows = self.receipt["raw_source_evidence"]["scene_views"]
        self.scene_views = {
            (str(row["scene_id"]), int(row["view_index"])): row
            for row in scene_rows
        }
        self.scene_entries = {
            (str(row["scene_id"]), int(row["view_index"])): EntryRecord(
                ordinal=ordinal,
                sha256=_entry_digest(6, canonical_line(row)),
            )
            for ordinal, row in enumerate(scene_rows)
        }

        self.latent_entries = {
            key: EntryRecord(
                ordinal=ordinal,
                sha256=_entry_digest(
                    3,
                    canonical_line(
                        {k: v for k, v in row.items() if k != "object_manifest_path"}
                    ),
                ),
            )
            for ordinal, (key, row) in enumerate(self.latent_rows.items())
        }
        surface_scene_ordinals = {
            str(row["scene_id"]): ordinal
            for ordinal, row in enumerate(self.surface_root["scenes"])
        }
        surface_flat = list(self.surface_root["entries"])
        self.surface_entries = {
            str(row["pair_key"]): EntryRecord(
                ordinal=ordinal,
                sha256=_entry_digest(
                    4,
                    u64(surface_scene_ordinals[str(row["scene_id"])]),
                    u64(int(row["pair_ordinal"])),
                    canonical_line(row),
                ),
            )
            for ordinal, row in enumerate(surface_flat)
        }
        object_paths = sorted(
            {Path(row["object_manifest_path"]) for row in self.geometry_rows.values()},
            key=os.fsencode,
        )
        object_ordinals = {path: ordinal for ordinal, path in enumerate(object_paths)}
        self.geometry_entries = {
            key: EntryRecord(
                ordinal=ordinal,
                sha256=_entry_digest(
                    5,
                    u64(object_ordinals[Path(row["object_manifest_path"])]),
                    u64(int(row["view_index"])),
                    canonical_line(row["pair"]),
                ),
            )
            for ordinal, (key, row) in enumerate(self.geometry_rows.items())
        }
        self.geometry_object_ordinals = object_ordinals

        self.candidate_keys = tuple(
            sorted(self.surface_rows, key=pair_key_bytes)
        )
        if len(self.candidate_keys) != 278_416:
            raise TrustedV3ContractError("trusted candidate universe count differs")
        for key in self.candidate_keys:
            if not all(
                key in source
                for source in (
                    self.base_by_key,
                    self.latent_rows,
                    self.geometry_rows,
                )
            ):
                raise TrustedV3ContractError(f"candidate metadata join is incomplete: {key}")
        self.partial_keys = frozenset(self.science_by_key) & frozenset(
            self.candidate_keys
        )
        if len(self.partial_keys) != 120_626:
            raise TrustedV3ContractError("trusted partial stratum count differs")
        self.complete_only_keys = frozenset(self.candidate_keys) - self.partial_keys
        if len(self.complete_only_keys) != 157_790:
            raise TrustedV3ContractError("trusted complete-only stratum count differs")

        self.containers = {
            "base": _container(
                "base", self.paths.base_index_root / "manifest.json",
                self.paths.base_index_root,
                snapshot=self._manifest_reader.snapshot(
                    self.paths.base_index_root / "manifest.json"
                ),
            ),
            "science": _container(
                "science", self.paths.science_receipt,
                self.paths.science_receipt.parent,
                snapshot=self._manifest_reader.snapshot(self.paths.science_receipt),
            ),
            "raw": _container(
                "raw", self.paths.science_receipt,
                self.paths.science_receipt.parent,
                snapshot=self._manifest_reader.snapshot(self.paths.science_receipt),
            ),
            "latent": _container(
                "latent", self.paths.latent_snapshot,
                self.paths.latent_snapshot.parent,
                snapshot=self._manifest_reader.snapshot(self.paths.latent_snapshot),
            ),
            "surface": _container(
                "surface", self.paths.surface_index,
                self.paths.surface_index.parent,
                snapshot=self._manifest_reader.snapshot(self.paths.surface_index),
            ),
            "geometry": _container(
                "geometry", self.paths.geometry_manifest,
                self.paths.geometry_manifest.parent,
                snapshot=self._manifest_reader.snapshot(self.paths.geometry_manifest),
            ),
            "v1_join": _container(
                "v1_join", self.paths.v1_join_root / "manifest.json",
                self.paths.v1_join_root,
                snapshot=self._manifest_reader.snapshot(
                    self.paths.v1_join_root / "manifest.json"
                ),
            ),
        }
        self._manifest_reader.revalidate()
        self._camera_declared_cache: dict[Path, tuple[str, ...]] = {}

    def __len__(self) -> int:
        return len(self.candidate_keys)

    def _declared_objects(self, camera_path: Path) -> tuple[str, ...]:
        cached = self._camera_declared_cache.get(camera_path)
        if cached is not None:
            return cached
        snapshot = self._manifest_reader.snapshot(camera_path)
        document = self._manifest_reader.json(camera_path)
        raw = document.get("object_ids", document.get("objects"))
        if not isinstance(raw, list):
            raw = document.get("declared_object_ids")
        if not isinstance(raw, list):
            from ..datasets.fixed_grid_occluded_amodal import _camera_contract

            _, values = _camera_contract(snapshot.payload)
            result = tuple(values)
        else:
            result = tuple(str(value) for value in raw)
        self._camera_declared_cache[camera_path] = result
        return result

    def _target_metadata(self, pair_key: str) -> tuple[int, str, dict[str, Any]]:
        scene_id, target_id, view_index = split_pair_key(pair_key)
        geometry = self.geometry_rows[pair_key]
        object_path = Path(geometry["object_manifest_path"])
        object_document = self._manifest_reader.json(object_path)
        instance_id = int(object_document["instance_label"])
        target_relative = PurePosixPath(
            scene_id, "objects", target_id, f"rgb_{view_index:04d}.webp"
        ).as_posix()
        target_path = self.raw_root / target_relative
        science = self.science_by_key.get(pair_key)
        if science is not None:
            if (
                target_relative != science["full_rgba_relative_path"]
                or instance_id != int(science["target_instance_id"])
            ):
                raise TrustedV3ContractError("science target metadata differs")
            target_ref = _raw_file_ref(
                root=self.raw_root,
                relative_path=target_relative,
                size_bytes=int(science["full_rgba_size"]),
                sha256=str(science["full_rgba_sha256"]),
            )
        else:
            target_ref = relative_file_ref(target_path, self.raw_root)
        return instance_id, target_relative, target_ref

    def compact_row(
        self,
        pair_key: str,
        *,
        trust_state: str,
        exact_latent_hashes: Mapping[str, str] | None = None,
        exact_surface_span: tuple[int, int] | None = None,
        exact_projection_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Build one closed compact row without decoding unsampled payloads."""
        if pair_key not in self.surface_rows:
            raise TrustedV3ContractError("pair is outside the candidate universe")
        if trust_state not in {"sampled_accepted", "unsampled_assumed_valid"}:
            raise TrustedV3ContractError("rejected pairs cannot enter compact rows")
        scene_id, target_id, view_index = split_pair_key(pair_key)
        room_id = scene_id.split("/", 1)[1]
        base = self.base_by_key[pair_key]
        base_entry = self.base_entries[pair_key]
        latent = self.latent_rows[pair_key]
        latent_entry = self.latent_entries[pair_key]
        surface = self.surface_rows[pair_key]
        surface_entry = self.surface_entries[pair_key]
        geometry = self.geometry_rows[pair_key]
        geometry_entry = self.geometry_entries[pair_key]
        scene = self.scene_views[(scene_id, view_index)]
        scene_entry = self.scene_entries[(scene_id, view_index)]
        instance_id, target_relative, target_ref = self._target_metadata(pair_key)

        token_count = int(latent["token_count"])
        latent_path = (
            Path(latent["object_manifest_path"]).parent / str(latent["latent_path"])
        )
        latent_ref = relative_file_ref(latent_path, self.latent_root)
        if (
            latent_ref["size_bytes"] != int(latent["latent_size_bytes"])
            or latent_ref["sha256"] != latent["latent_sha256"]
        ):
            raise TrustedV3ContractError("latent file differs from manifest")
        hashes = dict(exact_latent_hashes or {})
        coords_hash = hashes.get("coords_payload_sha256", surface["latent_coords_sha256"])
        combined_hash = hashes.get(
            "coords_feats_payload_sha256", surface["latent_payload_sha256"]
        )
        feats_hash = hashes.get(
            "feats_payload_sha256",
            hashlib.sha256(
                _FEATS_METADATA_DOMAIN
                + bytes.fromhex(str(latent["coords_feats_payload_sha256"]))
                + bytes.fromhex(str(surface["latent_payload_sha256"]))
            ).hexdigest(),
        )

        surface_path = self.surface_payload_root / surface["relative_scene_shard"]
        surface_ref = relative_file_ref(surface_path, self.surface_payload_root)
        if surface_ref["sha256"] != surface["scene_shard_sha256"]:
            raise TrustedV3ContractError("surface shard differs from index")
        if exact_surface_span is None:
            row_start, row_stop = int(surface["pair_ordinal"]), int(surface["pair_ordinal"]) + 1
        else:
            row_start, row_stop = map(int, exact_surface_span)

        condition_path = Path(geometry["condition_path"])
        object_path = Path(geometry["object_manifest_path"])
        condition_ref = relative_file_ref(condition_path, self.geometry_root)
        object_ref = relative_file_ref(object_path, self.geometry_root)
        object_snapshot = self._manifest_reader.snapshot(object_path)
        if any(
            object_ref[name] != expected
            for name, expected in (
                ("size_bytes", int(object_snapshot.size_bytes)),
                ("sha256", object_snapshot.sha256),
                ("st_dev", int(object_snapshot.device)),
            )
        ):
            raise TrustedV3ContractError(
                "geometry object parse/binding snapshot differs"
            )
        local_to_world = np.ascontiguousarray(latent["local_to_world"], dtype=np.float64)
        projection_binding = exact_projection_sha256 or hashlib.sha256(
            _PROJECTION_METADATA_DOMAIN
            + bytes.fromhex(str(base["condition_sha256"]))
            + bytes.fromhex(str(base["crop_sha256"]))
            + bytes.fromhex(array_payload_sha256(local_to_world))
        ).hexdigest()

        camera_ref = _raw_file_ref(
            root=self.raw_root,
            relative_path=str(scene["camera_relative_path"]),
            size_bytes=int(scene["camera_size"]),
            sha256=str(scene["camera_sha256"]),
        )
        rgb_ref = _raw_file_ref(
            root=self.raw_root,
            relative_path=str(scene["scene_rgb_relative_path"]),
            size_bytes=int(scene["scene_rgb_size"]),
            sha256=str(scene["scene_rgb_sha256"]),
        )
        owner_ref = _raw_file_ref(
            root=self.raw_root,
            relative_path=str(scene["instance_relative_path"]),
            size_bytes=int(scene["instance_size"]),
            sha256=str(scene["instance_sha256"]),
        )
        declared = self._declared_objects(self.raw_root / scene["camera_relative_path"])
        declared_sha = hashlib.sha256(canonical_line(list(declared))).hexdigest()
        object_ordinal = self.geometry_object_ordinals[object_path]

        row = {
            "schema_version": "pixal3d_slat_trusted_compact_row_v3",
            "pair_key": pair_key,
            "scene_id": scene_id,
            "room_id": room_id,
            "target_id": target_id,
            "view_index": view_index,
            "target_instance_id": instance_id,
            "latent_token_load": token_count,
            "partial_membership": pair_key in self.partial_keys,
            "trust_state": trust_state,
            "base_binding": {
                "container": self.containers["base"],
                "entry_ordinal": base_entry.ordinal,
                "entry_sha256": base_entry.sha256,
                "record_ordinal": base_entry.ordinal,
                "record_sha256": self.base_line_sha256[pair_key],
                "condition_sha256": str(base["condition_sha256"]),
                "crop_sha256": str(base["crop_sha256"]),
            },
            "latent_binding": {
                "container": self.containers["latent"],
                "entry_ordinal": latent_entry.ordinal,
                "entry_sha256": latent_entry.sha256,
                "relative_path": latent_ref["relative_path"],
                "file": latent_ref,
                "coords_shape": [token_count, 3],
                "coords_dtype": "int32",
                "coords_payload_sha256": coords_hash,
                "feats_shape": [token_count, 32],
                "feats_dtype": "float32",
                "feats_payload_sha256": feats_hash,
                "coords_feats_payload_sha256": combined_hash,
            },
            "surface_binding": {
                "container": self.containers["surface"],
                "entry_ordinal": surface_entry.ordinal,
                "entry_sha256": surface_entry.sha256,
                "scene_relative_path": surface_ref["relative_path"],
                "file": surface_ref,
                "pair_ordinal": int(surface["pair_ordinal"]),
                "logical_key_sha256": hashlib.sha256(
                    canonical_line(surface["logical_key"])
                ).hexdigest(),
                "row_start": row_start,
                "row_stop": row_stop,
                "latent_coords_sha256": str(surface["latent_coords_sha256"]),
                "latent_payload_sha256": str(surface["latent_payload_sha256"]),
                "target_transform_sha256": str(surface["target_transform_sha256"]),
                "context_closure_sha256": str(surface["context_closure_sha256"]),
                "query_runtime_identity_digest": str(
                    self.surface_root["query_runtime_identity_digest"]
                ),
            },
            "geometry_binding": {
                "container": self.containers["geometry"],
                "entry_ordinal": geometry_entry.ordinal,
                "entry_sha256": geometry_entry.sha256,
                "object_entry_ordinal": object_ordinal,
                "object_entry_sha256": hashlib.sha256(
                    canonical_line(self._manifest_reader.json(object_path))
                ).hexdigest(),
                "condition_relative_path": condition_ref["relative_path"],
                "condition_file": condition_ref,
                "object_manifest_relative_path": object_ref["relative_path"],
                "object_manifest_file": object_ref,
                "local_to_world_sha256": array_payload_sha256(local_to_world),
                "camera_projection_sha256": projection_binding,
            },
            "scene_view_binding": {
                "container": self.containers["raw"],
                "entry_ordinal": scene_entry.ordinal,
                "entry_sha256": scene_entry.sha256,
                "room_relative_path": scene_id,
                "camera_file": camera_ref,
                "scene_rgb_file": rgb_ref,
                "owner_file": owner_ref,
                "declared_instance_ids_sha256": declared_sha,
            },
            "target_binding": {
                "container": self.containers["geometry"],
                "entry_ordinal": geometry_entry.ordinal,
                "entry_sha256": geometry_entry.sha256,
                "object_manifest_relative_path": object_ref["relative_path"],
                "object_manifest_file": object_ref,
                "target_rgba_relative_path": target_relative,
                "target_rgba_file": target_ref,
            },
        }
        row = with_self_digest("compact_row", row, "row_sha256")
        return validate_artifact("compact_row", row)

    def iter_compact_rows(
        self, state_by_key: Mapping[str, str]
    ) -> Iterator[dict[str, Any]]:
        for key in self.candidate_keys:
            state = state_by_key[key]
            if state == "sampled_rejected":
                continue
            yield self.compact_row(key, trust_state=state)


__all__ = [
    "DEFAULT_BASE_INDEX_ROOT",
    "DEFAULT_GEOMETRY_MANIFEST",
    "DEFAULT_LATENT_SNAPSHOT",
    "DEFAULT_SCIENCE_RECEIPT",
    "DEFAULT_SURFACE_INDEX",
    "DEFAULT_V1_JOIN_ROOT",
    "EntryRecord",
    "InventoryPaths",
    "TrustedCandidateInventory",
]
