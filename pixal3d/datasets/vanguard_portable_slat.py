"""Portable 3D-FRONT Shape-SLat subset loader."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import torch
from torch.utils.data import Dataset

from ..modules.slat_surface_field import SurfaceFieldSpec
from ..trusted_v3.contract import canonical_line, validate_artifact
from ..trusted_v3.dataset import CompactRowMaterializer
from ..trusted_v3.probe import (
    FatalTrustedV3Error,
    RecoverableTrustedPairError,
)
from ..trusted_v3.reference import NORMALIZATION_VALUE_SHA256
from .three_d_front_slat_occluded_amodal import (
    ThreeDFrontSLatOccludedAmodalDataset,
)


class VanguardPortableSLatDatasetError(RuntimeError):
    """Raised when portable subset bytes or model-facing data are invalid."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_file(root: Path, relative_path: str) -> Path:
    relative = PurePosixPath(relative_path)
    if (
        not relative_path
        or relative.is_absolute()
        or relative.as_posix() != relative_path
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise VanguardPortableSLatDatasetError(
            f"unsafe portable relative path: {relative_path!r}"
        )
    path = root.joinpath(*relative.parts)
    if path.is_symlink():
        raise VanguardPortableSLatDatasetError(
            f"portable payload leaf cannot be a symlink: {relative_path}"
        )
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise VanguardPortableSLatDatasetError(
            "portable payload escaped its root"
        ) from exc
    if not resolved.is_file():
        raise VanguardPortableSLatDatasetError(
            f"portable payload is not a regular file: {relative_path}"
        )
    return resolved


def _bind_device(record: dict[str, Any], path: Path) -> None:
    """Replace only the transport-dependent filesystem device number."""
    record["st_dev"] = int(path.stat().st_dev)


def _rebind_transport_devices(
    source: Mapping[str, Any], roots: Mapping[str, Path]
) -> dict[str, Any]:
    """Return a row whose file-device fields describe the mounted copy.

    The source compact row is schema/self-hash validated before this function.
    Size and SHA fields are never changed and are checked again by the frozen
    materializer when each leaf is opened.
    """

    row = copy.deepcopy(dict(source))
    scene = row["scene_view_binding"]
    for name in ("camera_file", "owner_file", "scene_rgb_file"):
        record = scene[name]
        _bind_device(record, _safe_file(roots["raw"], record["relative_path"]))

    target_rgba = row["target_binding"]["target_rgba_file"]
    _bind_device(
        target_rgba,
        _safe_file(roots["raw"], target_rgba["relative_path"]),
    )

    geometry = row["geometry_binding"]
    for name in ("condition_file", "object_manifest_file"):
        record = geometry[name]
        _bind_device(
            record,
            _safe_file(roots["geometry"], record["relative_path"]),
        )
    row["target_binding"]["object_manifest_file"]["st_dev"] = geometry[
        "object_manifest_file"
    ]["st_dev"]

    latent = row["latent_binding"]["file"]
    _bind_device(
        latent,
        _safe_file(roots["latent"], row["latent_binding"]["relative_path"]),
    )
    surface = row["surface_binding"]["file"]
    _bind_device(
        surface,
        _safe_file(
            roots["surface"], row["surface_binding"]["scene_relative_path"]
        ),
    )
    return row


class VanguardPortableSLatDataset(Dataset):
    """Exact 3:7 logical stream over a relocatable compact-row subset."""

    allows_strict_native_resume_after_topology_migration = True
    requires_exact_unprefetched_resume = True
    value_range = (0.0, 1.0)

    def __init__(
        self,
        bundle_root: str | Path,
        *,
        normalization: Mapping[str, Any],
        surface_field_control: Mapping[str, Any],
        complete_variant_weight: int = 3,
        partial_variant_weight: int = 7,
        max_recoverable_fallbacks: int = 16,
    ) -> None:
        super().__init__()
        self.bundle_root = Path(bundle_root).expanduser()
        if self.bundle_root.is_symlink():
            raise VanguardPortableSLatDatasetError(
                "bundle root cannot be a symlink"
            )
        self.bundle_root = self.bundle_root.resolve(strict=True)
        if not self.bundle_root.is_dir():
            raise VanguardPortableSLatDatasetError(
                "bundle root is not a directory"
            )
        self.complete_variant_weight = int(complete_variant_weight)
        self.partial_variant_weight = int(partial_variant_weight)
        if (self.complete_variant_weight, self.partial_variant_weight) != (3, 7):
            raise VanguardPortableSLatDatasetError(
                "portable active trainer currently requires exact 3:7"
            )
        self.variant_period = 10
        self.max_recoverable_fallbacks = int(max_recoverable_fallbacks)
        if self.max_recoverable_fallbacks < 0:
            raise VanguardPortableSLatDatasetError(
                "max_recoverable_fallbacks cannot be negative"
            )

        root_manifest_path = _safe_file(self.bundle_root, "manifest.json")
        try:
            self.bundle_manifest = json.loads(
                root_manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise VanguardPortableSLatDatasetError(
                "cannot decode portable bundle manifest"
            ) from exc
        if (
            self.bundle_manifest.get("schema_version")
            != "pixal3d-vanguard-ss-slat-subset-v1"
            or self.bundle_manifest.get("status") != "complete"
            or int(self.bundle_manifest.get("pair_count", -1)) <= 0
        ):
            raise VanguardPortableSLatDatasetError(
                "portable bundle manifest is incomplete or foreign"
            )
        self.bundle_manifest_sha256 = _sha256_file(root_manifest_path)

        rows_root = self.bundle_root / "indexes" / "slat_source_rows"
        if rows_root.is_symlink():
            raise VanguardPortableSLatDatasetError(
                "portable SLat rows root cannot be a symlink"
            )
        rows_root = rows_root.resolve(strict=True)
        try:
            rows_root.relative_to(self.bundle_root)
        except ValueError as exc:
            raise VanguardPortableSLatDatasetError(
                "portable SLat rows root escaped the bundle"
            ) from exc
        rows_manifest_path = _safe_file(rows_root, "manifest.json")
        try:
            rows_manifest = json.loads(
                rows_manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise VanguardPortableSLatDatasetError(
                "cannot decode portable SLat rows manifest"
            ) from exc
        rows_path = _safe_file(rows_root, str(rows_manifest["rows_filename"]))
        if _sha256_file(rows_path) != str(rows_manifest["rows_sha256"]):
            raise VanguardPortableSLatDatasetError(
                "portable SLat compact rows SHA differs"
            )
        rows = []
        with rows_path.open("rb") as handle:
            for ordinal, raw in enumerate(handle):
                if not raw.endswith(b"\n"):
                    raise VanguardPortableSLatDatasetError(
                        f"compact row {ordinal} is not newline terminated"
                    )
                try:
                    row = json.loads(raw.decode("utf-8"))
                    validate_artifact("compact_row", row)
                except Exception as exc:
                    raise VanguardPortableSLatDatasetError(
                        f"compact row {ordinal} is invalid"
                    ) from exc
                if row.get("partial_membership") is not True:
                    raise VanguardPortableSLatDatasetError(
                        "portable 3:7 subset contains a non-partial pair"
                    )
                rows.append(row)
        if len(rows) != int(rows_manifest["row_count"]) or len(rows) != int(
            self.bundle_manifest["pair_count"]
        ):
            raise VanguardPortableSLatDatasetError(
                "portable SLat row count differs"
            )
        self._rows = tuple(rows)
        self.pair_keys = tuple(str(row["pair_key"]) for row in rows)
        if list(self.pair_keys) != sorted(
            self.pair_keys, key=lambda value: value.encode("utf-8")
        ) or len(set(self.pair_keys)) != len(self.pair_keys):
            raise VanguardPortableSLatDatasetError(
                "portable pair keys are not unique UTF-8 order"
            )
        self.physical_loads = tuple(
            int(row["latent_token_load"]) for row in rows
        )
        self.loads = tuple(
            load for load in self.physical_loads for _ in range(self.variant_period)
        )

        self.roots = {
            "raw": self.bundle_root / "data" / "raw",
            "geometry": self.bundle_root / "data" / "geometry",
            "latent": self.bundle_root / "data" / "slat_latent",
            "surface": self.bundle_root / "data" / "surface",
        }
        for name, path in tuple(self.roots.items()):
            if path.is_symlink():
                raise VanguardPortableSLatDatasetError(
                    f"portable source root cannot be a symlink: {name}"
                )
            self.roots[name] = path.resolve(strict=True)
        geometry_manifest = _safe_file(self.roots["geometry"], "manifest.json")
        normalization_value = dict(normalization)
        if hashlib.sha256(canonical_line(normalization_value)).hexdigest() != (
            NORMALIZATION_VALUE_SHA256
        ):
            raise VanguardPortableSLatDatasetError(
                "portable released normalization differs"
            )
        self.normalization = normalization_value
        self.surface_field_control = dict(surface_field_control)
        surface_spec = SurfaceFieldSpec.from_value(
            self.surface_field_control, nominal_grid_resolution=64
        )
        self.materializer = CompactRowMaterializer(
            roots=self.roots,
            geometry_manifest=geometry_manifest,
            normalization=self.normalization,
            portable_source_relocation=True,
        )
        self.surface_field_dataset_identity = {
            "schema_version": "pixal3d_vanguard_portable_slat_dataset_v1",
            "bundle_manifest_sha256": self.bundle_manifest_sha256,
            "rows_sha256": str(rows_manifest["rows_sha256"]),
            "pair_count": len(self._rows),
            "logical_period": self.variant_period,
            "complete_occurrences": self.complete_variant_weight,
            "partial_occurrences": self.partial_variant_weight,
            "field_contract_digest": surface_spec.digest_hex,
            "model_nominal_grid_resolution": 64,
            "model_pe_mode": "rope",
            "dino_projection_grid_resolution": 64,
            "relocation_policy": "sha-size-schema-without-path-st_dev-v1",
        }
        self._resume_rows_manifest = copy.deepcopy(rows_manifest)
        self._resume_sealed_files = (
            (
                self.bundle_root,
                "manifest.json",
                self.bundle_manifest_sha256,
            ),
            (
                rows_root,
                "manifest.json",
                _sha256_file(rows_manifest_path),
            ),
            (
                rows_root,
                str(rows_manifest["rows_filename"]),
                str(rows_manifest["rows_sha256"]),
            ),
            (
                self.roots["geometry"],
                "manifest.json",
                _sha256_file(geometry_manifest),
            ),
        )

    def __len__(self) -> int:
        return len(self._rows) * self.variant_period

    def _address(self, logical_index: int) -> tuple[int, str, int]:
        index = int(logical_index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        physical_index, offset = divmod(index, self.variant_period)
        if offset < self.complete_variant_weight:
            return physical_index, "complete", offset
        return (
            physical_index,
            "partial",
            offset - self.complete_variant_weight,
        )

    def variant_at(self, logical_index: int) -> str:
        return self._address(logical_index)[1]

    def sample_key_at(self, logical_index: int) -> str:
        physical_index, variant, occurrence = self._address(logical_index)
        return (
            f"vanguard:{self.pair_keys[physical_index]}:"
            f"{variant}:{occurrence}"
        )

    def resume_identity(self) -> dict[str, Any]:
        return dict(self.surface_field_dataset_identity)

    def validate_resume_bytes(self) -> dict[str, Any]:
        """Revalidate portable manifests and compact rows before native resume."""
        for root, relative_path, expected_sha256 in self._resume_sealed_files:
            path = _safe_file(root, relative_path)
            if _sha256_file(path) != expected_sha256:
                raise VanguardPortableSLatDatasetError(
                    f"portable resume bytes changed: {relative_path}"
                )

        current_bundle_manifest = json.loads(
            _safe_file(self.bundle_root, "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        if current_bundle_manifest != self.bundle_manifest:
            raise VanguardPortableSLatDatasetError(
                "portable bundle manifest changed before native resume"
            )

        rows_root = self.bundle_root / "indexes" / "slat_source_rows"
        if rows_root.is_symlink():
            raise VanguardPortableSLatDatasetError(
                "portable SLat rows root became a symlink"
            )
        rows_root = rows_root.resolve(strict=True)
        try:
            rows_root.relative_to(self.bundle_root)
        except ValueError as exc:
            raise VanguardPortableSLatDatasetError(
                "portable SLat rows root escaped the bundle"
            ) from exc
        current_rows_manifest = json.loads(
            _safe_file(rows_root, "manifest.json").read_text(encoding="utf-8")
        )
        if current_rows_manifest != self._resume_rows_manifest:
            raise VanguardPortableSLatDatasetError(
                "portable SLat rows manifest changed before native resume"
            )
        return self.resume_identity()

    def _load_logical(
        self, logical_index: int, *, include_debug: bool
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        physical_index, variant, occurrence = self._address(logical_index)
        last_error: Exception | None = None
        for retry in range(self.max_recoverable_fallbacks + 1):
            candidate = (physical_index + retry) % len(self._rows)
            source_row = self._rows[candidate]
            row = _rebind_transport_devices(source_row, self.roots)
            try:
                sample, debug = self.materializer.load(
                    row, variant=variant, occurrence=occurrence
                )
            except RecoverableTrustedPairError as exc:
                last_error = exc
                continue
            except FatalTrustedV3Error:
                raise
            sample.update(
                {
                    "requested_pair_key": self.pair_keys[physical_index],
                    "pair_key": self.pair_keys[candidate],
                    "sample_key": self.sample_key_at(logical_index),
                    "variant": variant,
                    "cohort": variant,
                    "portable_fallback_ordinal": torch.tensor(
                        retry, dtype=torch.int32
                    ),
                    "_dataset_name": "vanguard-portable-slat-v1",
                }
            )
            if include_debug:
                debug = dict(debug)
                debug["portable_source_row"] = copy.deepcopy(source_row)
                debug["portable_materialized_row"] = copy.deepcopy(row)
                return sample, debug
            return sample
        raise VanguardPortableSLatDatasetError(
            "portable pair fallback exhausted"
        ) from last_error

    def __getitem__(self, logical_index: int) -> dict[str, Any]:
        sample = self._load_logical(logical_index, include_debug=False)
        if not isinstance(sample, dict):
            raise AssertionError("portable sample loader returned debug unexpectedly")
        return sample

    def load_with_debug(
        self, logical_index: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Materialize one sample plus authenticated inference-only geometry."""

        result = self._load_logical(logical_index, include_debug=True)
        if not isinstance(result, tuple):
            raise AssertionError("portable debug loader omitted its audit payload")
        return result

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        return ThreeDFrontSLatOccludedAmodalDataset.collate_fn(
            batch, split_size=split_size
        )


__all__ = [
    "VanguardPortableSLatDataset",
    "VanguardPortableSLatDatasetError",
]
