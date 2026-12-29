"""Successor datasets for synthetic occlusion and token visibility."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from ..datasets.fixed_grid_complete_partial import FixedGridCompletePartialDataset
from ..datasets.fixed_grid_occluded_amodal import _camera_contract
from ..datasets.three_d_front_slat_two_cohort import ThreeDFrontSLatTwoCohortDataset
from ..modules import sparse as sp
from ..trusted_v3.dataset import (
    CompactRowMaterializer,
    TrustedV3Dataset,
    _SingleRowInventory,
)
from ..trusted_v3.probe import FatalTrustedV3Error, RecoverableTrustedPairError
from ..trusted_v3.reference import LegacyReferenceWrapper
from ..utils.fixed_grid_complete_partial import composite_complete_rgb
from ..utils.fixed_grid_occluded_amodal import StaticMaskAugmentation
from ..utils.occluded_amodal_conditioning import (
    PixelRoles,
    build_occluded_dino_inputs,
    visible_square_crop_affine,
)
from ..utils.data_utils import load_balanced_group_indices
from ..utils.slat_occluded_amodal_contract import (
    ControlledImagePair,
    VariantRoles,
    resize_dino_input,
    warp_variant,
)
from .config import SyntheticOcclusionSpec
from .depth_evidence import (
    DepthEvidenceError,
    DepthEvidenceStore,
    file_sha256,
)
from .primitive_occlusion import (
    PrimitiveCenterSidecar,
    SIDECAR_ROOT_SCHEMA,
    SyntheticMaskResult,
    generate_synthetic_mask,
    load_center_sidecar,
)
from .record_index import (
    PinnedRecordIndex,
    PinnedRecordIndexError,
    load_pinned_record_index,
)
from .rng import uniform01


SOURCE_HEIGHT = 768
SOURCE_WIDTH = 768


class AmodalRobustnessDatasetError(RuntimeError):
    """Raised when successor-only image/depth evidence is inconsistent."""


def _safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise AmodalRobustnessDatasetError("relative artifact path is unsafe")
    return path


def _sidecar_relative(mesh_relative: str) -> PurePosixPath:
    source = _safe_relative(mesh_relative)
    return source.with_suffix(".primitive_centers.npz")


def _file_sha256(path: Path) -> str:
    return file_sha256(path)


def _verify_root_manifest(
    root: Path,
    *,
    expected_sha256: str,
    expected_schema: str,
    raw_root: Path,
    label: str,
) -> tuple[str, PinnedRecordIndex]:
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise AmodalRobustnessDatasetError(f"{label} manifest SHA is missing")
    manifest_path = root / "manifest.json"
    payload = manifest_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise AmodalRobustnessDatasetError(f"{label} manifest SHA differs")
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AmodalRobustnessDatasetError(
            f"{label} manifest cannot decode"
        ) from exc
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != expected_schema
        or manifest.get("complete") is not True
    ):
        raise AmodalRobustnessDatasetError(f"{label} manifest is incomplete")
    if Path(str(manifest.get("raw_root", ""))).resolve() != raw_root.resolve():
        raise AmodalRobustnessDatasetError(f"{label} raw-root binding differs")
    try:
        record_index = load_pinned_record_index(root, manifest)
    except PinnedRecordIndexError as exc:
        raise AmodalRobustnessDatasetError(str(exc)) from exc
    return expected_sha256, record_index


class _SyntheticOcclusionMixin:
    """Shared bounded primitive augmentation for SS and Shape-SLat loaders."""

    def _init_synthetic_occlusion(
        self,
        *,
        synthetic_occlusion: Mapping[str, Any] | None,
        primitive_sidecar_root: str | Path | None,
        primitive_sidecar_manifest_sha256: str | None,
        depth_evidence_root: str | Path | None,
        depth_evidence_manifest_sha256: str | None,
        raw_root: str | Path,
        require_depth_evidence: bool,
    ) -> None:
        self.synthetic_occlusion_spec = SyntheticOcclusionSpec.from_mapping(
            synthetic_occlusion
        )
        require_depth_evidence = (
            bool(require_depth_evidence) or self.synthetic_occlusion_spec.enabled
        )
        if self.synthetic_occlusion_spec.enabled:
            if primitive_sidecar_root is None:
                raise AmodalRobustnessDatasetError(
                    "enabled synthetic occlusion requires primitive_sidecar_root"
                )
            root = Path(primitive_sidecar_root).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise AmodalRobustnessDatasetError("primitive sidecar root is not a directory")
            self.primitive_sidecar_root = root
            (
                self.primitive_sidecar_manifest_sha256,
                self.primitive_sidecar_record_index,
            ) = _verify_root_manifest(
                root,
                expected_sha256=primitive_sidecar_manifest_sha256 or "",
                expected_schema=SIDECAR_ROOT_SCHEMA,
                raw_root=Path(raw_root),
                label="primitive sidecar",
            )
        else:
            self.primitive_sidecar_root = None
            self.primitive_sidecar_manifest_sha256 = None
            self.primitive_sidecar_record_index = None
        if require_depth_evidence:
            if depth_evidence_root is None:
                raise AmodalRobustnessDatasetError(
                    "enabled depth consumer requires depth_evidence_root"
                )
            if not depth_evidence_manifest_sha256:
                raise AmodalRobustnessDatasetError(
                    "enabled depth consumer requires its manifest SHA"
                )
            try:
                self.depth_evidence_store = DepthEvidenceStore(
                    raw_root=raw_root,
                    evidence_root=depth_evidence_root,
                    expected_manifest_sha256=depth_evidence_manifest_sha256,
                )
            except DepthEvidenceError as exc:
                raise AmodalRobustnessDatasetError(str(exc)) from exc
        else:
            self.depth_evidence_store = None
        self._last_synthetic_result: SyntheticMaskResult | None = None
        self._last_synthetic_requested = False

    @lru_cache(maxsize=64)
    def _load_verified_sidecar(
        self,
        mesh_relative: str,
        raw_root_text: str,
    ) -> PrimitiveCenterSidecar:
        if self.primitive_sidecar_root is None:
            raise AmodalRobustnessDatasetError("synthetic sidecar root is disabled")
        relative = _safe_relative(mesh_relative)
        sidecar_path = self.primitive_sidecar_root / _sidecar_relative(mesh_relative)
        if self.primitive_sidecar_record_index is None:
            raise AmodalRobustnessDatasetError(
                "primitive sidecar membership index is disabled"
            )
        try:
            self.primitive_sidecar_record_index.verify_file(
                mesh_relative,
                sidecar_path,
            )
        except PinnedRecordIndexError as exc:
            raise AmodalRobustnessDatasetError(str(exc)) from exc
        sidecar = load_center_sidecar(sidecar_path)
        mesh_path = Path(raw_root_text) / relative
        if sidecar.source_mesh != mesh_relative or _file_sha256(mesh_path) != sidecar.mesh_sha256:
            raise AmodalRobustnessDatasetError(
                f"primitive sidecar is not bound to source mesh: {mesh_relative}"
            )
        return sidecar

    def _synthetic_requested(self, sample_key: str, *, complete: bool) -> bool:
        if not complete or not self.synthetic_occlusion_spec.enabled:
            return False
        return uniform01(
            self.synthetic_occlusion_spec.seed,
            "synthetic/apply",
            sample_key,
        ) < self.synthetic_occlusion_spec.probability_given_complete

    def _make_synthetic_result(
        self,
        *,
        sample_key: str,
        amodal_mask: np.ndarray,
        target_depth_path: Path,
        mesh_relative: str,
        raw_root: Path,
        intrinsics: np.ndarray,
        cam2world: np.ndarray,
    ) -> SyntheticMaskResult:
        sidecar = self._load_verified_sidecar(mesh_relative, str(raw_root))
        if self.depth_evidence_store is None:
            raise AmodalRobustnessDatasetError("depth evidence store is disabled")
        target_depth = self.depth_evidence_store.read(target_depth_path)
        return generate_synthetic_mask(
            amodal_mask=np.ascontiguousarray(amodal_mask),
            target_amodal_depth=target_depth,
            intrinsics=intrinsics,
            cam2world=cam2world,
            sidecar=sidecar,
            sample_key=sample_key,
            spec=self.synthetic_occlusion_spec,
        )


class AmodalRobustFixedGridDataset(_SyntheticOcclusionMixin, FixedGridCompletePartialDataset):
    """R16 SS dataset with complete/synthetic/natural appearance variants."""

    dataset_name = "3dfront-fixed-grid-amodal-robustness-v1"

    def __init__(
        self,
        *args,
        synthetic_occlusion: Mapping[str, Any] | None = None,
        primitive_sidecar_root: str | Path | None = None,
        primitive_sidecar_manifest_sha256: str | None = None,
        depth_evidence_root: str | Path | None = None,
        depth_evidence_manifest_sha256: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._init_synthetic_occlusion(
            synthetic_occlusion=synthetic_occlusion,
            primitive_sidecar_root=primitive_sidecar_root,
            primitive_sidecar_manifest_sha256=primitive_sidecar_manifest_sha256,
            depth_evidence_root=depth_evidence_root,
            depth_evidence_manifest_sha256=depth_evidence_manifest_sha256,
            raw_root=self.raw_root,
            require_depth_evidence=False,
        )
        self.header = {
            **self.header,
            "amodal_robustness_v1": True,
            "synthetic_occlusion": self.synthetic_occlusion_spec.to_dict(),
            "primitive_sidecar_root": (
                None
                if self.primitive_sidecar_root is None
                else str(self.primitive_sidecar_root)
            ),
            "primitive_sidecar_manifest_sha256": (
                self.primitive_sidecar_manifest_sha256
            ),
            "depth_evidence_root": (
                None
                if self.depth_evidence_store is None
                else str(self.depth_evidence_store.evidence_root)
            ),
            "depth_evidence_manifest_sha256": (
                None
                if self.depth_evidence_store is None
                else self.depth_evidence_store.manifest_sha256
            ),
        }

    def _camera_and_mesh(self, record: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, str, Path]:
        scene = _safe_relative(str(record["scene_id"]))
        object_id = str(record["object_id"])
        view = int(record["view_index"])
        camera_path = self.raw_root / scene / "cameras.json"
        camera, _ = _camera_contract(camera_path.read_bytes())
        intrinsics = np.ascontiguousarray(camera["intrinsics_K"], dtype=np.float64)
        cam2world = np.ascontiguousarray(
            camera["views"][view]["cam2world"], dtype=np.float64
        )
        mesh_relative = str(scene / "objects" / object_id / "mesh.glb")
        depth_path = self.raw_root / scene / "objects" / object_id / f"depth_{view:04d}.exr"
        return intrinsics, cam2world, mesh_relative, depth_path

    def _build_variant_images(
        self,
        *,
        index: int,
        record: Mapping[str, Any],
        scene_rgb8: np.ndarray,
        target_rgb8: np.ndarray,
        target_alpha8: np.ndarray,
        amodal_mask: np.ndarray,
        segmentation: np.ndarray,
        target_instance_id: int,
        physical_roles: PixelRoles,
    ):
        variant = self.variant_at(index)
        if variant == "complete":
            source_rgb8 = composite_complete_rgb(scene_rgb8, target_rgb8, target_alpha8)
            roles = PixelRoles(
                target_visible=np.ascontiguousarray(amodal_mask),
                background=np.ascontiguousarray(~amodal_mask),
                ignore=np.zeros_like(amodal_mask, dtype=np.bool_),
                unknown_labels=physical_roles.unknown_labels,
                unknown_pixel_count=physical_roles.unknown_pixel_count,
            )
        else:
            source_rgb8 = scene_rgb8
            roles = physical_roles

        sample_key = self.sample_key_at(index)
        requested = self._synthetic_requested(sample_key, complete=variant == "complete")
        result = None
        if requested:
            intrinsics, cam2world, mesh_relative, depth_path = self._camera_and_mesh(record)
            result = self._make_synthetic_result(
                sample_key=sample_key,
                amodal_mask=amodal_mask,
                target_depth_path=depth_path,
                mesh_relative=mesh_relative,
                raw_root=self.raw_root,
                intrinsics=intrinsics,
                cam2world=cam2world,
            )
            if result.accepted:
                roles = PixelRoles(
                    target_visible=np.ascontiguousarray(roles.target_visible & ~result.mask),
                    background=roles.background,
                    ignore=np.ascontiguousarray(roles.ignore | result.mask),
                    unknown_labels=roles.unknown_labels,
                    unknown_pixel_count=roles.unknown_pixel_count,
                )
        mask = (
            np.ascontiguousarray(result.mask)
            if result is not None and result.accepted
            else np.zeros_like(amodal_mask, dtype=np.bool_)
        )
        augmentation = StaticMaskAugmentation(
            mask_a=mask,
            roles=roles,
            applied=bool(result is not None and result.accepted),
            candidate_index=(None if result is None else result.attempt),
            mask_sha256=hashlib.sha256(mask.tobytes(order="C")).hexdigest(),
        )
        _, full_to_crop = visible_square_crop_affine(roles.target_visible)
        images = build_occluded_dino_inputs(
            source_rgb8,
            segmentation,
            roles,
            target_instance_id=target_instance_id,
            full_to_crop=full_to_crop,
            masked=True,
            effective_role_audit=True,
        )
        self._last_synthetic_requested = requested
        self._last_synthetic_result = result
        actual_variant = (
            "synthetic"
            if result is not None and result.accepted
            else ("complete" if variant == "complete" else "natural")
        )
        return augmentation, images, actual_variant, source_rgb8

    def _load_pair(self, index, record, pair_evidence, *, include_debug=False):
        sample = super()._load_pair(
            index, record, pair_evidence, include_debug=include_debug
        )
        result = self._last_synthetic_result
        actual = (
            sample.get("_fixed_grid_debug", {}).get("input_variant")
            if include_debug
            else None
        )
        if actual is None:
            actual = (
                "synthetic"
                if result is not None and result.accepted
                else ("complete" if self.variant_at(index) == "complete" else "natural")
            )
        sample["amodal_input_variant"] = actual
        sample["synthetic_occlusion_requested"] = np.bool_(
            self._last_synthetic_requested
        )
        sample["synthetic_occlusion_applied"] = np.bool_(
            result is not None and result.accepted
        )
        sample["synthetic_occluded_fraction"] = torch.tensor(
            0.0 if result is None else result.occluded_fraction,
            dtype=torch.float32,
        )
        if include_debug and "_fixed_grid_debug" in sample:
            sample["_fixed_grid_debug"]["synthetic_result"] = result
        return sample


def sparse_visibility_from_scene_depth(
    *,
    coords: np.ndarray,
    local_to_world: np.ndarray,
    cam2world: np.ndarray,
    intrinsics: np.ndarray,
    scene_depth: np.ndarray,
    owner: np.ndarray,
    target_instance_id: int,
    additional_occlusion_mask: np.ndarray | None = None,
    grid_resolution: int = 64,
    radius: int = 1,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Classify R64 sparse rows from unperturbed target-visible metric depth."""
    coords_value = np.asarray(coords, dtype=np.int32)
    transform = np.asarray(local_to_world, dtype=np.float64)
    camera = np.asarray(cam2world, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    depth = np.asarray(scene_depth, dtype=np.float32)
    labels = np.asarray(owner)
    if coords_value.ndim != 2 or coords_value.shape[1] != 3:
        raise ValueError("coords must be [N,3]")
    if depth.shape != labels.shape or depth.shape != (SOURCE_HEIGHT, SOURCE_WIDTH):
        raise ValueError("scene depth/owner must be 768x768")
    nodes = coords_value.astype(np.float64) / float(grid_resolution - 1) - 0.5
    local_h = np.concatenate([nodes, np.ones((len(nodes), 1))], axis=1)
    world = local_h @ transform.T
    camera_points = world @ np.linalg.inv(camera).T
    camera_xyz = camera_points[:, :3]
    node_depth = -camera_xyz[:, 2]
    safe_depth = np.where(node_depth > 0, node_depth, 1.0)
    columns = k[0, 0] * camera_xyz[:, 0] / safe_depth + k[0, 2]
    rows = -k[1, 1] * camera_xyz[:, 1] / safe_depth + k[1, 2]
    finite = np.isfinite(columns) & np.isfinite(rows) & np.isfinite(node_depth)
    in_camera = (
        finite
        & (node_depth > 0)
        & (columns >= 0)
        & (columns < SOURCE_WIDTH)
        & (rows >= 0)
        & (rows < SOURCE_HEIGHT)
    )
    column_index = np.clip(np.floor(columns + 0.5), 0, SOURCE_WIDTH - 1).astype(np.int64)
    row_index = np.clip(np.floor(rows + 0.5), 0, SOURCE_HEIGHT - 1).astype(np.int64)
    sampled_depth = depth[row_index, column_index]
    target_owner = labels[row_index, column_index] == int(target_instance_id)
    if additional_occlusion_mask is not None:
        occluded = np.asarray(additional_occlusion_mask)
        if occluded.shape != depth.shape or occluded.dtype != np.bool_:
            raise ValueError("additional_occlusion_mask must be bool 768x768")
        target_owner &= ~occluded[row_index, column_index]
    support = in_camera & target_owner & np.isfinite(sampled_depth) & (sampled_depth > 0)
    linear = transform[:3, :3]
    axis_scales = np.linalg.norm(linear, axis=0)
    cell_size = float(axis_scales.mean() / float(grid_resolution - 1))
    if not np.isfinite(cell_size) or cell_size <= 0:
        raise ValueError("local_to_world does not define a positive R64 cell")
    ray_norm = np.linalg.norm(camera_xyz, axis=1)
    cosine = np.divide(node_depth, ray_norm, out=np.zeros_like(node_depth), where=ray_norm > 0)
    cosine_valid = in_camera & np.isfinite(cosine) & (cosine > 1e-6)
    delta = np.zeros(len(coords_value), dtype=np.float64)
    active = support & cosine_valid
    delta[active] = (node_depth[active] - sampled_depth[active]) / cosine[active] / cell_size
    visible = active & (np.abs(delta) <= float(radius) + 0.5 + 1e-6)
    return np.ascontiguousarray(visible), {
        "source_pixels_uv": np.ascontiguousarray(np.stack([columns, rows], axis=1)),
        "in_camera_mask": np.ascontiguousarray(in_camera),
        "sampled_depth": np.ascontiguousarray(sampled_depth),
        "delta_cells": np.ascontiguousarray(delta.astype(np.float32)),
        "target_owner_support": np.ascontiguousarray(target_owner),
        "cell_size_m": np.asarray(cell_size, dtype=np.float64),
    }


class AmodalRobustSLatTwoCohortDataset(
    _SyntheticOcclusionMixin,
    ThreeDFrontSLatTwoCohortDataset,
):
    """R64 Shape-SLat dataset with fixed amodal crop and metric visibility."""

    def __init__(
        self,
        *args,
        synthetic_occlusion: Mapping[str, Any] | None = None,
        primitive_sidecar_root: str | Path | None = None,
        primitive_sidecar_manifest_sha256: str | None = None,
        depth_evidence_root: str | Path | None = None,
        depth_evidence_manifest_sha256: str | None = None,
        visibility_depth_band_radius: int = 1,
        emit_amodal_visibility: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._init_synthetic_occlusion(
            synthetic_occlusion=synthetic_occlusion,
            primitive_sidecar_root=primitive_sidecar_root,
            primitive_sidecar_manifest_sha256=primitive_sidecar_manifest_sha256,
            depth_evidence_root=depth_evidence_root,
            depth_evidence_manifest_sha256=depth_evidence_manifest_sha256,
            raw_root=self.source_roots["raw"],
            require_depth_evidence=bool(emit_amodal_visibility),
        )
        if (
            isinstance(visibility_depth_band_radius, bool)
            or not isinstance(visibility_depth_band_radius, int)
            or visibility_depth_band_radius < 0
        ):
            raise ValueError("visibility_depth_band_radius must be non-negative")
        self.visibility_depth_band_radius = int(visibility_depth_band_radius)
        if not isinstance(emit_amodal_visibility, bool):
            raise ValueError("emit_amodal_visibility must be bool")
        self.emit_amodal_visibility = emit_amodal_visibility
        self.surface_field_dataset_identity = {
            **self.surface_field_dataset_identity,
            "schema_version": (
                "pixal3d_amodal_robustness_v1_slat_dataset_identity_v1"
            ),
            "synthetic_occlusion": self.synthetic_occlusion_spec.to_dict(),
            "primitive_sidecar_root": (
                None
                if self.primitive_sidecar_root is None
                else str(self.primitive_sidecar_root)
            ),
            "primitive_sidecar_manifest_sha256": (
                self.primitive_sidecar_manifest_sha256
            ),
            "depth_evidence_root": (
                None
                if self.depth_evidence_store is None
                else str(self.depth_evidence_store.evidence_root)
            ),
            "depth_evidence_manifest_sha256": (
                None
                if self.depth_evidence_store is None
                else self.depth_evidence_store.manifest_sha256
            ),
            "visibility_depth_band_radius": self.visibility_depth_band_radius,
            "emit_amodal_visibility": self.emit_amodal_visibility,
        }
        self._active_robust_row = None
        self._active_robust_variant = None
        self._active_robust_occurrence = None

    def _target_artifacts(self, row: Mapping[str, Any]) -> tuple[Path, str, Path, Path]:
        target_relative = _safe_relative(
            str(row["image_sources"]["target_rgba"]["relative_path"])
        )
        scene_relative = _safe_relative(
            str(row["image_sources"]["scene_rgb"]["relative_path"])
        )
        view = int(row["view_index"])
        target_dir = target_relative.parent
        mesh_relative = str(target_dir / "mesh.glb")
        target_depth = self.source_roots["raw"] / target_dir / f"depth_{view:04d}.exr"
        scene_depth = self.source_roots["raw"] / scene_relative.parent / f"depth_{view:04d}.exr"
        camera_path = self.source_roots["raw"] / _safe_relative(
            str(row["camera"]["relative_path"])
        )
        return target_depth, mesh_relative, scene_depth, camera_path

    def _build_controlled_pair(
        self,
        scene_rgb: np.ndarray,
        target_rgb: np.ndarray,
        target_alpha: np.ndarray,
        owner: np.ndarray,
        *,
        target_instance_id: int,
        declared_instance_ids: tuple[int, ...],
    ):
        pair = super()._build_controlled_pair(
            scene_rgb,
            target_rgb,
            target_alpha,
            owner,
            target_instance_id=target_instance_id,
            declared_instance_ids=declared_instance_ids,
        )
        row = self._active_robust_row
        variant = self._active_robust_variant
        occurrence = self._active_robust_occurrence
        if row is None or variant is None or occurrence is None:
            raise AmodalRobustnessDatasetError("SLat robust row context is missing")
        sample_key = f"{row['pair_key']}|{variant}|{int(occurrence)}"
        requested = self._synthetic_requested(sample_key, complete=variant == "complete")
        result = None
        if requested:
            target_depth_path, mesh_relative, _, camera_path = self._target_artifacts(row)
            camera, _ = _camera_contract(camera_path.read_bytes())
            intrinsics = np.ascontiguousarray(camera["intrinsics_K"], dtype=np.float64)
            cam2world = np.ascontiguousarray(
                camera["views"][int(row["view_index"])]["cam2world"], dtype=np.float64
            )
            result = self._make_synthetic_result(
                sample_key=sample_key,
                amodal_mask=pair.roles.amodal,
                target_depth_path=target_depth_path,
                mesh_relative=mesh_relative,
                raw_root=self.source_roots["raw"],
                intrinsics=intrinsics,
                cam2world=cam2world,
            )
        self._last_synthetic_requested = requested
        self._last_synthetic_result = result
        if result is None or not result.accepted:
            return pair
        complete = np.array(pair.complete_rgb8, copy=True)
        complete[result.mask] = 0
        roles = VariantRoles(
            visible=pair.roles.visible,
            amodal=pair.roles.amodal,
            revealed=pair.roles.revealed,
            partial_ignore=pair.roles.partial_ignore,
            complete_ignore=np.ascontiguousarray(pair.roles.complete_ignore | result.mask),
            background=pair.roles.background,
        )
        return ControlledImagePair(
            partial_rgb8=pair.partial_rgb8,
            complete_rgb8=np.ascontiguousarray(complete),
            roles=roles,
        )

    def _load_row(self, row: Mapping[str, Any], *, variant: str, occurrence: int):
        self._active_robust_row = row
        self._active_robust_variant = variant
        self._active_robust_occurrence = occurrence
        try:
            sample = super()._load_row(row, variant=variant, occurrence=occurrence)
        finally:
            self._active_robust_row = None
            self._active_robust_variant = None
            self._active_robust_occurrence = None
        debug = self._last_debug_sample
        if not isinstance(debug, Mapping):
            raise AmodalRobustnessDatasetError("SLat base loader did not expose debug state")
        result = self._last_synthetic_result
        if self.emit_amodal_visibility:
            _, _, scene_depth_path, _ = self._target_artifacts(row)
            if self.depth_evidence_store is None:
                raise AmodalRobustnessDatasetError(
                    "SLat visibility depth evidence is disabled"
                )
            scene_depth = self.depth_evidence_store.read(scene_depth_path)
            camera_payload = self._read_bound_file(
                self.source_roots["raw"], row["camera"]
            )
            camera, _ = _camera_contract(camera_payload)
            intrinsics = np.ascontiguousarray(
                camera["intrinsics_K"], dtype=np.float64
            )
            cam2world = np.ascontiguousarray(
                camera["views"][int(row["view_index"])]["cam2world"],
                dtype=np.float64,
            )
            visible, visibility_debug = sparse_visibility_from_scene_depth(
                coords=sample["coords"].numpy(),
                local_to_world=np.asarray(
                    row["geometry"]["local_to_world"], dtype=np.float64
                ),
                cam2world=cam2world,
                intrinsics=intrinsics,
                scene_depth=scene_depth,
                owner=np.asarray(debug["owner"]),
                target_instance_id=int(row["target_instance_id"]),
                additional_occlusion_mask=(
                    None
                    if result is None or not result.accepted
                    else result.mask
                ),
                radius=self.visibility_depth_band_radius,
            )
            sample["amodal_visible_token_mask"] = torch.from_numpy(visible.copy())
            debug["amodal_visible_token_mask"] = visible
            debug["amodal_visibility"] = visibility_debug
        sample["amodal_input_variant"] = (
            "synthetic"
            if result is not None and result.accepted
            else ("complete" if variant == "complete" else "natural")
        )
        sample["synthetic_occlusion_requested"] = torch.tensor(
            self._last_synthetic_requested, dtype=torch.bool
        )
        sample["synthetic_occlusion_applied"] = torch.tensor(
            result is not None and result.accepted, dtype=torch.bool
        )
        sample["synthetic_occluded_fraction"] = torch.tensor(
            0.0 if result is None else result.occluded_fraction, dtype=torch.float32
        )
        debug["synthetic_result"] = result
        debug["model_sample"] = sample
        return sample

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        """Legacy sparse collation plus one row-aligned visibility vector."""
        if not batch:
            raise AmodalRobustnessDatasetError("cannot collate an empty batch")
        groups = (
            [list(range(len(batch)))]
            if split_size is None
            else load_balanced_group_indices(
                [sample["coords"].shape[0] for sample in batch], split_size
            )
        )
        packs = []
        for group in groups:
            samples = [batch[index] for index in group]
            coords_parts, latent_parts, surface_parts, query_parts = [], [], [], []
            front_parts, crop_parts, type_parts, visibility_parts = [], [], [], []
            has_visibility = [
                "amodal_visible_token_mask" in sample for sample in samples
            ]
            if any(has_visibility) and not all(has_visibility):
                raise AmodalRobustnessDatasetError(
                    "visibility field is present for only part of a microbatch"
                )
            layout = []
            start = 0
            for batch_index, sample in enumerate(samples):
                rows = int(sample["coords"].shape[0])
                if not (
                    torch.equal(sample["coords"], sample["surface_field_coords"])
                    and torch.equal(sample["coords"], sample["projection_coords"])
                ):
                    raise AmodalRobustnessDatasetError(
                        "pre-collate latent/surface/projection rows differ"
                    )
                visibility = sample.get("amodal_visible_token_mask")
                if all(has_visibility):
                    if (
                        not isinstance(visibility, torch.Tensor)
                        or visibility.dtype != torch.bool
                        or visibility.shape != (rows,)
                        or not visibility.is_contiguous()
                    ):
                        raise AmodalRobustnessDatasetError(
                            "pre-collate visibility is not contiguous bool [rows]"
                        )
                prefix = torch.full((rows, 1), batch_index, dtype=torch.int32)
                coords_parts.append(torch.cat([prefix, sample["coords"]], dim=1))
                latent_parts.append(sample["feats"])
                surface_parts.append(sample["surface_field_features"])
                query_parts.append(sample["projection_queries"])
                front_parts.append(sample["projection_front_mask"])
                crop_parts.append(sample["projection_in_crop_mask"])
                type_parts.append(sample["interaction_type_ids"])
                if all(has_visibility):
                    visibility_parts.append(visibility)
                layout.append(slice(start, start + rows))
                start += rows
            coords = torch.cat(coords_parts).contiguous()
            x_0 = sp.SparseTensor(coords=coords, feats=torch.cat(latent_parts).contiguous())
            surface = sp.SparseTensor(coords=coords, feats=torch.cat(surface_parts).contiguous())
            queries = sp.SparseTensor(coords=coords, feats=torch.cat(query_parts).contiguous())
            x_0._shape = torch.Size([len(samples), 32])
            surface._shape = torch.Size([len(samples), 10])
            queries._shape = torch.Size([len(samples), 2])
            for value in (x_0, surface, queries):
                value.register_spatial_cache("layout", layout)
            pack: dict[str, Any] = {
                "x_0": x_0,
                "coords": coords,
                "surface_field": surface,
                "projection_queries": queries,
                "projection_front_mask": torch.cat(front_parts).contiguous(),
                "projection_in_crop_mask": torch.cat(crop_parts).contiguous(),
                "interaction_type_ids": torch.cat(type_parts).contiguous(),
                "cond": {
                    name: torch.stack([sample["cond"][name] for sample in samples])
                    for name in ("image_512", "image_1024", "valid_high")
                },
            }
            if all(has_visibility):
                pack["amodal_visible_token_mask"] = torch.cat(
                    visibility_parts
                ).contiguous()
            excluded = {
                "coords", "feats", "surface_field_coords", "surface_field_features",
                "projection_coords", "projection_queries", "projection_front_mask",
                "projection_in_crop_mask", "interaction_type_ids",
                "amodal_visible_token_mask", "cond",
            }
            for key in [key for key in samples[0] if key not in excluded]:
                first = samples[0][key]
                if isinstance(first, torch.Tensor):
                    pack[key] = torch.stack([sample[key] for sample in samples])
                else:
                    pack[key] = [sample[key] for sample in samples]
            packs.append(pack)
        return packs[0] if split_size is None else packs


class _AmodalRobustTrustedMaterializer(
    _SyntheticOcclusionMixin,
    CompactRowMaterializer,
):
    """Trusted row materializer plus successor-only image/visibility fields."""

    def __init__(
        self,
        *,
        roots: Mapping[str, Path],
        geometry_manifest: Path,
        normalization: Mapping[str, Any],
        synthetic_occlusion: Mapping[str, Any] | None,
        primitive_sidecar_root: str | Path | None,
        primitive_sidecar_manifest_sha256: str | None,
        depth_evidence_root: str | Path | None,
        depth_evidence_manifest_sha256: str | None,
        visibility_depth_band_radius: int,
        emit_amodal_visibility: bool,
    ) -> None:
        super().__init__(
            roots=roots,
            geometry_manifest=geometry_manifest,
            normalization=normalization,
        )
        self._init_synthetic_occlusion(
            synthetic_occlusion=synthetic_occlusion,
            primitive_sidecar_root=primitive_sidecar_root,
            primitive_sidecar_manifest_sha256=primitive_sidecar_manifest_sha256,
            depth_evidence_root=depth_evidence_root,
            depth_evidence_manifest_sha256=depth_evidence_manifest_sha256,
            raw_root=self.roots["raw"],
            require_depth_evidence=bool(emit_amodal_visibility),
        )
        if (
            isinstance(visibility_depth_band_radius, bool)
            or not isinstance(visibility_depth_band_radius, int)
            or visibility_depth_band_radius < 0
        ):
            raise ValueError("visibility_depth_band_radius must be non-negative")
        self.visibility_depth_band_radius = int(visibility_depth_band_radius)
        if not isinstance(emit_amodal_visibility, bool):
            raise ValueError("emit_amodal_visibility must be bool")
        self.emit_amodal_visibility = emit_amodal_visibility

    def _target_artifacts(
        self, row: Mapping[str, Any]
    ) -> tuple[Path, str, Path]:
        target_relative = _safe_relative(
            str(row["image_sources"]["target_rgba"]["relative_path"])
        )
        scene_relative = _safe_relative(
            str(row["image_sources"]["scene_rgb"]["relative_path"])
        )
        view = int(row["view_index"])
        target_dir = target_relative.parent
        target_depth = self.roots["raw"] / target_dir / f"depth_{view:04d}.exr"
        scene_depth = (
            self.roots["raw"] / scene_relative.parent / f"depth_{view:04d}.exr"
        )
        return target_depth, str(target_dir / "mesh.glb"), scene_depth

    def _augment_sample(
        self,
        sample: dict[str, Any],
        debug: dict[str, Any],
        *,
        variant: str,
        occurrence: int,
    ) -> None:
        row = debug.get("legacy_row")
        if not isinstance(row, Mapping):
            raise AmodalRobustnessDatasetError(
                "trusted materializer did not expose its legacy row"
            )
        sample_key = f"{row['pair_key']}|{variant}|{int(occurrence)}"
        requested = self._synthetic_requested(
            sample_key, complete=variant == "complete"
        )
        result: SyntheticMaskResult | None = None
        target_depth_path, mesh_relative, scene_depth_path = self._target_artifacts(
            row
        )
        intrinsics = np.ascontiguousarray(
            row["camera"]["intrinsics_K"], dtype=np.float64
        )
        cam2world = np.ascontiguousarray(
            row["camera"]["cam2world"], dtype=np.float64
        )
        roles = debug.get("roles")
        if roles is None:
            raise AmodalRobustnessDatasetError(
                "trusted materializer did not expose pixel roles"
            )
        if requested:
            result = self._make_synthetic_result(
                sample_key=sample_key,
                amodal_mask=np.ascontiguousarray(roles.amodal),
                target_depth_path=target_depth_path,
                mesh_relative=mesh_relative,
                raw_root=self.roots["raw"],
                intrinsics=intrinsics,
                cam2world=cam2world,
            )
        if result is not None and result.accepted:
            raw_rgb = np.array(debug["raw_rgb"], dtype=np.uint8, copy=True)
            raw_rgb[result.mask] = 0
            ignore = np.ascontiguousarray(roles.complete_ignore | result.mask)
            warped = warp_variant(
                raw_rgb,
                ignore,
                full_to_crop=np.asarray(
                    row["geometry"]["full_to_crop"], dtype=np.float64
                ),
            )
            dino_rgb = resize_dino_input(warped.rgb8)
            sample["cond"] = {
                "image_512": torch.from_numpy(warped.rgb8.copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0),
                "image_1024": torch.from_numpy(dino_rgb.copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0),
                "valid_high": torch.from_numpy(warped.valid_high.copy()).float(),
            }
            debug["raw_rgb"] = raw_rgb
            debug["warped"] = warped
            debug["dino_rgb"] = dino_rgb

        if self.emit_amodal_visibility:
            if self.depth_evidence_store is None:
                raise AmodalRobustnessDatasetError(
                    "SLat visibility depth evidence is disabled"
                )
            scene_depth = self.depth_evidence_store.read(scene_depth_path)
            visible, visibility_debug = sparse_visibility_from_scene_depth(
                coords=sample["coords"].numpy(),
                local_to_world=np.asarray(
                    row["geometry"]["local_to_world"], dtype=np.float64
                ),
                cam2world=cam2world,
                intrinsics=intrinsics,
                scene_depth=scene_depth,
                owner=np.asarray(debug["owner"]),
                target_instance_id=int(row["target_instance_id"]),
                additional_occlusion_mask=(
                    None
                    if result is None or not result.accepted
                    else result.mask
                ),
                radius=self.visibility_depth_band_radius,
            )
            sample["amodal_visible_token_mask"] = torch.from_numpy(visible.copy())
            debug["amodal_visible_token_mask"] = visible
            debug["amodal_visibility"] = visibility_debug
        sample["amodal_input_variant"] = (
            "synthetic"
            if result is not None and result.accepted
            else ("complete" if variant == "complete" else "natural")
        )
        sample["synthetic_occlusion_requested"] = torch.tensor(
            requested, dtype=torch.bool
        )
        sample["synthetic_occlusion_applied"] = torch.tensor(
            result is not None and result.accepted, dtype=torch.bool
        )
        sample["synthetic_occluded_fraction"] = torch.tensor(
            0.0 if result is None else result.occluded_fraction,
            dtype=torch.float32,
        )
        debug["synthetic_result"] = result
        debug["model_sample"] = sample

    def load(
        self,
        row: Mapping[str, Any],
        *,
        variant: str,
        occurrence: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Preserve Trusted-V3 failure classification around legacy decoding."""
        audit_variant = (
            "partial"
            if variant == "partial"
            else ("complete_shared" if row["partial_membership"] else "complete_only")
        )
        try:
            adapter = _SingleRowInventory(
                row,
                roots=self.roots,
                geometry_manifest=self.geometry_manifest,
            )
            wrapper = LegacyReferenceWrapper(
                adapter,
                normalization=self.normalization,
            )
        except FatalTrustedV3Error as exc:
            if (str(exc.reason_code), str(exc.stage)) == (
                "FATAL_SHARED_SOURCE",
                "shared_source",
            ):
                raise
            raise FatalTrustedV3Error(
                "shared manifest adapter failed",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc
        except Exception as exc:
            raise FatalTrustedV3Error(
                f"shared manifest adapter failed: {type(exc).__name__}",
                reason_code="FATAL_SHARED_SOURCE",
                stage="shared_source",
            ) from exc

        try:
            sample, debug = wrapper.load(
                row["pair_key"],
                audit_variant=audit_variant,
                occurrence=int(occurrence),
            )
        except RecoverableTrustedPairError:
            raise
        except FatalTrustedV3Error:
            raise
        except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
            raise FatalTrustedV3Error(
                "resource failure in materializer",
                reason_code="FATAL_RESOURCE",
                stage="materializer",
            ) from exc
        except PermissionError as exc:
            raise FatalTrustedV3Error(
                "permission failure in materializer",
                reason_code="FATAL_PERMISSION_IO",
                stage="materializer",
            ) from exc
        except Exception as exc:
            raise FatalTrustedV3Error(
                f"unclassified materializer failure: {type(exc).__name__}"
            ) from exc
        self._augment_sample(
            sample,
            debug,
            variant=variant,
            occurrence=int(occurrence),
        )
        if int(sample["variant_occurrence"].item()) != int(occurrence):
            raise FatalTrustedV3Error("legacy occurrence propagation differs")
        return sample, debug


class AmodalRobustTrustedV3Dataset(TrustedV3Dataset):
    """Full 278k/928k Trusted-V3 stream with additive robustness evidence.

    Pair selection and the bounded 38-row invalid fallback remain inherited.
    The identity is intentionally new so checkpoints cannot be confused with
    the currently running sealed Trusted-V3 lineage.
    """

    allows_strict_native_resume_after_topology_migration = True

    def __init__(
        self,
        *args,
        synthetic_occlusion: Mapping[str, Any] | None = None,
        primitive_sidecar_root: str | Path | None = None,
        primitive_sidecar_manifest_sha256: str | None = None,
        depth_evidence_root: str | Path | None = None,
        depth_evidence_manifest_sha256: str | None = None,
        visibility_depth_band_radius: int = 1,
        emit_amodal_visibility: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.materializer = _AmodalRobustTrustedMaterializer(
            roots=self.roots,
            geometry_manifest=self.geometry_manifest,
            normalization=self.normalization,
            synthetic_occlusion=synthetic_occlusion,
            primitive_sidecar_root=primitive_sidecar_root,
            primitive_sidecar_manifest_sha256=primitive_sidecar_manifest_sha256,
            depth_evidence_root=depth_evidence_root,
            depth_evidence_manifest_sha256=depth_evidence_manifest_sha256,
            visibility_depth_band_radius=visibility_depth_band_radius,
            emit_amodal_visibility=emit_amodal_visibility,
        )
        spec = self.materializer.synthetic_occlusion_spec
        self.surface_field_dataset_identity = {
            **self.surface_field_dataset_identity,
            "schema_version": (
                "pixal3d_amodal_robustness_v1_slat_dataset_identity_v1"
            ),
            "base_trusted_index_identity_sha256": self.manifest["identity_sha256"],
            "synthetic_occlusion": spec.to_dict(),
            "primitive_sidecar_root": (
                None
                if self.materializer.primitive_sidecar_root is None
                else str(self.materializer.primitive_sidecar_root)
            ),
            "primitive_sidecar_manifest_sha256": (
                self.materializer.primitive_sidecar_manifest_sha256
            ),
            "depth_evidence_root": (
                None
                if self.materializer.depth_evidence_store is None
                else str(self.materializer.depth_evidence_store.evidence_root)
            ),
            "depth_evidence_manifest_sha256": (
                None
                if self.materializer.depth_evidence_store is None
                else self.materializer.depth_evidence_store.manifest_sha256
            ),
            "visibility_depth_band_radius": int(visibility_depth_band_radius),
            "emit_amodal_visibility": bool(emit_amodal_visibility),
        }

    def validate_before_model_construction(self) -> None:
        """Validate corpus bytes without claiming the Trusted-V3 runtime."""
        self.validate_shared_closure(include_sidecars=True)

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        """Use robust sparse collation after pair-local fallback is resolved."""
        if not batch:
            raise AmodalRobustnessDatasetError("cannot collate an empty batch")
        if any(
            sample.get("_trusted_v3_fatal")
            or isinstance(sample.get("_trusted_v3_control"), Mapping)
            for sample in batch
        ):
            raise AmodalRobustnessDatasetError(
                "trusted source produced a fatal/control envelope"
            )
        cleaned = []
        for sample in batch:
            value = dict(sample)
            value.pop("_trusted_v3_resolution", None)
            cleaned.append(value)
        return AmodalRobustSLatTwoCohortDataset.collate_fn(
            cleaned,
            split_size=split_size,
        )


__all__ = [
    "AmodalRobustFixedGridDataset",
    "AmodalRobustSLatTwoCohortDataset",
    "AmodalRobustTrustedV3Dataset",
    "AmodalRobustnessDatasetError",
    "sparse_visibility_from_scene_depth",
]
