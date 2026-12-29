"""Exact-depth/floor successor dataset for dense 3D-FRONT R16 training."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np
import torch

from ..amodal_robustness_v1.datasets import AmodalRobustFixedGridDataset
from ..amodal_robustness_v1.depth_evidence import read_planar_depth
from ..datasets.fixed_grid_occluded_amodal import _camera_contract
from .config import ExactDepthFloorSpec
from .floor_index import ObjectBottomIndex
from .geometry import (
    ExactSurfaceField,
    PlaneVoxelization,
    build_exact_surface_field,
    canonical_cell_size_world,
    merge_floor_occupancy,
    target_contacts_floor,
    voxelize_world_plane,
)


GRID_RESOLUTION = 16
TOKEN_COUNT = GRID_RESOLUTION**3


class ExactDepthFloorDatasetError(RuntimeError):
    """Stable successor-only data-contract failure."""


def _safe_scene(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or "\0" in value
        or path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ExactDepthFloorDatasetError(f"unsafe scene id: {value!r}")
    return path


@lru_cache(maxsize=8)
def _read_scene_depth_cached(path_text: str) -> np.ndarray:
    """Decode immutable source EXR once per worker/recent room-view."""
    value = read_planar_depth(Path(path_text))
    value.setflags(write=False)
    return value


def _empty_plane(local_to_world: np.ndarray) -> PlaneVoxelization:
    return PlaneVoxelization(
        surface_mask=np.zeros(TOKEN_COUNT, dtype=np.bool_),
        normal_local=np.zeros((TOKEN_COUNT, 3), dtype=np.float32),
        cell_size_world=canonical_cell_size_world(
            local_to_world, grid_resolution=GRID_RESOLUTION
        ),
        plane_normal_world=np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
        plane_offset_world=0.0,
    )


class ExactDepthFloorFixedGridDataset(AmodalRobustFixedGridDataset):
    """R16 loader with exact visible points and target-independent floor."""

    dataset_name = "3dfront-fixed-grid-exact-depth-floor-v1"

    def __init__(
        self,
        *args,
        exact_depth_floor: Mapping[str, Any] | None = None,
        object_bottom_index_root: str | Path | None = None,
        object_bottom_index_manifest_sha256: str | None = None,
        allow_object_bottom_raw_root_relocation: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.exact_depth_floor_spec = ExactDepthFloorSpec.from_mapping(
            exact_depth_floor
        )
        if self.exact_depth_floor_spec.use_floor:
            if object_bottom_index_root is None or not object_bottom_index_manifest_sha256:
                raise ExactDepthFloorDatasetError(
                    "floor conditioning requires its room object-bottom index"
                )
            self.object_bottom_index = ObjectBottomIndex(
                object_bottom_index_root,
                raw_root=self.raw_root,
                expected_manifest_sha256=object_bottom_index_manifest_sha256,
                allow_raw_root_relocation=(
                    allow_object_bottom_raw_root_relocation
                ),
            )
        else:
            self.object_bottom_index = None
        self.header = {
            **self.header,
            "exact_depth_floor_v1": self.exact_depth_floor_spec.to_dict(),
            "object_bottom_index_root": (
                None
                if self.object_bottom_index is None
                else str(self.object_bottom_index.root)
            ),
            "object_bottom_index_manifest_sha256": (
                None
                if self.object_bottom_index is None
                else self.object_bottom_index.manifest_sha256
            ),
        }
        self._last_physical_visible_mask: np.ndarray | None = None

    @property
    def resume_identity(self) -> dict[str, Any]:
        """Pin the successor geometry/index on every native resume."""
        parent = dict(super().resume_identity)
        return {
            "version": "fixed-grid-exact-depth-floor-resume-v1",
            "parent": parent,
            "exact_depth_floor": self.exact_depth_floor_spec.to_dict(),
            "object_bottom_index_root": (
                None
                if self.object_bottom_index is None
                else str(self.object_bottom_index.root)
            ),
            "object_bottom_index_manifest_sha256": (
                None
                if self.object_bottom_index is None
                else self.object_bottom_index.manifest_sha256
            ),
            "depth_source": "physical-visible-scene-metric-depth-v1",
            "grid_flatten_order": "x-major-y-middle-z-minor-v1",
        }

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
        physical_roles,
    ):
        result = super()._build_variant_images(
            index=index,
            record=record,
            scene_rgb8=scene_rgb8,
            target_rgb8=target_rgb8,
            target_alpha8=target_alpha8,
            amodal_mask=amodal_mask,
            segmentation=segmentation,
            target_instance_id=target_instance_id,
            physical_roles=physical_roles,
        )
        augmentation = result[0]
        physical_visible = np.ascontiguousarray(
            physical_roles.target_visible & ~augmentation.mask_a,
            dtype=np.bool_,
        )
        self._last_physical_visible_mask = physical_visible
        return result

    def _scene_camera_depth(
        self, record: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scene = _safe_scene(str(record["scene_id"]))
        view = int(record["view_index"])
        camera_path = self.raw_root / scene / "cameras.json"
        evidence = self.scene_evidence.get((str(record["scene_id"]), view))
        if evidence is None:
            raise ExactDepthFloorDatasetError(
                "base receipt lacks exact-depth camera evidence"
            )
        camera_payload = self._verified_payload(
            camera_path,
            size=evidence["camera_size_bytes"],
            digest=evidence["camera_sha256"],
            label="exact-depth camera",
        )
        camera, _ = _camera_contract(camera_payload)
        intrinsics = np.ascontiguousarray(camera["intrinsics_K"], dtype=np.float64)
        cam2world = np.ascontiguousarray(
            camera["views"][view]["cam2world"], dtype=np.float64
        )
        depth_path = self.raw_root / scene / "scene" / f"depth_{view:04d}.exr"
        if self.depth_evidence_store is not None:
            depth = self.depth_evidence_store.read(depth_path)
        else:
            depth = _read_scene_depth_cached(str(depth_path.resolve(strict=True)))
        return intrinsics, cam2world, depth

    def _floor_payload(
        self,
        *,
        record: Mapping[str, Any],
        local_to_world: np.ndarray,
    ) -> tuple[PlaneVoxelization, bool, float, float, bool]:
        spec = self.exact_depth_floor_spec
        empty = _empty_plane(local_to_world)
        if not spec.use_floor:
            return empty, False, float("nan"), float("nan"), False
        if self.object_bottom_index is None:
            raise ExactDepthFloorDatasetError("object-bottom index is unavailable")
        room = self.object_bottom_index.room(str(record["scene_id"]))
        target = str(record["object_id"])
        if target not in room.object_min_world_z:
            raise ExactDepthFloorDatasetError(
                f"target absent from object-bottom room: {target}"
            )
        floor_z = room.context_floor(target)
        if floor_z is None:
            return empty, False, float("nan"), float("nan"), False
        floor = voxelize_world_plane(
            local_to_world=local_to_world,
            plane_normal_world=np.asarray([0.0, 0.0, 1.0]),
            plane_offset_world=-float(floor_z),
            grid_resolution=GRID_RESOLUTION,
        )
        contact, delta = target_contacts_floor(
            target_min_world_z=room.object_min_world_z[target],
            floor_z_world=floor_z,
            cell_size_world=floor.cell_size_world,
            contact_tolerance_cells=spec.contact_tolerance_cells,
            penetration_tolerance_cells=spec.penetration_tolerance_cells,
        )
        return floor, True, float(floor_z), float(delta), contact

    def _resolve_exact_surface_field(
        self,
        *,
        record: Mapping[str, Any],
        visible_mask: np.ndarray,
        local_to_world: np.ndarray,
        include_debug: bool,
    ) -> tuple[ExactSurfaceField, dict[str, Any]]:
        """Build the legacy on-the-fly field behind one overridable hook."""
        del include_debug
        intrinsics, cam2world, scene_depth = self._scene_camera_depth(record)
        exact = build_exact_surface_field(
            scene_depth=scene_depth,
            visible_mask=visible_mask,
            intrinsics=intrinsics,
            cam2world=cam2world,
            local_to_world=local_to_world,
            grid_resolution=GRID_RESOLUTION,
        )
        return exact, {
            "field_source": "runtime-physical-visible-resplat",
            "scene_depth": np.asarray(scene_depth),
            "intrinsics": intrinsics,
            "cam2world": cam2world,
            "sidecar_pair_metadata": None,
        }

    def _load_pair(self, index, record, pair_evidence, *, include_debug=False):
        self._last_physical_visible_mask = None
        sample = super()._load_pair(
            index,
            record,
            pair_evidence,
            include_debug=include_debug,
        )
        visible = self._last_physical_visible_mask
        if visible is None:
            raise ExactDepthFloorDatasetError("final physical visibility was not captured")
        local_to_world = sample["scene_local_to_world"].numpy().astype(
            np.float64, copy=False
        )
        exact, exact_audit = self._resolve_exact_surface_field(
            record=record,
            visible_mask=visible,
            local_to_world=local_to_world,
            include_debug=include_debug,
        )
        if visible.any() and not exact.depth_valid_mask.any():
            raise ExactDepthFloorDatasetError(
                "visible metric-depth points produced no canonical R16 cell"
            )
        valid = exact.depth_valid_mask
        offsets = exact.surface_offset_cells
        rays = exact.ray_direction_local
        if (
            not np.isfinite(offsets).all()
            or not np.isfinite(rays).all()
            or np.any(offsets[~valid] != 0)
            or np.any(rays[~valid] != 0)
            or np.any(np.abs(offsets[valid]) > 0.500001)
            or (
                valid.any()
                and not np.allclose(
                    np.linalg.norm(rays[valid], axis=1),
                    1.0,
                    atol=2.0e-6,
                    rtol=0.0,
                )
            )
        ):
            raise ExactDepthFloorDatasetError(
                "exact-depth continuous payload violates its CPU contract"
            )

        floor, floor_valid, floor_z, floor_delta, onto_support = self._floor_payload(
            record=record,
            local_to_world=local_to_world,
        )
        preoccupied = sample["preoccupied_mask"].numpy().astype(
            np.bool_, copy=False
        )
        preoccupied_normal = sample["preoccupied_surface_normal"].numpy().astype(
            np.float32, copy=False
        )
        if floor_valid:
            preoccupied, preoccupied_normal = merge_floor_occupancy(
                preoccupied_mask=preoccupied,
                preoccupied_normal=preoccupied_normal,
                floor=floor,
            )
            sample["preoccupied_mask"] = torch.from_numpy(preoccupied.copy())
            sample["preoccupied_surface_normal"] = torch.from_numpy(
                preoccupied_normal.copy()
            )

        relation_active = bool(
            floor_valid
            and onto_support
            and self.exact_depth_floor_spec.use_physical_relation
        )
        relation_valid = floor.surface_mask.copy() if relation_active else np.zeros(
            TOKEN_COUNT, dtype=np.bool_
        )
        relation_ids = np.zeros(TOKEN_COUNT, dtype=np.int64)
        relation_ids[relation_valid] = self.exact_depth_floor_spec.onto_support_id
        if (
            np.any(relation_valid & ~floor.surface_mask)
            or np.any(relation_ids[~relation_valid] != 0)
            or np.any(
                relation_ids[relation_valid]
                != self.exact_depth_floor_spec.onto_support_id
            )
        ):
            raise ExactDepthFloorDatasetError(
                "physical relation is not a floor-scoped ONTO_SUPPORT field"
            )
        shape = (GRID_RESOLUTION, GRID_RESOLUTION, GRID_RESOLUTION)
        sample.update(
            {
                "exact_depth_valid_mask": torch.from_numpy(
                    exact.depth_valid_mask.reshape(shape).copy()
                ),
                "surface_offset_cells": torch.from_numpy(
                    exact.surface_offset_cells.reshape(*shape, 3).copy()
                ),
                "ray_direction_local": torch.from_numpy(
                    exact.ray_direction_local.reshape(*shape, 3).copy()
                ),
                "exact_depth_source_pixel_id": torch.from_numpy(
                    exact.source_pixel_id.reshape(shape).copy()
                ),
                "floor_surface_mask": torch.from_numpy(
                    floor.surface_mask.reshape(shape).copy()
                ),
                "physical_attribute_ids": torch.from_numpy(
                    relation_ids.reshape(shape).copy()
                ),
                "physical_attribute_valid_mask": torch.from_numpy(
                    relation_valid.reshape(shape).copy()
                ),
                "floor_valid": torch.tensor(floor_valid, dtype=torch.bool),
                "floor_z_world": torch.tensor(floor_z, dtype=torch.float32),
                "target_floor_delta_world": torch.tensor(
                    floor_delta, dtype=torch.float32
                ),
                "onto_support_label": torch.tensor(
                    relation_active, dtype=torch.bool
                ),
                "exact_depth_source_visible_pixel_count": torch.tensor(
                    exact.source_visible_pixel_count, dtype=torch.int64
                ),
            }
        )
        if include_debug and "_fixed_grid_debug" in sample:
            sample["_fixed_grid_debug"]["exact_depth_floor"] = {
                "physical_visible_mask": visible.copy(),
                "field_source": exact_audit["field_source"],
                "scene_depth": (
                    None
                    if exact_audit["scene_depth"] is None
                    else np.asarray(exact_audit["scene_depth"]).copy()
                ),
                "intrinsics": np.asarray(exact_audit["intrinsics"]).copy(),
                "cam2world": np.asarray(exact_audit["cam2world"]).copy(),
                "sidecar_pair_metadata": exact_audit[
                    "sidecar_pair_metadata"
                ],
                "exact_surface_field": exact,
                "floor": floor,
                "floor_valid": floor_valid,
                "floor_z_world": floor_z,
                "target_floor_delta_world": floor_delta,
                "onto_support_label": relation_active,
                "post_floor_preoccupied_mask": preoccupied.copy(),
                "post_floor_preoccupied_normal": preoccupied_normal.copy(),
                "physical_attribute_ids": relation_ids.reshape(shape).copy(),
                "physical_attribute_valid_mask": relation_valid.reshape(shape).copy(),
            }
        return sample


__all__ = ["ExactDepthFloorDatasetError", "ExactDepthFloorFixedGridDataset"]
