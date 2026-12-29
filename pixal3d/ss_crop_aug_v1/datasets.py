"""New dataset subclasses; legacy readers and geometry producers are reused."""
from __future__ import annotations

import hashlib
import io
import time

import numpy as np
import torch

from ..datasets.comob_stage2_ss import (
    ComobStage2SparseStructureDataset, SUCCESSOR_RELATION_SOURCE,
    _decode_instance, _raw_payload_without_content_hash,
    _read_comob_depth_cached, _read_regular_payload_without_hash,
    _verify_raw_size_only,
)
from ..exact_depth_floor_v1.geometry import build_exact_surface_field
from ..modules.spatial_control.depth_aware_field import compute_depth_aware_field
from ..ss_nearest_surface_field_v1.datasets import (
    ComobStage2NearestSurfaceFieldOnlySparseStructureDataset,
    ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset,
)
from ..ss_nearest_surface_field_v1.multicorpus import (
    ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset,
)
from ..utils.occluded_amodal_conditioning import patch_valid_fraction, sample_query_valid_weight
from .config import CropAugSpec
from .geometry import POLICIES, depth_projection_for_cube
from .images import build_union_inputs
from .support import occupancy_from_coords, support_from_world_mesh


class _CropAugDatasetMixin:
    def __init__(self, *args, crop_augmentation, **kwargs):
        self.crop_aug_spec = CropAugSpec.from_mapping(crop_augmentation)
        self._crop_aug_epoch = 0
        kwargs["load_ss_latent"] = False
        super().__init__(*args, **kwargs)
        field = self.ss_nearest_surface_field_spec
        exact = self.exact_depth_floor_spec
        if (field.use_legacy_preoccupied_geometry or field.use_legacy_inner_shell
                or not field.use_nearest_surface_field or exact.use_floor
                or not exact.use_continuous_depth):
            raise ValueError("crop augmentation supports continuous-depth field-only SS")
        if self.augmentation.get("augmentation_enabled", False):
            raise ValueError("use the existing three appearance variants, not static mask augmentation")

    @property
    def resume_identity(self):
        return {"version": "ss-crop-aug-dataset-resume-v1",
                "parent": super().resume_identity,
                "crop_augmentation": self.crop_aug_spec.identity()}

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, epoch = index
            self._crop_aug_epoch = int(epoch)
        return super().__getitem__(index)

    def _world_target_mesh(self, record):
        vertices, expected_sha = self._synthetic_target_geometry(record)
        if record.get("_minimal_pair_index") is True:
            condition_path = self._minimal_artifact_path(record, "r16_condition", label="crop-aug R16")
        else:
            condition_path = self.roots["r16"] / record["r16"]["condition"]["path"]
        path = condition_path.parents[1] / "mesh_r16.npz"
        payload = _read_regular_payload_without_hash(path, label="crop-aug GT mesh")
        if hashlib.sha256(payload).hexdigest() != expected_sha:
            raise ValueError("GT mesh changed during crop-aug loading")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            faces = data["faces"].copy()
        return vertices, faces, str(path), expected_sha

    def _load_pair(self, record, *, include_debug, input_variant=None,
                   variant_occurrence=0, crop_geometry_mode="visible"):
        if crop_geometry_mode != "visible":
            raise ValueError("SS crop augmentation must not be used as a SLat image delegate")
        started = time.perf_counter()
        sample = ComobStage2SparseStructureDataset._load_pair(
            self, record, include_debug=True, input_variant=input_variant,
            variant_occurrence=variant_occurrence)
        debug = sample.pop("_comob_stage2_debug")
        camera = self._camera(record)
        view = camera["views"][int(record["view_index"])]
        k = np.asarray(view["intrinsics_K"], dtype=np.float64)
        cam2world = np.asarray(view["cam2world"], dtype=np.float64)
        base = sample["scene_local_to_world"].numpy().astype(np.float64)
        vertices, faces, mesh_path, mesh_sha = self._world_target_mesh(record)
        inverse = np.linalg.inv(base)
        base_local = vertices @ inverse[:3,:3].T + inverse[:3,3]
        if np.abs(base_local.astype(np.float32)).max() > .5:
            raise ValueError("base cube does not contain the original GT target")
        scale = self.crop_aug_spec.scale_for(record["pair_key"], variant_occurrence, self._crop_aug_epoch)
        geometry = POLICIES[self.crop_aug_spec.policy](
            base, scale=scale, image_padding=self.crop_aug_spec.image_padding,
            intrinsics=k, cam2world=cam2world)
        sample["scene_local_to_world"] = torch.from_numpy(geometry.local_to_world.copy())
        depth_path = _verify_raw_size_only(self.roots["raw"], record["raw"]["scene_depth"], label="crop-aug depth")
        depth = _read_comob_depth_cached(str(depth_path))
        visible = np.ascontiguousarray(debug["physical_target_visible"] & ~debug["augmentation_mask"]
                                       & np.isfinite(depth) & (depth>0) & (depth<1e4))
        exact = build_exact_surface_field(scene_depth=depth, visible_mask=visible,
            intrinsics=k, cam2world=cam2world, local_to_world=geometry.local_to_world)
        projection, depth_geometry = depth_projection_for_cube(geometry.local_to_world, k, cam2world, depth.shape)
        masked_depth = np.where(visible, depth, 0).astype(np.float32)
        depth_field = compute_depth_aware_field(torch.from_numpy(masked_depth)[None,None],
                                                 depth_geometry, depth_band_radius=0)
        support = depth_field.sampled_depth[0].numpy()>0
        shape = (16,16,16)
        sample.update({
            "scene_feature_queries_ndc": torch.from_numpy(projection.feature_queries_ndc.copy()),
            "scene_in_camera_mask": torch.from_numpy(projection.in_camera_mask.copy()),
            "cached_sampled_depth": depth_field.sampled_depth[0].clone(),
            "cached_depth_delta_cells": depth_field.delta_cells[0].clone(),
            "cached_depth_support_mask": torch.from_numpy(support.copy()),
            "runtime_visible_depth_support_mask": torch.from_numpy(support.copy()),
            "exact_depth_valid_mask": torch.from_numpy(exact.depth_valid_mask.reshape(shape).copy()),
            "surface_offset_cells": torch.from_numpy(exact.surface_offset_cells.reshape(*shape,3).copy()),
            "ray_direction_local": torch.from_numpy(exact.ray_direction_local.reshape(*shape,3).copy()),
            "exact_depth_source_pixel_id": torch.from_numpy(exact.source_pixel_id.reshape(shape).copy()),
            "preoccupied_mask": torch.zeros(shape,dtype=torch.bool),
            "preoccupied_surface_normal": torch.zeros((*shape,3),dtype=torch.float32),
            "floor_surface_mask": torch.zeros(shape,dtype=torch.bool),
            "physical_attribute_ids": torch.zeros(shape,dtype=torch.int64),
            "physical_attribute_valid_mask": torch.zeros(shape,dtype=torch.bool),
            "floor_valid": torch.tensor(False),
            "floor_z_world": torch.tensor(float("nan"),dtype=torch.float32),
            "target_floor_delta_world": torch.tensor(float("nan"),dtype=torch.float32),
            "onto_support_label": torch.tensor(False),
            "exact_depth_source_visible_pixel_count": torch.tensor(exact.source_visible_pixel_count),
        })
        mapping = {}
        if self.ss_nearest_surface_field_spec.use_nearest_surface_relation:
            _, mapping = self.simulation_relation_index.lookup(
                scene_id=record["scene_id"], target_id=record["target_id"],
                context_object_ids=[x for x in record["objects_rendered"] if x != record["target_id"]])
        debug["_physical_relation_successor_context"] = {
            "source_policy": SUCCESSOR_RELATION_SOURCE, "mapping": mapping}
        sample = self._postprocess_exact_sample(record=record, sample=sample,
                                                 base_debug=debug, include_debug=True)
        field_audit = debug["ss_nearest_surface_field_v1"]
        available = np.unique(field_audit["source_triangle_ordinals"])
        context_ids = [int(field_audit["source_ids"][i].split(":",2)[1]) for i in available]
        instance_payload,_ = _raw_payload_without_content_hash(
            self.roots["raw"],record["raw"]["scene_instance"],label="crop-aug instances")
        segmentation = _decode_instance(instance_payload)
        images, target_weight, image_audit = build_union_inputs(
            scene_rgb=debug["scene_rgb8"], appearance_rgb=debug["appearance_rgb8"],
            segmentation=segmentation, target_instance_id=int(record["target_instance_label"]),
            instance_inventory=tuple(range(1, len(record["objects_rendered"])+1)), context_instance_ids=context_ids,
            variant=debug["input_variant"], amodal_mask=debug["amodal_mask"],
            effective_target_visible=debug["effective_target_visible"],
            augmentation_mask=debug["augmentation_mask"], full_to_crop=geometry.full_to_crop,
            feature_queries=projection.feature_queries_ndc, in_camera=projection.in_camera_mask)
        sample["cond"] = torch.from_numpy(images.crop.rgb8.copy())
        sample["scene_cond"] = torch.from_numpy(images.scene.rgb8.copy())
        sample["crop_patch_valid_ratio"] = torch.from_numpy(patch_valid_fraction(images.crop.ignore_resample_support))
        sample["scene_patch_valid_ratio"] = torch.from_numpy(patch_valid_fraction(images.scene.ignore_resample_support))
        sample["crop_aug_target_image_valid_weight"] = torch.from_numpy(target_weight.copy()).reshape(-1, 1)
        context_weight = sample_query_valid_weight(
            sample["scene_patch_valid_ratio"].numpy(), projection.feature_queries_ndc,
            projection.in_camera_mask)
        sample["occlusion_mixing_stats"] = torch.tensor([
            images.crop.ignore_resample_support.mean(),
            images.scene.ignore_resample_support.mean(),
            sample["crop_patch_valid_ratio"].mean().item(),
            sample["scene_patch_valid_ratio"].mean().item(),
            context_weight[projection.in_camera_mask].mean()
            if projection.in_camera_mask.any() else 0.0,
        ], dtype=torch.float32)
        support_started = time.perf_counter()
        coords = support_from_world_mesh(vertices,faces,geometry.local_to_world)
        support_seconds = time.perf_counter()-support_started
        sample["crop_aug_occupancy"] = torch.from_numpy(occupancy_from_coords(coords))
        sample["x_0"] = torch.zeros((8,16,16,16),dtype=torch.float32)
        sample["crop_aug_scale"] = torch.tensor(scale,dtype=torch.float32)
        sample["crop_aug_epoch"] = torch.tensor(self._crop_aug_epoch,dtype=torch.int64)
        sample["crop_aug_support_seconds"] = torch.tensor(support_seconds,dtype=torch.float32)
        sample["crop_aug_prepare_seconds"] = torch.tensor(time.perf_counter()-started,dtype=torch.float32)
        if include_debug:
            sample["_crop_aug_debug"] = {
                "base_local_to_world": base, "local_to_world": geometry.local_to_world,
                "full_to_crop": geometry.full_to_crop, "crop_box": geometry.crop_box,
                "cube_pixels": geometry.cube_pixels, "legacy_crop_rgb8": debug["crop_rgb8"],
                "legacy_full_to_crop": debug["full_to_crop"], "masked_depth": masked_depth,
                "scene_depth": depth, "segmentation": segmentation, "intrinsics": k,
                "cam2world": cam2world, "mesh_path": mesh_path, "mesh_sha256": mesh_sha,
                "coords": coords, "field": field_audit, "target_surface_local": exact.surface_point_local,
                **image_audit}
        return sample


class CropAugStage2SSDataset(_CropAugDatasetMixin, ComobStage2NearestSurfaceFieldOnlySparseStructureDataset):
    pass


class CropAugTwoStageSSDataset(_CropAugDatasetMixin, ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset):
    pass


class CropAugMultiCorpusSSDataset(ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset):
    stage1_child_dataset_cls = CropAugStage2SSDataset
    stage2_child_dataset_cls = CropAugTwoStageSSDataset

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.crop_aug_spec = self.children[0].crop_aug_spec
        if any(child.crop_aug_spec != self.crop_aug_spec for child in self.children):
            raise ValueError("all crop augmentation corpora must use one spec")

    def __getitem__(self,index):
        if isinstance(index,tuple):
            index,epoch=index
            child_index,_=self._locate(index)
            self.children[child_index]._crop_aug_epoch=int(epoch)
        return super().__getitem__(index)
