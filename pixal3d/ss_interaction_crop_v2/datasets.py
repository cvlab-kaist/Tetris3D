"""New reader orchestration around unchanged appearance/field/image/SS producers."""
from __future__ import annotations

import time

import numpy as np
import torch

from ..datasets.comob_stage2_ss import (
    ComobStage2SparseStructureDataset, SUCCESSOR_RELATION_SOURCE,
    _decode_instance, _raw_payload_without_content_hash,
    _read_comob_depth_cached, _verify_raw_size_only,
)
from ..exact_depth_floor_v1.geometry import build_exact_surface_field
from ..modules.spatial_control.depth_aware_field import compute_depth_aware_field
from ..ss_crop_aug_v1.datasets import (
    _CropAugDatasetMixin, CropAugMultiCorpusSSDataset,
)
from ..ss_crop_aug_v1.geometry import depth_projection_for_cube
from ..ss_crop_aug_v1.support import occupancy_from_coords
from ..ss_nearest_surface_field_v1.datasets import (
    ComobStage2NearestSurfaceFieldOnlySparseStructureDataset,
    ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset,
)
from ..utils.occluded_amodal_conditioning import patch_valid_fraction, sample_query_valid_weight
from .config import InteractionCropSpec, MODES
from .geometry import prepare_training_geometry, select_primitive_mask
from .images import build_target_inputs


class _InteractionCropMixin(_CropAugDatasetMixin):
    def _finalize_image_sample(self, sample, *, appearance_rgb):
        """Optional successor input; never modify the existing image producer."""
        return sample

    def __init__(self, *args, crop_augmentation, **kwargs):
        spec = InteractionCropSpec.from_mapping(crop_augmentation)
        super().__init__(*args, crop_augmentation=spec.encoder_spec().to_dict(), **kwargs)
        self.crop_aug_spec = spec
        if self.simulation_relation_index is None:
            self.close()
            raise ValueError("interaction crops require an explicit simulation relation index")
        self.header = {**self.header, "ss_interaction_crop_v2": spec.identity()}

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        value["version"] = "ss-interaction-crop-dataset-resume-v2"
        return value

    def _load_pair(self, record, *, include_debug, input_variant=None,
                   variant_occurrence=0, crop_geometry_mode="visible"):
        if crop_geometry_mode != "visible":
            raise ValueError("interaction crop training reader is not a SLat image delegate")
        started = time.perf_counter()
        sample = ComobStage2SparseStructureDataset._load_pair(
            self, record, include_debug=True, input_variant=input_variant,
            variant_occurrence=variant_occurrence, crop_geometry_mode="amodal")
        debug = sample.pop("_comob_stage2_debug")
        camera = self._camera(record)
        view = camera["views"][int(record["view_index"])]
        k = np.asarray(view["intrinsics_K"], dtype=np.float64)
        cam = np.asarray(view["cam2world"], dtype=np.float64)
        base = sample["scene_local_to_world"].numpy().astype(np.float64)
        vertices, faces, mesh_path, mesh_sha = self._world_target_mesh(record)
        inv_base = np.linalg.inv(base)
        base_local = vertices @ inv_base[:3, :3].T + inv_base[:3, 3]
        if np.abs(base_local.astype(np.float32)).max() > .5:
            raise ValueError("base cube does not contain the original GT target")
        payload, _ = _raw_payload_without_content_hash(
            self.roots["raw"], record["raw"]["scene_instance"], label="interaction-crop instances")
        seg = _decode_instance(payload)
        depth_path = _verify_raw_size_only(
            self.roots["raw"], record["raw"]["scene_depth"], label="interaction-crop depth")
        depth = _read_comob_depth_cached(str(depth_path))
        _, mapping = self.simulation_relation_index.lookup(
            scene_id=record["scene_id"], target_id=record["target_id"],
            context_object_ids=[x for x in record["objects_rendered"] if x != record["target_id"]])
        primitive, related, ids = select_primitive_mask(
            segmentation=seg, instance_labels=camera["instance_labels"],
            target_id=record["target_id"], relation_mapping=mapping,
            variant=debug["input_variant"], amodal_mask=debug["amodal_mask"],
            augmentation_mask=debug["augmentation_mask"])
        visible = np.ascontiguousarray(debug["physical_target_visible"] & ~debug["augmentation_mask"]
            & np.isfinite(depth) & (depth > 0) & (depth < 1e4))
        appearance = debug["effective_target_visible"]
        amodal_count = int(np.count_nonzero(debug["amodal_mask"]))
        audit = dict(pair_key=record["pair_key"], target=record["target_id"],
                     input_variant=debug["input_variant"], requested_input_variant=input_variant,
                     related_objects=related, related_instance_ids=ids, relation_mapping=mapping,
                     relation_source=SUCCESSOR_RELATION_SOURCE, gt_mesh_sha256=mesh_sha,
                     physical_occlusion_fraction=1 - int(np.count_nonzero(debug["physical_target_visible"])) / max(1, amodal_count),
                     appearance_occlusion_fraction=1 - int(np.count_nonzero(appearance)) / max(1, amodal_count),
                     field_inventory="unchanged production inventory including analytic floor; not restricted to RGB IDs",
                     bbox_context_instance_ids=ids, rgb_context_instance_ids=[])
        return self._finish_interaction_crop(
            started=started, sample=sample, record=record, debug=debug, camera=camera, k=k, cam=cam,
            base=base, vertices=vertices, faces=faces, mesh_path=mesh_path, mesh_sha=mesh_sha,
            seg=seg, depth=depth, mapping=mapping, primitive=primitive, visible=visible,
            appearance=appearance, audit=audit, variant_occurrence=variant_occurrence,
            include_debug=include_debug)

    def _finish_interaction_crop(self, *, started, sample, record, debug, camera, k, cam, base,
                                 vertices, faces, mesh_path, mesh_sha, seg, depth, mapping,
                                 primitive, visible, appearance, audit, variant_occurrence, include_debug):
        """Shared geometry, exact depth, target-only DINO and online support boundary."""
        augmentation = self.crop_aug_spec.draw(record["pair_key"], variant_occurrence, self._crop_aug_epoch)
        tick = time.perf_counter()
        selected, coords = prepare_training_geometry(
            base_cube=base, base_full_to_crop=debug["full_to_crop"], vertices_world=vertices, faces=faces,
            target_visible=appearance, primitive_visible=primitive, depth_visible=visible, depth=depth,
            intrinsics=k, cam2world=cam, augmentation=augmentation,
            visible_crop_multiplier=self.crop_aug_spec.visible_crop_multiplier)
        support_seconds = time.perf_counter() - tick
        geometry = selected.geometry
        audit.update(selected.audit)
        inv = np.linalg.inv(geometry.local_to_world)
        gt_local = vertices @ inv[:3, :3].T + inv[:3, 3]
        matrix, affine = geometry.local_to_world, geometry.full_to_crop
        exact = build_exact_surface_field(scene_depth=depth, visible_mask=visible,
            intrinsics=k, cam2world=cam, local_to_world=matrix)
        projection, depth_geometry = depth_projection_for_cube(matrix, k, cam, depth.shape)
        masked_depth = np.where(visible, depth, 0).astype(np.float32)
        depth_field = compute_depth_aware_field(torch.from_numpy(masked_depth)[None, None],
            depth_geometry, depth_band_radius=0)
        support = depth_field.sampled_depth[0].numpy() > 0
        shape = (16, 16, 16)
        sample.update({
            "scene_local_to_world": torch.from_numpy(matrix.copy()),
            "scene_feature_queries_ndc": torch.from_numpy(projection.feature_queries_ndc.copy()),
            "scene_in_camera_mask": torch.from_numpy(projection.in_camera_mask.copy()),
            "cached_sampled_depth": depth_field.sampled_depth[0].clone(),
            "cached_depth_delta_cells": depth_field.delta_cells[0].clone(),
            "cached_depth_support_mask": torch.from_numpy(support.copy()),
            "runtime_visible_depth_support_mask": torch.from_numpy(support.copy()),
            "exact_depth_valid_mask": torch.from_numpy(exact.depth_valid_mask.reshape(shape).copy()),
            "surface_offset_cells": torch.from_numpy(exact.surface_offset_cells.reshape(*shape, 3).copy()),
            "ray_direction_local": torch.from_numpy(exact.ray_direction_local.reshape(*shape, 3).copy()),
            "exact_depth_source_pixel_id": torch.from_numpy(exact.source_pixel_id.reshape(shape).copy()),
            "preoccupied_mask": torch.zeros(shape, dtype=torch.bool),
            "preoccupied_surface_normal": torch.zeros((*shape, 3), dtype=torch.float32),
            "floor_surface_mask": torch.zeros(shape, dtype=torch.bool),
            "physical_attribute_ids": torch.zeros(shape, dtype=torch.int64),
            "physical_attribute_valid_mask": torch.zeros(shape, dtype=torch.bool),
            "floor_valid": torch.tensor(False),
            "floor_z_world": torch.tensor(float("nan"), dtype=torch.float32),
            "target_floor_delta_world": torch.tensor(float("nan"), dtype=torch.float32),
            "onto_support_label": torch.tensor(False),
            "exact_depth_source_visible_pixel_count": torch.tensor(exact.source_visible_pixel_count),
        })
        debug["_physical_relation_successor_context"] = {
            "source_policy": SUCCESSOR_RELATION_SOURCE, "mapping": mapping}
        sample = self._postprocess_exact_sample(record=record, sample=sample,
            base_debug=debug, include_debug=True)
        field = debug["ss_nearest_surface_field_v1"]
        images, target_weight, image_audit = build_target_inputs(
            scene_rgb=debug["scene_rgb8"], appearance_rgb=debug["appearance_rgb8"], segmentation=seg,
            target_instance_id=int(record["target_instance_label"]),
            instance_inventory=tuple(int(v) for v in camera["instance_labels"].values()),
            variant=debug["input_variant"], amodal_mask=debug["amodal_mask"],
            effective_target_visible=appearance, augmentation_mask=debug["augmentation_mask"],
            full_to_crop=affine, feature_queries=projection.feature_queries_ndc, in_camera=projection.in_camera_mask)
        audit["rgb_policy"] = image_audit["rgb_policy"]
        sample["cond"] = torch.from_numpy(images.crop.rgb8.copy())
        sample["scene_cond"] = torch.from_numpy(images.scene.rgb8.copy())
        sample["crop_patch_valid_ratio"] = torch.from_numpy(patch_valid_fraction(images.crop.ignore_resample_support))
        sample["scene_patch_valid_ratio"] = torch.from_numpy(patch_valid_fraction(images.scene.ignore_resample_support))
        sample["crop_aug_target_image_valid_weight"] = torch.from_numpy(target_weight.copy()).reshape(-1, 1)
        context_weight = sample_query_valid_weight(sample["scene_patch_valid_ratio"].numpy(),
            projection.feature_queries_ndc, projection.in_camera_mask)
        sample["occlusion_mixing_stats"] = torch.tensor([
            images.crop.ignore_resample_support.mean(), images.scene.ignore_resample_support.mean(),
            sample["crop_patch_valid_ratio"].mean().item(), sample["scene_patch_valid_ratio"].mean().item(),
            context_weight[projection.in_camera_mask].mean() if projection.in_camera_mask.any() else 0.0,
        ], dtype=torch.float32)
        sample["crop_aug_support_seconds"] = torch.tensor(support_seconds, dtype=torch.float32)
        sample["crop_aug_occupancy"] = torch.from_numpy(occupancy_from_coords(coords))
        sample["x_0"] = torch.zeros((8, 16, 16, 16), dtype=torch.float32)
        sample["crop_aug_scale"] = torch.tensor(audit["crop_scale"], dtype=torch.float32)
        sample["interaction_crop_requested_mode"] = torch.tensor(MODES[audit["requested_mode"]], dtype=torch.int64)
        sample["interaction_crop_effective_mode"] = torch.tensor(MODES[audit["effective_mode"]], dtype=torch.int64)
        sample["interaction_crop_fallback"] = torch.tensor(audit["fallback_reason"] is not None)
        sample["interaction_crop_target_outside_fraction"] = torch.tensor(audit["target_outside_crop_fraction"], dtype=torch.float32)
        sample["crop_aug_epoch"] = torch.tensor(self._crop_aug_epoch, dtype=torch.int64)
        sample["crop_aug_prepare_seconds"] = torch.tensor(time.perf_counter() - started, dtype=torch.float32)
        audit.update(support_count=len(coords), exact_depth_cells=int(exact.depth_valid_mask.sum()),
                     crop_shape=list(sample["cond"].shape), scene_shape=list(sample["scene_cond"].shape),
                     relation_ids=sorted(set(sample["physical_attribute_ids"][sample["physical_attribute_valid_mask"]].tolist())),
                     relation_valid_cells=int(sample["physical_attribute_valid_mask"].sum()))
        if include_debug:
            sample["_interaction_crop_debug"] = dict(
                audit=audit, base_local_to_world=base, local_to_world=matrix, full_to_crop=affine,
                base_full_to_crop=debug["full_to_crop"],
                crop_box=geometry.crop_box, cube_pixels=geometry.cube_pixels,
                raw_scene_rgb=debug["scene_rgb8"], legacy_crop=debug["crop_rgb8"],
                masked_depth=masked_depth, depth_visible=visible, scene_depth=depth, segmentation=seg,
                intrinsics=k, cam2world=cam, mesh_path=mesh_path, mesh_sha256=mesh_sha,
                coords=coords, gt_local=gt_local, target_surface_local=exact.surface_point_local,
                field=field, bbox_primitive_visible_mask=primitive, **image_audit)
        return self._finalize_image_sample(sample, appearance_rgb=debug["appearance_rgb8"])


class InteractionCropStage2SSDataset(_InteractionCropMixin, ComobStage2NearestSurfaceFieldOnlySparseStructureDataset):
    pass


class InteractionCropTwoStageSSDataset(_InteractionCropMixin, ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset):
    pass


class InteractionCropMultiCorpusSSDataset(CropAugMultiCorpusSSDataset):
    stage1_child_dataset_cls = InteractionCropStage2SSDataset
    stage2_child_dataset_cls = InteractionCropTwoStageSSDataset

    @property
    def resume_identity(self):
        return {**super().resume_identity, "version": "ss-interaction-crop-multicorpus-resume-v2",
                "interaction_crop": self.crop_aug_spec.identity()}
