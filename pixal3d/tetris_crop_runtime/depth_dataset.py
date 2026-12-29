"""Isolated dataset adapter: replace ONLY exact-depth evidence, after geometry."""
from __future__ import annotations

import time

import torch

from ..exact_depth_floor_v1.geometry import build_exact_surface_field
from ..ss_interaction_crop_v2.datasets import InteractionCropStage2SSDataset, InteractionCropTwoStageSSDataset
from .depth_evidence import DepthEvidenceSpec, augment_depth
from .runtime import TetrisWeightedInteractionCropSSDataset


DEPTH_KEYS = frozenset({"exact_depth_valid_mask", "surface_offset_cells", "ray_direction_local",
                        "exact_depth_source_pixel_id", "exact_depth_source_visible_pixel_count"})


def apply_to_sample(sample, spec, *, pair_key, occurrence, epoch):
    """Same post-geometry boundary used by training AND the review exporter."""
    debug = sample["_interaction_crop_debug"]
    depth, visible = debug["scene_depth"], debug["depth_visible"]
    started = time.perf_counter()
    augmented, selected, audit = augment_depth(depth, visible, spec,
        pair_key=pair_key, occurrence=occurrence, epoch=epoch)
    result = dict(sample)
    exact = None
    if (audit["draw"]["range_applied"] or audit["draw"]["interior_applied"]
            or audit["draw"].get("uniform_applied")):
        exact = build_exact_surface_field(scene_depth=augmented, visible_mask=selected,
            intrinsics=debug["intrinsics"], cam2world=debug["cam2world"], local_to_world=debug["local_to_world"])
        shape = sample["exact_depth_valid_mask"].shape
        result.update(
            exact_depth_valid_mask=torch.from_numpy(exact.depth_valid_mask.reshape(shape).copy()),
            surface_offset_cells=torch.from_numpy(exact.surface_offset_cells.reshape(*shape, 3).copy()),
            ray_direction_local=torch.from_numpy(exact.ray_direction_local.reshape(*shape, 3).copy()),
            exact_depth_source_pixel_id=torch.from_numpy(exact.source_pixel_id.reshape(shape).copy()),
            exact_depth_source_visible_pixel_count=torch.tensor(exact.source_visible_pixel_count),
        )
    audit.update(exact_cells_before=int(sample["exact_depth_valid_mask"].sum()),
                 exact_cells_after=int(result["exact_depth_valid_mask"].sum()),
                 seconds=time.perf_counter() - started)
    result["_interaction_crop_debug"] = {**debug, "depth_evidence": {
        "audit": audit, "condition_depth": augmented, "condition_visible": selected,
        "condition_surface_local": exact.surface_point_local if exact is not None else debug["target_surface_local"],
    }}
    return result


class _DepthEvidenceMixin:
    def __init__(self, *args, depth_evidence_augmentation=None, **kwargs):
        self.depth_evidence_spec = DepthEvidenceSpec.from_mapping(depth_evidence_augmentation)
        super().__init__(*args, **kwargs)

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        if self.depth_evidence_spec.enabled:
            value["depth_evidence_augmentation"] = self.depth_evidence_spec.to_dict()
        return value

    def _load_pair(self, record, *, include_debug, input_variant=None,
                   variant_occurrence=0, crop_geometry_mode="visible"):
        spec = self.depth_evidence_spec
        sample = super()._load_pair(record, include_debug=include_debug or spec.enabled,
            input_variant=input_variant, variant_occurrence=variant_occurrence, crop_geometry_mode=crop_geometry_mode)
        if spec.enabled:
            sample = apply_to_sample(sample, spec, pair_key=record["pair_key"],
                occurrence=variant_occurrence, epoch=self._crop_aug_epoch)
            if not include_debug:
                sample.pop("_interaction_crop_debug")
        return sample


class DepthEvidenceInteractionCropStage2SSDataset(_DepthEvidenceMixin, InteractionCropStage2SSDataset):
    pass


class DepthEvidenceInteractionCropTwoStageSSDataset(_DepthEvidenceMixin, InteractionCropTwoStageSSDataset):
    pass


class TetrisDepthEvidenceInteractionCropSSDataset(TetrisWeightedInteractionCropSSDataset):
    stage1_child_dataset_cls = DepthEvidenceInteractionCropStage2SSDataset
    stage2_child_dataset_cls = DepthEvidenceInteractionCropTwoStageSSDataset

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        spec = self.children[0].depth_evidence_spec
        if spec.enabled:
            value["depth_evidence_augmentation"] = spec.to_dict()
        return value
