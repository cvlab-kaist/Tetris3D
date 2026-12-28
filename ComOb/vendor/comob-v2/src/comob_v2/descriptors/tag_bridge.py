"""Lossless adapter from C3 descriptors to the frozen tag evaluator fields."""

from __future__ import annotations

from typing import Iterable, Mapping

from comob_v2.descriptors.core import AssetDescriptors
from comob_v2.tags.evaluator import (
    AssetEvidence,
    CavityEvidence,
    MassEvidence,
    PatchEvidence,
    PcaEvidence,
    ScaleEvidence,
    ShapeEvidence,
    StablePoseEvidence,
)


def tag_evidence_from_descriptors(
    descriptors: AssetDescriptors,
    *,
    cavities: Iterable[CavityEvidence] = (),
    cavity_proxy_valid_by_scale: Mapping[int, frozenset[str]] | None = None,
) -> AssetEvidence:
    """Map named descriptor fields without recomputing any predicate input."""

    cavity_proxy_valid_by_scale = cavity_proxy_valid_by_scale or {}
    stable = tuple(
        StablePoseEvidence(
            stable_pose_id=pose.stable_pose_id,
            retained=True,
            bottom_patch_id=pose.bottom_patch_id,
            com_in_closed_bottom_hull=pose.com_in_closed_bottom_hull,
            patches=tuple(
                PatchEvidence(
                    patch_id=patch.patch_id,
                    eligible=patch.eligible,
                    area_m2=patch.area_m2,
                    rotated_normal_sum=patch.rotated_normal_sum,
                )
                for patch in pose.patches
            ),
        )
        for pose in descriptors.stable_poses
    )
    return AssetEvidence(
        asset_id=descriptors.asset_id,
        descriptor_resolved=True,
        stable_poses=stable,
        pca=PcaEvidence(
            pca_descriptor_id=descriptors.pca.pca_descriptor_id,
            resolved=descriptors.pca.resolved,
            major_axis_in_degenerate_block=descriptors.pca.major_axis_in_degenerate_block,
            lambda0=descriptors.pca.eigenvalues[0],
            lambda1=descriptors.pca.eigenvalues[1],
        ),
        cavities=tuple(cavities),
        shape=ShapeEvidence(
            shape_descriptor_id=descriptors.shape.shape_descriptor_id,
            horizontal_radius=descriptors.shape.horizontal_radius,
            height=descriptors.shape.height,
        ),
        mass=MassEvidence(
            mass_descriptor_id=descriptors.mass.mass_descriptor_id,
            material_volume=descriptors.mass.material_volume,
        ),
        scales=tuple(
            ScaleEvidence(
                scale_bin_index=scale.scale_bin_index,
                rational=scale.rational,
                mass_inertia_valid=scale.mass_inertia_valid,
                global_proxy_valid=scale.global_proxy_valid,
                cavity_proxy_valid_ids=cavity_proxy_valid_by_scale.get(
                    scale.scale_bin_index,
                    frozenset(),
                ),
            )
            for scale in descriptors.scales
        ),
    )
