"""Physical descriptors derived from one canonical C2 solid."""

from comob_v2.descriptors.core import (
    AssetDescriptors,
    MassProperties,
    PatchDescriptor,
    PcaDescriptor,
    ScaleDescriptor,
    ShapeDescriptor,
    StablePoseDescriptor,
    build_asset_descriptors,
    canonical_triangles,
)
from comob_v2.descriptors.cavity import (
    CavityBuildResult,
    CavityDescriptor,
    HeightFieldCavityAuthority,
    build_cavity_descriptors,
)
from comob_v2.descriptors.tag_bridge import tag_evidence_from_descriptors

__all__ = [
    "AssetDescriptors",
    "CavityBuildResult",
    "CavityDescriptor",
    "HeightFieldCavityAuthority",
    "MassProperties",
    "PatchDescriptor",
    "PcaDescriptor",
    "ScaleDescriptor",
    "ShapeDescriptor",
    "StablePoseDescriptor",
    "build_asset_descriptors",
    "build_cavity_descriptors",
    "canonical_triangles",
    "tag_evidence_from_descriptors",
]
