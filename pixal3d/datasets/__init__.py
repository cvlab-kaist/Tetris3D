import importlib

__attributes = {
    'FlexiDualGridDataset': 'flexi_dual_grid',
    'SparseVoxelPbrDataset':'sparse_voxel_pbr',

    'SparseStructureLatent': 'sparse_structure_latent',
    'TextConditionedSparseStructureLatent': 'sparse_structure_latent',
    'ImageConditionedSparseStructureLatent': 'sparse_structure_latent',
    'SparseStructureLatentView': 'sparse_structure_latent',
    'ViewImageConditionedSparseStructureLatentView': 'sparse_structure_latent',

    'ComobSpatialControlDataset': 'comob_spatial_control',
    'ObjaverseSceneRoiDataset': 'objaverse_scene_roi',
    'AdaptiveSceneConditioningDataset': 'adaptive_scene_conditioning',
    'SceneObjectSidecarDataset': 'scene_object_sidecar',
    'OccludedAmodalSpatialControlDataset': 'occluded_amodal_spatial_control',
    'FixedGridOccludedAmodalDataset': 'fixed_grid_occluded_amodal',
    'FixedGridCompletePartialDataset': 'fixed_grid_complete_partial',
    'ComobStage2SparseStructureDataset': 'comob_stage2_ss',
    'ComobStage2ExactDepthSparseStructureDataset': 'comob_stage2_ss',
    'ComobTwoStageExactDepthSparseStructureDataset': 'comob_stage2_ss',
    'ComobMultiCorpusExactDepthSparseStructureDataset': 'comob_multicorpus_ss',
    'ComobTwoStageSLatDataset': 'comob_stage2_slat',
    'ComobMultiCorpusSLatDataset': 'comob_multicorpus_slat',
    'ExactDepthFloorSidecarFixedGridDataset': 'exact_depth_floor_sidecar',

    'SLat': 'structured_latent',
    'ImageConditionedSLat': 'structured_latent',
    'SLatShape': 'structured_latent_shape',
    'ImageConditionedSLatShape': 'structured_latent_shape',
    'SLatShapeView': 'structured_latent_shape',
    'ViewImageConditionedSLatShapeView': 'structured_latent_shape',
    'ViewImageConditionedSLatShapeSurfaceFieldView': 'structured_latent_shape',
    'ThreeDFrontSLatSurfaceFieldDataset': 'three_d_front_slat_surface_field',
    'ThreeDFrontSLatOccludedAmodalDataset': 'three_d_front_slat_occluded_amodal',
    'ThreeDFrontSLatTwoCohortDataset': 'three_d_front_slat_two_cohort',
    'VanguardPortableSLatDataset': 'vanguard_portable_slat',
    'SLatPbr': 'structured_latent_svpbr',
    'ImageConditionedSLatPbr': 'structured_latent_svpbr',
    'SLatPbrView': 'structured_latent_svpbr',
    'ViewImageConditionedSLatPbrView': 'structured_latent_svpbr',
}

__submodules = []

__all__ = list(__attributes.keys()) + __submodules

def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


if __name__ == '__main__':
    from .flexi_dual_grid import FlexiDualGridDataset
    from .sparse_voxel_pbr import SparseVoxelPbrDataset

    from .sparse_structure_latent import SparseStructureLatent, ImageConditionedSparseStructureLatent
    from .comob_spatial_control import ComobSpatialControlDataset
    from .objaverse_scene_roi import ObjaverseSceneRoiDataset
    from .adaptive_scene_conditioning import AdaptiveSceneConditioningDataset
    from .scene_object_sidecar import SceneObjectSidecarDataset
    from .occluded_amodal_spatial_control import (
        OccludedAmodalSpatialControlDataset,
    )
    from .fixed_grid_occluded_amodal import FixedGridOccludedAmodalDataset
    from .fixed_grid_complete_partial import FixedGridCompletePartialDataset
    from .comob_stage2_ss import (
        ComobStage2ExactDepthSparseStructureDataset,
        ComobStage2SparseStructureDataset,
        ComobTwoStageExactDepthSparseStructureDataset,
    )
    from .comob_stage2_slat import ComobTwoStageSLatDataset
    from .comob_multicorpus_slat import ComobMultiCorpusSLatDataset
    from .comob_multicorpus_ss import (
        ComobMultiCorpusExactDepthSparseStructureDataset,
    )
    from .exact_depth_floor_sidecar import ExactDepthFloorSidecarFixedGridDataset
    from .three_d_front_slat_occluded_amodal import (
        ThreeDFrontSLatOccludedAmodalDataset,
    )
    from .vanguard_portable_slat import VanguardPortableSLatDataset
    from .structured_latent import SLat, ImageConditionedSLat
    from .structured_latent_shape import SLatShape, ImageConditionedSLatShape
    from .structured_latent_svpbr import SLatPbr, ImageConditionedSLatPbr
