"""Uniform multi-corpus adapter for the R16 nearest-surface successor."""

from __future__ import annotations

from ..ss_inner_shell_v1.multicorpus import (
    ComobMultiCorpusInnerShellExactDepthSparseStructureDataset,
)
from ..datasets.comob_multicorpus_ss import (
    ComobMultiCorpusExactDepthSparseStructureDataset,
)
from .datasets import (
    ComobStage2NearestSurfaceFieldOnlySparseStructureDataset,
    ComobStage2NearestSurfaceFieldSparseStructureDataset,
    ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset,
    ComobTwoStageNearestSurfaceFieldSparseStructureDataset,
    SSNearestSurfaceFieldDatasetError,
)


class ComobMultiCorpusNearestSurfaceFieldSparseStructureDataset(
    ComobMultiCorpusInnerShellExactDepthSparseStructureDataset
):
    """Logical concatenation whose children share one typed field contract."""

    dataset_name = "comob-multicorpus-nearest-surface-field-sparse-structure"
    stage1_child_dataset_cls = (
        ComobStage2NearestSurfaceFieldSparseStructureDataset
    )
    stage2_child_dataset_cls = (
        ComobTwoStageNearestSurfaceFieldSparseStructureDataset
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        specs = tuple(
            getattr(child, "ss_nearest_surface_field_spec", None)
            for child in self.children
        )
        if not specs or any(spec is None or spec != specs[0] for spec in specs):
            self.close()
            raise SSNearestSurfaceFieldDatasetError(
                "all corpus children must use one nearest-surface specification"
            )
        self.ss_nearest_surface_field_spec = specs[0]
        self.header = {
            **self.header,
            "ss_nearest_surface_field_v1": (
                self.ss_nearest_surface_field_spec.to_dict()
            ),
        }

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        value["version"] = "comob-multicorpus-nearest-surface-resume-v1"
        value["ss_nearest_surface_field"] = (
            self.ss_nearest_surface_field_spec.to_dict()
        )
        return value


class ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset(
    ComobMultiCorpusExactDepthSparseStructureDataset
):
    """Uniform logical concatenation without any inner-shell child class."""

    dataset_name = (
        "comob-multicorpus-nearest-surface-field-only-sparse-structure"
    )
    stage1_child_dataset_cls = (
        ComobStage2NearestSurfaceFieldOnlySparseStructureDataset
    )
    stage2_child_dataset_cls = (
        ComobTwoStageNearestSurfaceFieldOnlySparseStructureDataset
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        specs = tuple(
            getattr(child, "ss_nearest_surface_field_spec", None)
            for child in self.children
        )
        if not specs or any(spec is None or spec != specs[0] for spec in specs):
            self.close()
            raise SSNearestSurfaceFieldDatasetError(
                "all field-only children must use one nearest-surface spec"
            )
        self.ss_nearest_surface_field_spec = specs[0]
        if (
            self.ss_nearest_surface_field_spec.use_legacy_preoccupied_geometry
            or self.ss_nearest_surface_field_spec.use_legacy_inner_shell
        ):
            self.close()
            raise SSNearestSurfaceFieldDatasetError(
                "field-only multi-corpus rejects legacy geometry"
            )
        self.header = {
            **self.header,
            "ss_nearest_surface_field_v1": (
                self.ss_nearest_surface_field_spec.to_dict()
            ),
        }

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        value["version"] = "comob-multicorpus-nearest-surface-field-only-v1"
        value["ss_nearest_surface_field"] = (
            self.ss_nearest_surface_field_spec.to_dict()
        )
        value["legacy_geometry"] = "absent"
        return value


__all__ = [
    "ComobMultiCorpusNearestSurfaceFieldOnlySparseStructureDataset",
    "ComobMultiCorpusNearestSurfaceFieldSparseStructureDataset",
]
