"""Multi-corpus adapter selecting only the opt-in inner-shell children."""

from __future__ import annotations

from ..datasets.comob_multicorpus_ss import (
    ComobMultiCorpusExactDepthSparseStructureDataset,
)
from .datasets import (
    ComobStage2InnerShellExactDepthSparseStructureDataset,
    ComobTwoStageInnerShellExactDepthSparseStructureDataset,
    SSInnerShellDatasetError,
)


class ComobMultiCorpusInnerShellExactDepthSparseStructureDataset(
    ComobMultiCorpusExactDepthSparseStructureDataset
):
    """Uniform logical concatenation with V1 surface/inner semantics."""

    dataset_name = "comob-multicorpus-inner-shell-exact-depth-sparse-structure"
    stage1_child_dataset_cls = (
        ComobStage2InnerShellExactDepthSparseStructureDataset
    )
    stage2_child_dataset_cls = (
        ComobTwoStageInnerShellExactDepthSparseStructureDataset
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        child_specs = tuple(
            getattr(child, "ss_inner_shell_spec", None)
            for child in self.children
        )
        if not child_specs or any(
            spec is None or spec != child_specs[0] for spec in child_specs
        ):
            self.close()
            raise SSInnerShellDatasetError(
                "all corpus children must use the same inner-shell specification"
            )
        self.ss_inner_shell_spec = child_specs[0]
        self.header = {
            **self.header,
            "ss_inner_shell_v1": self.ss_inner_shell_spec.to_dict(),
        }

    @property
    def resume_identity(self):
        value = dict(super().resume_identity)
        value["version"] = "comob-multicorpus-inner-shell-resume-v1"
        value["inner_shell_child_contract"] = "strict-solid-one-cell-v1"
        return value


__all__ = [
    "ComobMultiCorpusInnerShellExactDepthSparseStructureDataset",
]
