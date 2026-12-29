"""Direct, unweighted composition of independent CoMoB Shape-SLat corpora.

Each child keeps its own render, Stage-2, relation, and bounded-surface roots.
The outer dataset only concatenates logical sample spaces, so corpus exposure
is determined by physical pair count and never by a hidden weight or quota.
"""

from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch.distributed as dist
from torch.utils.data import Dataset

from .comob_multicorpus_ss import (
    MULTICORPUS_DESCRIPTOR_SCHEMA,
    UNIFORM_SAMPLE_POLICY,
    ComobMultiCorpusDatasetError,
    _CombinedRelationStatistics,
    _CorpusRuntimeSpec,
)
from .comob_stage2_slat import (
    COMOB_SLAT_DATASET_IDENTITY_SCHEMA,
    ComobTwoStageSLatDataset,
)
from .slat_surface_field_bounded_sidecar import (
    BOUNDED_DISTANCE2_ARITHMETIC_COMPATIBILITY,
)


MULTICORPUS_SLAT_RESUME_SCHEMA = "comob-multicorpus-shape-slat-resume-v1"


def _is_primary_process() -> bool:
    """Return whether startup progress belongs on this process's stdout."""

    return (
        not dist.is_available()
        or not dist.is_initialized()
        or dist.get_rank() == 0
    )


def _surface_root(spec: _CorpusRuntimeSpec) -> Path:
    """Resolve the two supported packaged surface-field layouts."""

    if spec.surface_field_root is not None:
        if not (spec.surface_field_root / "index.json").is_file():
            raise ComobMultiCorpusDatasetError("explicit surface root lacks index.json")
        return spec.surface_field_root
    candidates = (
        spec.relation_index_path.parent / "slat-surface-field-bounded",
        spec.stage2_root / "slat-surface-field-bounded",
    )
    for candidate in candidates:
        if (candidate / "index.json").is_file():
            return candidate.resolve(strict=True)
    raise ComobMultiCorpusDatasetError(
        f"corpus[{spec.name}] has no bounded surface-field root beside its "
        "relation index or under its Stage-2 root"
    )


class _MultiCorpusSLatResumeGuard:
    """Validate every child's cheap SquashFS/stat identity on native resume."""

    def __init__(self, dataset: "ComobMultiCorpusSLatDataset") -> None:
        self.dataset = dataset

    def validate_current_bytes(self, *, include_sidecars: bool) -> None:
        if include_sidecars is not True:
            raise ComobMultiCorpusDatasetError(
                "multi-corpus SLat resume must include selected sidecars"
            )
        for child in self.dataset.children:
            child.surface_field_index.validate_current_bytes(
                include_sidecars=True
            )


class ComobMultiCorpusSLatDataset(Dataset):
    """Concatenate Shape-SLat corpora while preserving each child contract."""

    dataset_name = "comob-multicorpus-shape-slat"
    requires_exact_unprefetched_resume = True
    allows_strict_native_resume_after_topology_migration = True

    def __init__(
        self,
        root: str | Path,
        *,
        corpora: Sequence[Mapping[str, Any]],
        child_args: Mapping[str, Any],
    ) -> None:
        super().__init__()
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir() or self.root.is_symlink():
            raise ComobMultiCorpusDatasetError(
                "multi-corpus base root must be a real directory"
            )
        if (
            not isinstance(corpora, Sequence)
            or isinstance(corpora, (str, bytes))
            or not corpora
        ):
            raise ComobMultiCorpusDatasetError("corpora must be a non-empty list")
        if not isinstance(child_args, Mapping):
            raise ComobMultiCorpusDatasetError("child_args must be a mapping")

        common_child_args = dict(child_args)
        forbidden = {
            "root",
            "pair_index_path",
            "raw_root_override",
            "simulation_relation_index_path",
            "surface_field_root",
            "allow_distance2_arithmetic_compatibility",
            "artifact_roots",
        }
        overlap = forbidden.intersection(common_child_args)
        if overlap:
            raise ComobMultiCorpusDatasetError(
                f"child_args contains corpus-specific fields: {sorted(overlap)}"
            )

        specs = []
        for index, value in enumerate(corpora):
            if not isinstance(value, Mapping):
                raise ComobMultiCorpusDatasetError(
                    f"corpus[{index}] must be a mapping"
                )
            specs.append(
                _CorpusRuntimeSpec.from_mapping(self.root, value, index=index)
            )
        names = [spec.name for spec in specs]
        if len(names) != len(set(names)):
            raise ComobMultiCorpusDatasetError("corpus names must be unique")

        children = []
        surface_roots = []
        cumulative_ends = []
        physical_counts = []
        total = 0
        emit_startup_progress = _is_primary_process()
        try:
            for spec in specs:
                surface_root = _surface_root(spec)
                if emit_startup_progress:
                    print(
                        f"[COMOB-SLAT-MULTICORPUS] loading corpus={spec.name} "
                        f"pair_index={spec.pair_index_path}",
                        flush=True,
                    )
                child = ComobTwoStageSLatDataset(
                    spec.stage2_root,
                    **common_child_args,
                    pair_index_path=spec.pair_index_path,
                    raw_root_override=spec.raw_root,
                    simulation_relation_index_path=spec.relation_index_path,
                    surface_field_root=surface_root,
                    **({"artifact_roots": spec.artifact_roots} if spec.artifact_roots else {}),
                    allow_distance2_arithmetic_compatibility=(
                        spec.distance2_arithmetic_compatibility
                    ),
                )
                child_length = len(child)
                physical_count = int(child._physical_pair_count)
                if child_length <= 0 or physical_count <= 0:
                    raise ComobMultiCorpusDatasetError(
                        f"corpus[{spec.name}] contains no samples"
                    )
                total += child_length
                children.append(child)
                surface_roots.append(surface_root)
                cumulative_ends.append(total)
                physical_counts.append(physical_count)
        except Exception:
            for child in children:
                child.close()
            raise

        try:
            field_specs = [child.surface_field_spec for child in children]
            field_digests = [spec.digest_hex for spec in field_specs]
            if len(set(field_digests)) != 1:
                raise ComobMultiCorpusDatasetError(
                    "all corpora must use the same surface-field specification"
                )
            recipes = [child.input_variant_recipe for child in children]
            if len(set(recipes)) != 1:
                raise ComobMultiCorpusDatasetError(
                    "all corpora must use the same input variant recipe"
                )
            projection_resolutions = {
                int(
                    child.surface_field_dataset_identity[
                        "dino_projection_grid_resolution"
                    ]
                )
                for child in children
            }
            if projection_resolutions != {64}:
                raise ComobMultiCorpusDatasetError(
                    "all corpora must use the R64 DINO projection contract"
                )
        except Exception:
            for child in children:
                child.close()
            raise

        self.corpus_specs = tuple(specs)
        self.children = tuple(children)
        self.surface_roots = tuple(surface_roots)
        self._cumulative_ends = tuple(cumulative_ends)
        self._physical_pair_count = sum(physical_counts)
        self._logical_sample_count = total
        self.input_variant_recipe = recipes[0]
        self.surface_field_spec = field_specs[0]
        self.simulation_relation_index = _CombinedRelationStatistics(
            self.children, names
        )
        self._corpus_identity_rows = tuple(
            {
                "name": spec.name,
                "stage2_root": str(spec.stage2_root),
                "raw_root": str(spec.raw_root),
                "pair_index_path": str(spec.pair_index_path),
                "relation_index_path": str(spec.relation_index_path),
                "surface_field_root": str(surface_root),
                "distance2_arithmetic_compatibility": (
                    spec.distance2_arithmetic_compatibility
                ),
                "physical_pair_count": physical_count,
                "logical_sample_count": len(child),
                "dataset_identity": deepcopy(child.resume_identity()),
            }
            for spec, surface_root, child, physical_count in zip(
                specs, surface_roots, children, physical_counts
            )
        )
        first_identity = children[0].surface_field_dataset_identity
        self.surface_field_dataset_identity = {
            "schema_version": COMOB_SLAT_DATASET_IDENTITY_SCHEMA,
            "composition": "multi-corpus-v1",
            "composition_resume_schema": MULTICORPUS_SLAT_RESUME_SCHEMA,
            "descriptor_schema_version": MULTICORPUS_DESCRIPTOR_SCHEMA,
            "sampling_policy": UNIFORM_SAMPLE_POLICY,
            "distance2_arithmetic_compatibility": {
                spec.name: (
                    BOUNDED_DISTANCE2_ARITHMETIC_COMPATIBILITY
                    if spec.distance2_arithmetic_compatibility
                    else None
                )
                for spec in specs
            },
            "input_variant_recipe": self.input_variant_recipe,
            "physical_pair_count": self._physical_pair_count,
            "logical_sample_count": self._logical_sample_count,
            "field_contract_digest": field_digests[0],
            "model_nominal_grid_resolution": int(
                first_identity["model_nominal_grid_resolution"]
            ),
            "model_pe_mode": str(first_identity["model_pe_mode"]),
            "dino_projection_grid_resolution": 64,
            "emit_amodal_visibility": bool(
                first_identity["emit_amodal_visibility"]
            ),
            "simulation_relation_index": deepcopy(
                self.simulation_relation_index.identity
            ),
            "corpora": deepcopy(list(self._corpus_identity_rows)),
            "identity_policy": (
                "ordered-child-stat-identities-no-corpus-weighting-v1"
            ),
        }
        self.surface_field_index = _MultiCorpusSLatResumeGuard(self)

    def startup_size_summary(self) -> str:
        """Return one rank-zero training-start summary of corpus sizes."""

        corpus_sizes = ",".join(
            f"{row['name']}:physical={row['physical_pair_count']}:"
            f"logical={row['logical_sample_count']}"
            for row in self._corpus_identity_rows
        )
        return (
            "[COMOB-SLAT-MULTICORPUS] dataset-size "
            f"corpora={len(self._corpus_identity_rows)} "
            f"total_physical={self._physical_pair_count} "
            f"total_logical={self._logical_sample_count} "
            f"per_corpus={corpus_sizes}"
        )

    def __len__(self) -> int:
        return self._logical_sample_count

    def _locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        child_index = bisect_right(self._cumulative_ends, index)
        start = 0 if child_index == 0 else self._cumulative_ends[child_index - 1]
        return child_index, index - start

    def _tag_sample(
        self, sample: Mapping[str, Any], child_index: int
    ) -> dict[str, Any]:
        corpus_name = self.corpus_specs[child_index].name
        result = dict(sample)
        original_pair_key = str(result.get("pair_key", ""))
        original_sample_key = str(result.get("sample_key", ""))
        physical_key = str(result.get("physical_pair_key", ""))
        tagged_pair_key = f"{corpus_name}\x1f{original_pair_key}"
        tagged_sample_key = f"{corpus_name}\x1f{original_sample_key}"
        result["pair_key"] = tagged_pair_key
        result["sample_key"] = tagged_sample_key
        result["physical_pair_key"] = f"{corpus_name}\x1f{physical_key}"
        result["_dataset_name"] = f"{self.dataset_name}/{corpus_name}"
        result["_sha256"] = hashlib.sha256(
            tagged_sample_key.encode("utf-8")
        ).hexdigest()
        return result

    def __getitem__(self, index: int) -> dict[str, Any]:
        child_index, child_offset = self._locate(index)
        return self._tag_sample(
            self.children[child_index][child_offset], child_index
        )

    def debug_sample(self, index: int) -> dict[str, Any]:
        child_index, child_offset = self._locate(index)
        result = dict(self.children[child_index].debug_sample(child_offset))
        result["sample"] = self._tag_sample(result["sample"], child_index)
        result["corpus_name"] = self.corpus_specs[child_index].name
        return result

    def variant_at(self, index: int) -> str:
        child_index, child_offset = self._locate(index)
        return self.children[child_index].variant_at(child_offset)

    def sample_key_at(self, index: int) -> str:
        child_index, child_offset = self._locate(index)
        return (
            f"{self.corpus_specs[child_index].name}\x1f"
            f"{self.children[child_index].sample_key_at(child_offset)}"
        )

    def resume_identity(self) -> dict[str, Any]:
        return deepcopy(self.surface_field_dataset_identity)

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        return ComobTwoStageSLatDataset.collate_fn(
            batch, split_size=split_size
        )

    def close(self) -> None:
        for child in self.children:
            child.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __str__(self) -> str:
        counts = ", ".join(
            f"{spec.name}={child._physical_pair_count}"
            for spec, child in zip(self.corpus_specs, self.children)
        )
        return (
            f"{self.__class__.__name__}(physical={self._physical_pair_count}, "
            f"logical={len(self)}, recipe={self.input_variant_recipe!r}, "
            f"corpora=[{counts}])"
        )


__all__ = [
    "MULTICORPUS_SLAT_RESUME_SCHEMA",
    "ComobMultiCorpusSLatDataset",
]
