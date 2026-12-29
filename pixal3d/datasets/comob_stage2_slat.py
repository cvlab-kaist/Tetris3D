"""Direct CoMoB Shape-SLat loader for the two-stage amodal recipe."""

from __future__ import annotations

from collections import OrderedDict
import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..modules.slat_surface_field import SurfaceFieldSpec
from ..modules.slat_surface_field.bounded_cache import (
    materialize_bounded_surface_field,
)
from ..utils.slat_3dfront_training import (
    project_sparse_coords_original_camera,
)
from ..utils.slat_occluded_amodal_contract import resize_dino_input
from .comob_simulation_relations import (
    ComobSimulationRelationError,
    ComobSimulationRelationIndex,
    PHYSICAL_RELATION_NONE,
    PHYSICAL_RELATION_ONTO,
)
from .comob_stage2_ss import (
    COMOB_INPUT_VARIANT_RECIPES,
    COMOB_STAGE1_COMPLETE_RECIPE,
    COMOB_STAGE2_25_25_50_RECIPE,
    ComobStage2SSDatasetError,
    ComobStage2SparseStructureDataset,
    _read_json,
    _read_regular_payload_without_hash,
)
from .slat_surface_field_bounded_sidecar import (
    BOUNDED_DISTANCE2_ARITHMETIC_COMPATIBILITY,
    BoundedPairLogicalKey,
    load_bounded_pair_from_loaded_scene,
    load_bounded_scene_arrays_for_join,
    scene_directory_name,
)
from .three_d_front_slat_occluded_amodal import (
    ThreeDFrontSLatOccludedAmodalDataset,
)


COMOB_SLAT_DATASET_IDENTITY_SCHEMA = (
    "pixal3d_comob_slat_dataset_identity_v1"
)
COMOB_SLAT_TOKEN_FALLBACK_SCHEMA = "comob-slat-token-fallback-v1"
_SHAPE_LATENT_ARRAYS = ("coords", "feats")
_SCENE_RECEIPT_SCHEMA = "pixal3d_slat_surface_field_scene_receipt_v1"


class ComobSLatDatasetError(RuntimeError):
    """Stable pair error; only bounded token-limit overflow is recoverable."""


def _decode_shape_latent(payload: bytes) -> tuple[np.ndarray, np.ndarray]:
    try:
        import io

        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            if tuple(sorted(archive.files)) != _SHAPE_LATENT_ARRAYS:
                raise ComobSLatDatasetError(
                    "Shape-SLat NPZ must contain coords and feats"
                )
            coords = np.ascontiguousarray(archive["coords"])
            feats = np.ascontiguousarray(archive["feats"])
    except (OSError, ValueError) as exc:
        raise ComobSLatDatasetError("cannot decode Shape-SLat NPZ") from exc
    if (
        coords.dtype != np.int32
        or coords.ndim != 2
        or coords.shape[1] != 3
        or feats.dtype != np.float32
        or feats.shape != (len(coords), 32)
        or len(coords) == 0
        or np.any(coords < 0)
        or np.any(coords >= 64)
        or len(np.unique(coords, axis=0)) != len(coords)
        or not np.isfinite(feats).all()
    ):
        raise ComobSLatDatasetError("Shape-SLat tensor ABI differs")
    return coords, feats


class _ComobSLatResumeGuard:
    """Cheap SquashFS/stat validation used by native checkpoint resume."""

    def __init__(self, dataset: "ComobTwoStageSLatDataset") -> None:
        self.dataset = dataset

    def validate_current_bytes(self, *, include_sidecars: bool) -> None:
        if include_sidecars is not True:
            raise ComobSLatDatasetError(
                "CoMoB SLat resume must include selected sidecars"
            )
        self.dataset._validate_stat_identity()


class ComobTwoStageSLatDataset(Dataset):
    """Load CoMoB Shape-SLat with complete or exact 25/25/50 appearance.

    Stage 1 exposes one complete logical sample per physical pair. Stage 2
    exposes exactly four logical samples: complete, synthetic, natural,
    natural. Synthetic masking, natural visibility, and the fixed amodal crop
    are all produced by :class:`ComobStage2SparseStructureDataset`.
    """

    dataset_name = "comob-two-stage-shape-slat"
    requires_exact_unprefetched_resume = True
    allows_strict_native_resume_after_topology_migration = True

    def __init__(
        self,
        root: str | Path,
        *,
        pair_index_path: str | Path | Sequence[str | Path],
        raw_root_override: str | Path | None = None,
        online_dino_runtime_identity: Mapping[str, object],
        input_variant_recipe: str,
        normalization: Mapping[str, Any],
        surface_field_control: Mapping[str, Any],
        synthetic_occlusion: Mapping[str, Any] | None,
        simulation_relation_index_path: str | Path,
        surface_field_root: str | Path | None = None,
        split: str = "train",
        max_tokens: int = 32_768,
        max_recoverable_token_fallbacks: int = 64,
        max_cached_scenes: int = 8,
        allow_distance2_arithmetic_compatibility: bool = False,
        allow_stale_appearance_size_metadata: bool = True,
        artifact_roots: Mapping[str, str | Path] | None = None,
    ) -> None:
        super().__init__()
        if input_variant_recipe not in COMOB_INPUT_VARIANT_RECIPES:
            raise ValueError("unknown CoMoB SLat input_variant_recipe")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
            or isinstance(max_recoverable_token_fallbacks, bool)
            or not isinstance(max_recoverable_token_fallbacks, int)
            or max_recoverable_token_fallbacks < 0
            or isinstance(max_cached_scenes, bool)
            or not isinstance(max_cached_scenes, int)
            or max_cached_scenes <= 0
        ):
            raise ValueError(
                "max_tokens/max_cached_scenes must be positive and "
                "max_recoverable_token_fallbacks must be non-negative"
            )
        self.root = Path(root).expanduser().resolve(strict=True)
        self.input_variant_recipe = input_variant_recipe
        self._input_variant_cycle = COMOB_INPUT_VARIANT_RECIPES[
            input_variant_recipe
        ]
        stage2 = input_variant_recipe == COMOB_STAGE2_25_25_50_RECIPE
        if stage2 != bool((synthetic_occlusion or {}).get("enabled", False)):
            raise ValueError(
                "synthetic occlusion must be enabled exactly for SLat Stage 2"
            )
        self.image_delegate = ComobStage2SparseStructureDataset(
            self.root,
            pair_index_path=pair_index_path,
            raw_root_override=raw_root_override,
            online_dino_runtime_identity=online_dino_runtime_identity,
            condition_image_mode="partial" if stage2 else "complete",
            split=split,
            augmentation_enabled=False,
            verify_pair_sha256=False,
            synthetic_occlusion=synthetic_occlusion,
            load_ss_latent=False,
            allow_stale_appearance_size_metadata=allow_stale_appearance_size_metadata,
            artifact_roots=artifact_roots,
        )
        self._physical_pair_count = len(self.image_delegate)
        self.max_tokens = int(max_tokens)
        self.max_recoverable_token_fallbacks = int(
            max_recoverable_token_fallbacks
        )
        self.max_cached_scenes = int(max_cached_scenes)
        if not isinstance(allow_distance2_arithmetic_compatibility, bool):
            raise TypeError(
                "allow_distance2_arithmetic_compatibility must be bool"
            )
        self.allow_distance2_arithmetic_compatibility = (
            allow_distance2_arithmetic_compatibility
        )
        self.mean = torch.tensor(
            normalization["mean"], dtype=torch.float32
        ).reshape(1, 32)
        self.std = torch.tensor(
            normalization["std"], dtype=torch.float32
        ).reshape(1, 32)
        if (
            self.mean.shape != (1, 32)
            or self.std.shape != (1, 32)
            or not bool(torch.isfinite(self.mean).all())
            or not bool(torch.isfinite(self.std).all())
            or not bool((self.std > 0).all())
        ):
            raise ValueError("Shape-SLat normalization must be finite 32-D")
        self.surface_field_spec = SurfaceFieldSpec.from_value(
            surface_field_control,
            nominal_grid_resolution=64,
        )
        raw_surface_root = (
            self.root / "slat-surface-field-bounded"
            if surface_field_root is None
            else Path(surface_field_root).expanduser()
        )
        if raw_surface_root.is_symlink():
            raise ComobSLatDatasetError("surface-field root cannot be symlink")
        self.surface_field_root = raw_surface_root.resolve(strict=True)
        if not self.surface_field_root.is_dir():
            raise ComobSLatDatasetError("surface-field root is not a directory")

        relation_path = Path(simulation_relation_index_path).expanduser()
        if not relation_path.is_absolute():
            relation_path = self.root / relation_path
        try:
            self.simulation_relation_index = ComobSimulationRelationIndex(
                relation_path
            )
        except (OSError, ComobSimulationRelationError) as exc:
            raise ComobSLatDatasetError(
                "cannot initialize CoMoB simulation relation index"
            ) from exc

        first_row = self.image_delegate._minimal_row_at(0)
        first_receipt = self._read_scene_receipt(str(first_row["scene_id"]))
        self.surface_query_runtime_digest = str(
            first_receipt["query_runtime_identity_digest"]
        )
        self._surface_root_stat = self._stat_tuple(self.surface_field_root)
        self._scene_cache: OrderedDict[
            str, tuple[dict[str, np.ndarray], dict[str, Any], dict[str, int]]
        ] = OrderedDict()
        self.surface_field_dataset_identity = {
            "schema_version": COMOB_SLAT_DATASET_IDENTITY_SCHEMA,
            "pair_enumeration": self.image_delegate.resume_identity,
            "input_variant_recipe": self.input_variant_recipe,
            "input_variant_cycle": list(self._input_variant_cycle),
            "physical_pair_count": self._physical_pair_count,
            "logical_sample_count": len(self),
            "token_fallback_policy": {
                "schema_version": COMOB_SLAT_TOKEN_FALLBACK_SCHEMA,
                "max_tokens": self.max_tokens,
                "max_recoverable_fallbacks": (
                    self.max_recoverable_token_fallbacks
                ),
                "candidate_order": (
                    "requested-physical-then-forward-modulo-v1"
                ),
                "preserve_requested_variant_occurrence": True,
                "recoverable_condition": "shape-slat-token-count-only",
                "persistent_cache": False,
            },
            "field_contract_digest": self.surface_field_spec.digest_hex,
            "surface_query_runtime_digest": self.surface_query_runtime_digest,
            "model_nominal_grid_resolution": 64,
            "model_pe_mode": "rope",
            "dino_projection_grid_resolution": 64,
            "emit_amodal_visibility": stage2,
            "simulation_relation_index": self.simulation_relation_index.identity,
            "identity_policy": (
                "selected-item-abi-plus-stat-only-root-token-fallback-v2"
            ),
        }
        if self.allow_distance2_arithmetic_compatibility:
            self.surface_field_dataset_identity[
                "distance2_arithmetic_compatibility"
            ] = BOUNDED_DISTANCE2_ARITHMETIC_COMPATIBILITY
        self.surface_field_index = _ComobSLatResumeGuard(self)
        self._last_debug_sample: dict[str, Any] | None = None

    @staticmethod
    def _stat_tuple(path: Path) -> tuple[int, int, int, int]:
        value = path.stat()
        return (
            int(value.st_dev),
            int(value.st_ino),
            int(value.st_size),
            int(value.st_mtime_ns),
        )

    def _validate_stat_identity(self) -> None:
        if self._stat_tuple(self.surface_field_root) != self._surface_root_stat:
            raise ComobSLatDatasetError("surface-field root identity changed")
        for path, expected in zip(
            self.image_delegate._minimal_index_paths,
            self.image_delegate._minimal_index_stat_identities,
        ):
            if self._stat_tuple(path) != tuple(map(int, expected)):
                raise ComobSLatDatasetError("pair-index stat identity changed")
        self.simulation_relation_index._stable()

    def _read_scene_receipt(self, scene_id: str) -> dict[str, Any]:
        directory = self.surface_field_root / scene_directory_name(scene_id)
        payload = _read_regular_payload_without_hash(
            directory / "scene.receipt.json",
            label="CoMoB bounded scene receipt",
        )
        receipt = _read_json(payload, label="CoMoB bounded scene receipt")
        shard = receipt.get("scene_shard")
        if (
            receipt.get("schema_version") != _SCENE_RECEIPT_SCHEMA
            or receipt.get("scene_id") != scene_id
            or not isinstance(shard, Mapping)
            or shard.get("name") != "scene.npz"
            or not isinstance(shard.get("sha256"), str)
            or len(shard["sha256"]) != 64
        ):
            raise ComobSLatDatasetError("bounded scene receipt ABI differs")
        expected_runtime = getattr(
            self, "surface_query_runtime_digest", None
        )
        if expected_runtime is not None and receipt.get(
            "query_runtime_identity_digest"
        ) != expected_runtime:
            raise ComobSLatDatasetError(
                "bounded scene query runtime identity differs"
            )
        return receipt

    def _loaded_scene(
        self, scene_id: str
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, int]]:
        cached = self._scene_cache.pop(scene_id, None)
        if cached is not None:
            self._scene_cache[scene_id] = cached
            return cached
        receipt = self._read_scene_receipt(scene_id)
        scene_path = (
            self.surface_field_root
            / scene_directory_name(scene_id)
            / "scene.npz"
        )
        arrays, metadata = load_bounded_scene_arrays_for_join(
            scene_path=scene_path,
            scene_sha256=receipt["scene_shard"]["sha256"],
        )
        pairs = metadata.get("pairs")
        if not isinstance(pairs, list):
            raise ComobSLatDatasetError("bounded scene lacks pair rows")
        pair_ordinals = {
            str(row.get("pair_key")): ordinal
            for ordinal, row in enumerate(pairs)
            if isinstance(row, Mapping)
        }
        if len(pair_ordinals) != len(pairs):
            raise ComobSLatDatasetError(
                "bounded scene pair keys are missing or duplicated"
            )
        result = (arrays, metadata, pair_ordinals)
        self._scene_cache[scene_id] = result
        while len(self._scene_cache) > self.max_cached_scenes:
            self._scene_cache.popitem(last=False)
        return result

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_scene_cache"] = OrderedDict()
        return state

    def close(self) -> None:
        self.image_delegate.close()
        self.simulation_relation_index.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __len__(self) -> int:
        return self._physical_pair_count * len(self._input_variant_cycle)

    def _logical_sample(self, index: int) -> tuple[int, str, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        physical, occurrence = divmod(index, len(self._input_variant_cycle))
        return physical, self._input_variant_cycle[occurrence], occurrence

    def variant_at(self, index: int) -> str:
        return self._logical_sample(index)[1]

    def sample_key_at(self, index: int) -> str:
        physical, variant, occurrence = self._logical_sample(index)
        row = self.image_delegate._minimal_row_at(physical)
        return f"{row['pair_key']}\x1e{variant}\x1e{occurrence}"

    def resume_identity(self) -> dict[str, Any]:
        return dict(self.surface_field_dataset_identity)

    def _surface_and_interaction(
        self,
        *,
        record: Mapping[str, Any],
        coords: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any]]:
        arrays, metadata, pair_ordinals = self._loaded_scene(
            str(record["scene_id"])
        )
        pair_key = str(record["pair_key"])
        if pair_key not in pair_ordinals:
            raise ComobSLatDatasetError(
                "selected pair is absent from its bounded scene"
            )
        ordinal = pair_ordinals[pair_key]
        row = metadata["pairs"][ordinal]
        logical_key = BoundedPairLogicalKey.from_mapping(row["logical_key"])
        if (
            logical_key.scene_id != record["scene_id"]
            or logical_key.target_id != record["target_id"]
            or logical_key.view_idx != record["view_index"]
            or int(row["row_count"]) != len(coords)
        ):
            raise ComobSLatDatasetError(
                "bounded pair/latent coordinate identity differs"
            )
        cache, _, _ = load_bounded_pair_from_loaded_scene(
            arrays=arrays,
            metadata=metadata,
            pair_ordinal=ordinal,
            expected_logical_key=logical_key,
            expected_pair_key=pair_key,
            expected_query_runtime_identity_digest=(
                self.surface_query_runtime_digest
            ),
            expected_latent_file_identity=row["latent_file_identity"],
            expected_latent_coords_sha256=row["latent_coords_sha256"],
            expected_latent_payload_sha256=row["latent_payload_sha256"],
            expected_target_transform_sha256=row[
                "target_transform_sha256"
            ],
            expected_context_closure_sha256=row["context_closure_sha256"],
            allow_distance2_arithmetic_compatibility=(
                self.allow_distance2_arithmetic_compatibility
            ),
        )
        surface = materialize_bounded_surface_field(
            coords=coords,
            cache=cache,
            spec=self.surface_field_spec,
        )
        context_ids = [
            source_id
            for source_id in cache.source_ids
            if source_id != "__virtual_floor__"
        ]
        try:
            interaction, mapping = self.simulation_relation_index.lookup(
                scene_id=str(record["scene_id"]),
                target_id=str(record["target_id"]),
                context_object_ids=context_ids,
            )
        except ComobSimulationRelationError as exc:
            raise ComobSLatDatasetError(
                "cannot join simulation relation to bounded sources"
            ) from exc
        type_by_source = np.asarray(
            [
                PHYSICAL_RELATION_ONTO
                if source_id == "__virtual_floor__"
                else int(mapping[source_id])
                for source_id in cache.source_ids
            ],
            dtype=np.int64,
        )
        interaction_ids = np.full(
            len(coords), PHYSICAL_RELATION_NONE, dtype=np.int64
        )
        valid_rows = surface[:, 9] == np.float32(1.0)
        for compact_index, target_row in enumerate(cache.row_index):
            row_index = int(target_row)
            if valid_rows[row_index]:
                interaction_ids[row_index] = type_by_source[
                    int(cache.source_indices[compact_index])
                ]
        return surface, np.ascontiguousarray(interaction_ids), {
            "simulation_interaction": interaction,
            "source_ids": list(cache.source_ids),
            "relation_mapping": dict(mapping),
        }

    def _select_token_bounded_pair(
        self, requested_physical: int
    ) -> tuple[
        Mapping[str, Any],
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]:
        """Resolve one pair without caching or dropping a logical sample.

        Only a decoded, ABI-valid Shape-SLat whose token count exceeds the
        configured memory policy is recoverable. All transport, NPZ, SHA,
        coordinate, and feature errors propagate immediately. Candidate order
        depends only on the immutable pair-index order, so DDP ranks and a
        native resume materialize the same replacement for a requested index.
        """

        if not 0 <= requested_physical < self._physical_pair_count:
            raise IndexError(requested_physical)
        attempts = min(
            self._physical_pair_count,
            self.max_recoverable_token_fallbacks + 1,
        )
        rejected: list[dict[str, Any]] = []
        for fallback_ordinal in range(attempts):
            candidate = (
                requested_physical + fallback_ordinal
            ) % self._physical_pair_count
            record = self.image_delegate._record_at(candidate)
            latent_payload, _ = self.image_delegate._minimal_artifact_payload(
                record,
                "shape_latent",
                label="Shape-SLat latent",
            )
            coords, feats = _decode_shape_latent(latent_payload)
            token_count = len(coords)
            if token_count <= self.max_tokens:
                return record, coords, feats, {
                    "schema_version": COMOB_SLAT_TOKEN_FALLBACK_SCHEMA,
                    "requested_physical_index": requested_physical,
                    "materialized_physical_index": candidate,
                    "fallback_ordinal": fallback_ordinal,
                    "max_tokens": self.max_tokens,
                    "materialized_token_count": token_count,
                    "rejected": rejected,
                }
            rejected.append(
                {
                    "physical_index": candidate,
                    "pair_key": str(record["pair_key"]),
                    "token_count": token_count,
                }
            )

        observed = [int(row["token_count"]) for row in rejected]
        raise ComobSLatDatasetError(
            "bounded Shape-SLat token fallback exhausted: "
            f"requested_physical={requested_physical}, attempts={attempts}, "
            f"max_tokens={self.max_tokens}, observed_min={min(observed)}, "
            f"observed_max={max(observed)}"
        )

    def _load_logical(self, index: int, *, include_debug: bool) -> dict[str, Any]:
        physical, requested_variant, occurrence = self._logical_sample(index)
        record, coords, feats, token_fallback = (
            self._select_token_bounded_pair(physical)
        )
        image_sample = self.image_delegate._load_pair(
            record,
            include_debug=True,
            input_variant=requested_variant,
            variant_occurrence=occurrence,
            crop_geometry_mode="amodal",
        )
        debug = image_sample.pop("_comob_stage2_debug")
        camera = self.image_delegate._camera(record)
        view = camera["views"][int(record["view_index"])]
        projection = project_sparse_coords_original_camera(
            coords,
            local_to_world=image_sample["scene_local_to_world"].numpy(),
            cam2world=np.asarray(view["cam2world"], dtype=np.float64),
            intrinsics=np.asarray(view["intrinsics_K"], dtype=np.float64),
            full_to_crop=np.asarray(debug["full_to_crop"], dtype=np.float64),
            grid_resolution=64,
            crop_size=512,
        )
        front = np.ascontiguousarray(
            np.isfinite(projection["camera_depth"])
            & (projection["camera_depth"] > np.float32(0.0)),
            dtype=np.bool_,
        )
        in_crop = np.ascontiguousarray(
            projection["in_crop_mask"].astype(np.bool_),
        )
        surface, interaction_ids, relation_debug = (
            self._surface_and_interaction(record=record, coords=coords)
        )
        crop_rgb = np.ascontiguousarray(debug["crop_rgb8"], dtype=np.uint8)
        ignore = np.ascontiguousarray(
            debug["crop_ignore_support"], dtype=np.bool_
        )
        if crop_rgb.shape != (512, 512, 3) or ignore.shape != (512, 512):
            raise ComobSLatDatasetError("CoMoB fixed crop ABI differs")
        dino_rgb = resize_dino_input(crop_rgb)
        valid_high = np.ascontiguousarray((~ignore).astype(np.float32))
        normalized = (
            torch.from_numpy(feats.copy()).float() - self.mean
        ) / self.std
        actual_variant = str(image_sample["amodal_input_variant"])
        binary_variant = "complete" if actual_variant == "complete" else "partial"
        sample_key = (
            f"{record['pair_key']}\x1e{actual_variant}\x1e{occurrence}"
        )
        sample = {
            "coords": torch.from_numpy(coords.copy()).to(torch.int32),
            "feats": normalized.contiguous(),
            "surface_field_coords": torch.from_numpy(coords.copy()).to(
                torch.int32
            ),
            "surface_field_features": torch.from_numpy(surface.copy()).float(),
            "interaction_type_ids": torch.from_numpy(
                interaction_ids.copy()
            ).to(torch.int64),
            "projection_coords": torch.from_numpy(coords.copy()).to(
                torch.int32
            ),
            "projection_queries": torch.from_numpy(
                projection["feature_queries_ndc"].copy()
            ).float(),
            "projection_front_mask": torch.from_numpy(front.copy()),
            "projection_in_crop_mask": torch.from_numpy(in_crop.copy()),
            "cond": {
                "image_512": torch.from_numpy(crop_rgb.copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0),
                "image_1024": torch.from_numpy(dino_rgb.copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0),
                "valid_high": torch.from_numpy(valid_high.copy()).float(),
            },
            "stage_runtime_grid_resolution": torch.tensor(
                64, dtype=torch.int32
            ),
            "surface_field_contract_digest": self.surface_field_spec.digest_hex,
            "pair_key": sample_key,
            "physical_pair_key": record["pair_key"],
            "sample_key": sample_key,
            "variant": binary_variant,
            "amodal_input_variant": actual_variant,
            "variant_occurrence": torch.tensor(
                occurrence, dtype=torch.int32
            ),
            "visible_fraction": torch.tensor(
                float(debug["physical_target_visible"].sum())
                / float(max(1, debug["amodal_mask"].sum())),
                dtype=torch.float32,
            ),
            "surface_field_logical_key": json.dumps(
                {
                    "scene_id": record["scene_id"],
                    "target_id": record["target_id"],
                    "view_idx": record["view_index"],
                },
                sort_keys=True,
                separators=(",", ":"),
            ),
            "view_idx": torch.tensor(record["view_index"], dtype=torch.int32),
            "_dataset_name": self.dataset_name,
            "_sha256": hashlib.sha256(sample_key.encode("utf-8")).hexdigest(),
        }
        if include_debug:
            self._last_debug_sample = {
                "record": dict(record),
                "requested_variant": requested_variant,
                "actual_variant": actual_variant,
                "image": debug,
                "projection": projection,
                "surface_field_features": surface,
                "interaction_type_ids": interaction_ids,
                "relation": relation_debug,
                "token_fallback": token_fallback,
                "model_sample": sample,
            }
        return sample

    def __getitem__(self, index: int) -> dict[str, Any]:
        try:
            return self._load_logical(int(index), include_debug=False)
        except Exception as exc:
            if isinstance(exc, ComobSLatDatasetError) and str(exc).startswith(
                "index="
            ):
                raise
            raise ComobSLatDatasetError(f"index={index}: {exc}") from exc

    def debug_sample(self, index: int) -> dict[str, Any]:
        sample = self._load_logical(index, include_debug=True)
        assert self._last_debug_sample is not None
        return {"sample": sample, "debug": self._last_debug_sample}

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        return ThreeDFrontSLatOccludedAmodalDataset.collate_fn(
            batch, split_size=split_size
        )

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}(physical={self._physical_pair_count}, "
            f"logical={len(self)}, recipe={self.input_variant_recipe!r})"
        )


__all__ = [
    "COMOB_SLAT_DATASET_IDENTITY_SCHEMA",
    "COMOB_SLAT_TOKEN_FALLBACK_SCHEMA",
    "ComobSLatDatasetError",
    "ComobTwoStageSLatDataset",
]
