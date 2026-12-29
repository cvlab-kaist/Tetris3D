"""Pure-stdlib launch verifier for active occluded-amodal Shape-SLat."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
from typing import Any, Mapping, Sequence


COMPONENT_SCHEMA = "pixal3d_slat_occluded_amodal_component_runtime_v1"
FINAL_RUNTIME_SCHEMA = "pixal3d_slat_occluded_amodal_final_runtime_v1"
LAUNCH_BINDING_SCHEMA = "pixal3d_slat_occluded_amodal_launch_binding_v1"
JOIN_ROOT_SCHEMA = "pixal3d_slat_occluded_amodal_join_receipt_v1"
TOPOLOGY_SCHEMA = "pixal3d_slat_occlusion_semantic_topology_v2"
CONFIG_IDENTITY_KEY = "_slat_occluded_amodal_identity"
EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256 = (
    "a0b5d75e2e1a91967ed6ecb8934836ab32c119feed46d34fa976d40ca509ea1e"
)
EXPECTED_BEHAVIOR_SHA256 = (
    "6d8724a1d2060c26d3ededc578ce3261fc9d6e6374ea72d413676bf69cf915f4"
)
EXPECTED_FREEZE_SHA256 = (
    "a4e236a22ee674991c33e9a6dff03d632b3a525925619f28bcfa485d8317a228"
)
EXPECTED_UPSTREAM_EXPECTATION_FILE_SHA256 = (
    "4998847cf652e1903ed7877ae377231767b8a9dc6b583d622e85e6825ebc6206"
)
EXPECTED_UPSTREAM_EXPECTATION_IDENTITY_SHA256 = (
    "e2c43e21e498a2f9a415e4aec686140d1a040ad61ed138196986e0b1f28a9ded"
)
EXPECTED_RELEASED_CONFIG_SHA256 = (
    "f47fca56311959a643e8cfd2750229a2c53cbab0027406d8426cd564ce4fb5bc"
)
EXPECTED_RELEASED_RAW_SHA256 = (
    "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1"
)


ACTIVE_SOURCE_RELATIVE_PATHS = (
    "data_toolkit/object_level_scene_preprocessing/__init__.py",
    "data_toolkit/object_level_scene_preprocessing/containment.py",
    "data_toolkit/object_level_scene_preprocessing/context_surface.py",
    "data_toolkit/object_level_scene_preprocessing/contracts.py",
    "data_toolkit/object_level_scene_preprocessing/depth_evidence.py",
    "data_toolkit/object_level_scene_preprocessing/layout.py",
    "data_toolkit/object_level_scene_preprocessing/pipeline.py",
    "data_toolkit/object_level_scene_preprocessing/providers.py",
    "data_toolkit/occluded_amodal_training/__init__.py",
    "data_toolkit/occluded_amodal_training/geometry.py",
    "data_toolkit/occluded_amodal_training/index.py",
    "data_toolkit/occluded_amodal_training/materialize.py",
    "data_toolkit/occluded_amodal_training/preflight.py",
    "data_toolkit/occluded_amodal_training/publication.py",
    "data_toolkit/occluded_amodal_training/source_identity.py",
    "data_toolkit/scene_object_training_pairs/__init__.py",
    "data_toolkit/scene_object_training_pairs/bulk_preprocess.py",
    "data_toolkit/scene_object_training_pairs/context_sampling.py",
    "data_toolkit/scene_object_training_pairs/dino_dual_sidecar.py",
    "data_toolkit/scene_object_training_pairs/dino_sidecar.py",
    "data_toolkit/scene_object_training_pairs/mesh_sidecar.py",
    "data_toolkit/scene_object_training_pairs/pipeline.py",
    "data_toolkit/scene_object_training_pairs/ss_latent_sidecar.py",
    "data_toolkit/scene_object_training_pairs/ss_voxel_sidecar.py",
    "data_toolkit/scene_object_training_pairs/three_d_front.py",
    "data_toolkit/scene_object_training_pairs/training_index.py",
    "data_toolkit/scene_object_training_pairs/visualization.py",
    "pixal3d/__init__.py",
    "pixal3d/datasets/__init__.py",
    "pixal3d/datasets/fixed_grid_complete_partial.py",
    "pixal3d/datasets/fixed_grid_occluded_amodal.py",
    "pixal3d/datasets/slat_surface_field_bounded_sidecar.py",
    "pixal3d/datasets/three_d_front_slat_occluded_amodal.py",
    "pixal3d/inference/__init__.py",
    "pixal3d/inference/atomic_io.py",
    "pixal3d/inference/dino_features.py",
    "pixal3d/models/__init__.py",
    "pixal3d/models/structured_latent_flow.py",
    "pixal3d/modules/conditionwise_cfg.py",
    "pixal3d/modules/slat_occluded_amodal/__init__.py",
    "pixal3d/modules/slat_occluded_amodal/checkpoint.py",
    "pixal3d/modules/slat_surface_field/__init__.py",
    "pixal3d/modules/slat_surface_field/bounded_cache.py",
    "pixal3d/modules/slat_surface_field/bounded_runtime_identity.py",
    "pixal3d/modules/slat_surface_field/checkpoint.py",
    "pixal3d/modules/slat_surface_field/condition.py",
    "pixal3d/modules/slat_surface_field/contract.py",
    "pixal3d/modules/sparse/__init__.py",
    "pixal3d/modules/sparse/attention/__init__.py",
    "pixal3d/modules/sparse/attention/modules.py",
    "pixal3d/modules/sparse/attention/surface_field_attention.py",
    "pixal3d/modules/sparse/basic.py",
    "pixal3d/modules/sparse/transformer/__init__.py",
    "pixal3d/modules/sparse/transformer/blocks.py",
    "pixal3d/modules/sparse/transformer/modulated.py",
    "pixal3d/modules/spatial_control/state_validation.py",
    "pixal3d/modules/spatial_control/__init__.py",
    "pixal3d/trainers/__init__.py",
    "pixal3d/trainers/basic.py",
    "pixal3d/trainers/flow_matching/flow_matching.py",
    "pixal3d/trainers/flow_matching/mixins/classifier_free_guidance.py",
    "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/slat_local_dino_naf_sparse.py",
    "pixal3d/trainers/flow_matching/mixins/slat_occluded_amodal.py",
    "pixal3d/trainers/flow_matching/mixins/slat_occluded_amodal_dino_naf.py",
    "pixal3d/trainers/flow_matching/mixins/slat_surface_field.py",
    "pixal3d/trainers/flow_matching/sparse_flow_matching.py",
    "pixal3d/utils/data_utils.py",
    "pixal3d/utils/__init__.py",
    "pixal3d/utils/slat_3dfront_training.py",
    "pixal3d/utils/slat_occluded_amodal_contract.py",
    "pixal3d/utils/slat_occluded_amodal_execution.py",
    "pixal3d/utils/slat_occluded_amodal_join.py",
    "pixal3d/utils/slat_occluded_amodal_runtime.py",
    "pixal3d/utils/slat_occluded_amodal_sampler.py",
    "pixal3d/utils/slat_occluded_amodal_stdlib.py",
    "pixal3d/utils/storage_guard.py",
    "pixal3d/datasets/adaptive_scene_conditioning.py",
    "pixal3d/datasets/comob_spatial_control.py",
    "pixal3d/datasets/components.py",
    "pixal3d/datasets/flexi_dual_grid.py",
    "pixal3d/datasets/objaverse_scene_roi.py",
    "pixal3d/datasets/occluded_amodal_spatial_control.py",
    "pixal3d/datasets/scene_object_sidecar.py",
    "pixal3d/datasets/slat_surface_field_sidecar.py",
    "pixal3d/datasets/sparse_structure_latent.py",
    "pixal3d/datasets/sparse_voxel_pbr.py",
    "pixal3d/datasets/structured_latent.py",
    "pixal3d/datasets/structured_latent_shape.py",
    "pixal3d/datasets/structured_latent_svpbr.py",
    "pixal3d/inference/checkpoint.py",
    "pixal3d/inference/contracts.py",
    "pixal3d/inference/fixed_grid_complete_partial.py",
    "pixal3d/inference/generation.py",
    "pixal3d/inference/occluded_amodal.py",
    "pixal3d/inference/preprocessing.py",
    "pixal3d/inference/runtime_identity.py",
    "pixal3d/inference/scene_placement.py",
    "pixal3d/models/sc_vaes/fdg_vae.py",
    "pixal3d/models/sc_vaes/sparse_unet_vae.py",
    "pixal3d/models/sparse_elastic_mixin.py",
    "pixal3d/models/sparse_structure_flow.py",
    "pixal3d/models/sparse_structure_vae.py",
    "pixal3d/modules/attention/__init__.py",
    "pixal3d/modules/attention/config.py",
    "pixal3d/modules/attention/full_attn.py",
    "pixal3d/modules/attention/modules.py",
    "pixal3d/modules/attention/proj_attention.py",
    "pixal3d/modules/attention/rope.py",
    "pixal3d/modules/attention/spatial_control_proj_attention.py",
    "pixal3d/modules/image_feature_extractor.py",
    "pixal3d/modules/norm.py",
    "pixal3d/modules/slat_surface_field/runtime_identity.py",
    "pixal3d/modules/sparse/attention/full_attn.py",
    "pixal3d/modules/sparse/attention/proj_attention.py",
    "pixal3d/modules/sparse/attention/rope.py",
    "pixal3d/modules/sparse/attention/windowed_attn.py",
    "pixal3d/modules/sparse/config.py",
    "pixal3d/modules/sparse/conv/__init__.py",
    "pixal3d/modules/sparse/conv/config.py",
    "pixal3d/modules/sparse/conv/conv.py",
    "pixal3d/modules/sparse/linear.py",
    "pixal3d/modules/sparse/nonlinearity.py",
    "pixal3d/modules/sparse/norm.py",
    "pixal3d/modules/sparse/spatial/__init__.py",
    "pixal3d/modules/sparse/spatial/basic.py",
    "pixal3d/modules/sparse/spatial/spatial2channel.py",
    "pixal3d/modules/spatial.py",
    "pixal3d/modules/spatial_control/adaptive_scene_geometry.py",
    "pixal3d/modules/spatial_control/condition_builder.py",
    "pixal3d/modules/spatial_control/config.py",
    "pixal3d/modules/spatial_control/depth_aware_field.py",
    "pixal3d/modules/spatial_control/feature_codec.py",
    "pixal3d/modules/spatial_control/projection_geometry.py",
    "pixal3d/modules/spatial_control/scene_roi_geometry.py",
    "pixal3d/modules/spatial_control/visible_clamped_scene_cube.py",
    "pixal3d/modules/transformer/__init__.py",
    "pixal3d/modules/transformer/blocks.py",
    "pixal3d/modules/transformer/modulated.py",
    "pixal3d/modules/utils.py",
    "pixal3d/pipelines/__init__.py",
    "pixal3d/pipelines/adaptive_scene_conditioning.py",
    "pixal3d/pipelines/base.py",
    "pixal3d/pipelines/pixal3d_image_to_3d.py",
    "pixal3d/pipelines/rembg/BiRefNet.py",
    "pixal3d/pipelines/rembg/__init__.py",
    "pixal3d/pipelines/samplers/__init__.py",
    "pixal3d/pipelines/samplers/base.py",
    "pixal3d/pipelines/samplers/classifier_free_guidance_mixin.py",
    "pixal3d/pipelines/samplers/flow_euler.py",
    "pixal3d/pipelines/samplers/guidance_interval_mixin.py",
    "pixal3d/pipelines/scene_spatial_control_adapter.py",
    "pixal3d/pipelines/trellis2_image_to_3d.py",
    "pixal3d/pipelines/trellis2_texturing.py",
    "pixal3d/renderers/__init__.py",
    "pixal3d/renderers/mesh_renderer.py",
    "pixal3d/renderers/pbr_mesh_renderer.py",
    "pixal3d/renderers/voxel_renderer.py",
    "pixal3d/representations/__init__.py",
    "pixal3d/representations/mesh/__init__.py",
    "pixal3d/representations/mesh/base.py",
    "pixal3d/representations/voxel/__init__.py",
    "pixal3d/representations/voxel/voxel_model.py",
    "pixal3d/trainers/flow_matching/mixins/adaptive_scene_image_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/cached_dual_dino_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/image_conditioned.py",
    "pixal3d/trainers/flow_matching/mixins/occluded_amodal_local_dino.py",
    "pixal3d/trainers/flow_matching/mixins/scene_roi_image_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/slat_3dfront_surface_field.py",
    "pixal3d/trainers/flow_matching/mixins/spatial_control.py",
    "pixal3d/trainers/flow_matching/mixins/text_conditioned.py",
    "pixal3d/trainers/utils.py",
    "pixal3d/trainers/vae/pbr_vae.py",
    "pixal3d/trainers/vae/shape_vae.py",
    "pixal3d/trainers/vae/sparse_structure_vae.py",
    "pixal3d/utils/adaptive_scene_conditioning_contract.py",
    "pixal3d/utils/adaptive_scene_preprocessing.py",
    "pixal3d/utils/camera_aligned_scene_conditioning_contract.py",
    "pixal3d/utils/comob_spatial_control_contract.py",
    "pixal3d/utils/dist_utils.py",
    "pixal3d/utils/elastic_utils.py",
    "pixal3d/utils/fixed_grid_complete_partial.py",
    "pixal3d/utils/fixed_grid_complete_partial_provenance.py",
    "pixal3d/utils/fixed_grid_occluded_amodal.py",
    "pixal3d/utils/fixed_grid_training_provenance.py",
    "pixal3d/utils/general_utils.py",
    "pixal3d/utils/grad_clip_utils.py",
    "pixal3d/utils/loss_utils.py",
    "pixal3d/utils/occluded_amodal_conditioning.py",
    "pixal3d/utils/occluded_amodal_geometry.py",
    "pixal3d/utils/occluded_amodal_training_provenance.py",
    "pixal3d/utils/preoccupied_surface.py",
    "pixal3d/utils/random_utils.py",
    "pixal3d/utils/render_utils.py",
    "pixal3d/utils/safetensors_compat.py",
    "pixal3d/utils/scene_roi_image_preprocessing.py",
    "pixal3d/utils/scene_roi_provenance.py",
    "pixal3d/utils/slat_surface_field_geometry.py",
    "pixal3d/utils/slat_training_validation.py",
    "pixal3d/utils/spatial_control_debug.py",
    "pixal3d/utils/visible_clamped_scene_conditioning_contract.py",
    "scripts/build_slat_occluded_amodal_join.py",
    "scripts/export_slat_occluded_amodal_actual_debug.py",
    "scripts/materialize_slat_occluded_amodal_training.py",
    "scripts/smoke_slat_occluded_amodal_gpu0.py",
    "scripts/verify_slat_occluded_amodal_launch.py",
    "scripts/custom/train_3dfront_slat_occluded_amodal_gpu4567.sh",
    "train.py",
)


class StandaloneLaunchError(RuntimeError):
    """Fail-closed pre-import launch error."""


def _module_name_for_relative_path(relative_path: str) -> tuple[str, bool]:
    """Map one repository Python path to its import name and package flag."""

    relative = PurePosixPath(relative_path)
    if relative.suffix != ".py":
        raise StandaloneLaunchError(
            f"active source is not Python: {relative_path}"
        )
    parts = list(relative.with_suffix("").parts)
    is_package = bool(parts and parts[-1] == "__init__")
    if is_package:
        parts.pop()
    return ".".join(parts), is_package


def _local_module_paths(repository_root: Path) -> dict[str, str]:
    """Return all importable repository-local modules without importing them."""

    result: dict[str, str] = {}
    for top_level in ("pixal3d", "data_toolkit"):
        root = repository_root / top_level
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            if path.is_symlink() or not path.is_file():
                raise StandaloneLaunchError(
                    f"repository-local module is not a regular file: {path}"
                )
            relative = path.relative_to(repository_root).as_posix()
            module, _ = _module_name_for_relative_path(relative)
            if module in result and result[module] != relative:
                raise StandaloneLaunchError(
                    f"repository-local module collision: {module}"
                )
            result[module] = relative
    train_path = repository_root / "train.py"
    if train_path.is_file() and not train_path.is_symlink():
        result["train"] = "train.py"
    for path in repository_root.glob("*.py"):
        if path.is_file() and not path.is_symlink():
            result.setdefault(path.stem, path.name)
    return result


def discover_repository_local_import_closure(
    repository_root: str | Path,
    seed_paths: Sequence[str] = ACTIVE_SOURCE_RELATIVE_PATHS,
) -> tuple[str, ...]:
    """Conservatively trace static local imports from the sealed source seeds."""

    repository = Path(repository_root).resolve(strict=True)
    module_paths = _local_module_paths(repository)
    path_to_module = {path: module for module, path in module_paths.items()}
    queue = list(dict.fromkeys(str(path) for path in seed_paths))
    discovered: set[str] = set()

    def enqueue_module(module: str) -> None:
        parts = module.split(".") if module else []
        for count in range(1, len(parts) + 1):
            prefix = ".".join(parts[:count])
            relative = module_paths.get(prefix)
            if relative is not None and relative not in discovered:
                queue.append(relative)

    while queue:
        relative = queue.pop(0)
        if relative in discovered:
            continue
        path = repository.joinpath(*PurePosixPath(relative).parts)
        if path.is_symlink() or not path.is_file():
            raise StandaloneLaunchError(
                f"active source seed is not a regular file: {relative}"
            )
        discovered.add(relative)
        if path.suffix != ".py":
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as exc:
            raise StandaloneLaunchError(
                f"cannot parse active source imports: {relative}"
            ) from exc
        current_module = path_to_module.get(relative)
        if current_module is None:
            current_module, is_package = _module_name_for_relative_path(relative)
        else:
            _, is_package = _module_name_for_relative_path(relative)
        current_parts = current_module.split(".") if current_module else []
        package_parts = current_parts if is_package else current_parts[:-1]

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    enqueue_module(alias.name)
                continue
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                remove = node.level - 1
                if remove > len(package_parts):
                    raise StandaloneLaunchError(
                        f"invalid relative import in active source: {relative}"
                    )
                base_parts = package_parts[: len(package_parts) - remove]
                if node.module:
                    base_parts.extend(node.module.split("."))
                base = ".".join(base_parts)
            else:
                base = node.module or ""
            if base:
                enqueue_module(base)
            for alias in node.names:
                if alias.name != "*":
                    child = f"{base}.{alias.name}" if base else alias.name
                    enqueue_module(child)
    return tuple(sorted(discovered, key=lambda value: value.encode("utf-8")))


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise StandaloneLaunchError("value is not canonical JSON") from exc


def require_sha256(value: Any, *, label: str) -> str:
    text = str(value)
    if len(text) != 64:
        raise StandaloneLaunchError(f"{label} is not SHA-256")
    try:
        bytes.fromhex(text)
    except ValueError as exc:
        raise StandaloneLaunchError(f"{label} is not SHA-256") from exc
    return text


def stable_identity(path: str | Path) -> dict[str, Any]:
    """Hash bytes from one O_NOFOLLOW descriptor and bind the path inode."""

    source = Path(path)
    try:
        path_before = os.lstat(source)
    except OSError as exc:
        raise StandaloneLaunchError(f"cannot stat artifact: {source}") from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise StandaloneLaunchError(f"artifact is not a regular file: {source}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(
        os, "O_CLOEXEC", 0
    )
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise StandaloneLaunchError(f"cannot open artifact: {source}") from exc
    digest = hashlib.sha256()
    try:
        descriptor_before = os.fstat(descriptor)
        while True:
            chunk = os.read(descriptor, 8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        descriptor_after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        path_after = os.lstat(source)
    except OSError as exc:
        raise StandaloneLaunchError(
            f"artifact disappeared while hashing: {source}"
        ) from exc

    def inode(value: os.stat_result) -> tuple[int, int, int, int]:
        return (
            int(value.st_dev),
            int(value.st_ino),
            int(value.st_size),
            int(value.st_mtime_ns),
        )

    expected = inode(descriptor_before)
    if (
        inode(path_before) != expected
        or inode(descriptor_after) != expected
        or inode(path_after) != expected
    ):
        raise StandaloneLaunchError(f"artifact changed while hashing: {source}")
    return {
        "path": str(source.resolve(strict=True)),
        "size_bytes": int(descriptor_before.st_size),
        "sha256": digest.hexdigest(),
        "st_dev": int(descriptor_before.st_dev),
    }


def stable_payload(path: str | Path) -> tuple[bytes, dict[str, Any]]:
    """Read small JSON bytes and bind them to the same descriptor identity."""
    source = Path(path)
    try:
        path_before = os.lstat(source)
    except OSError as exc:
        raise StandaloneLaunchError(f"cannot stat artifact: {source}") from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise StandaloneLaunchError(f"artifact is not a regular file: {source}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(
        os, "O_CLOEXEC", 0
    )
    try:
        descriptor = os.open(source, flags)
    except OSError as exc:
        raise StandaloneLaunchError(f"cannot open artifact: {source}") from exc
    chunks: list[bytes] = []
    try:
        before = os.fstat(descriptor)
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    try:
        path_after = os.lstat(source)
    except OSError as exc:
        raise StandaloneLaunchError(
            f"artifact disappeared while reading: {source}"
        ) from exc
    payload = b"".join(chunks)
    inode = lambda value: (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
    )
    if (
        inode(path_before) != inode(before)
        or inode(before) != inode(after)
        or inode(after) != inode(path_after)
        or len(payload) != int(before.st_size)
    ):
        raise StandaloneLaunchError(f"artifact changed while reading: {source}")
    identity = {
        "path": str(source.resolve(strict=True)),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "st_dev": int(before.st_dev),
    }
    return payload, identity


def validate_identity(value: Mapping[str, Any], *, label: str) -> Path:
    expected = {"path", "size_bytes", "sha256", "st_dev"}
    if not isinstance(value, Mapping) or set(value) != expected:
        raise StandaloneLaunchError(f"{label} identity schema differs")
    actual = stable_identity(value["path"])
    if actual != dict(value):
        raise StandaloneLaunchError(f"{label} bytes/inode differ")
    return Path(actual["path"])


def read_canonical_identity(
    path: str | Path,
    *,
    schema: str,
    expected_file_sha256: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload, identity = stable_payload(path)
    if expected_file_sha256 is not None and identity["sha256"] != require_sha256(
        expected_file_sha256, label=f"{schema} file"
    ):
        raise StandaloneLaunchError(f"{schema} file SHA-256 differs")
    try:
        value = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise StandaloneLaunchError(f"cannot parse {schema}") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != schema
        or canonical_json_bytes(value) != payload
    ):
        raise StandaloneLaunchError(f"{schema} canonical schema differs")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest():
        raise StandaloneLaunchError(f"{schema} semantic identity differs")
    return value, identity


def _validate_component(
    path: Path,
    expected_sha256: str,
    *,
    expected_repository_root: Path,
) -> dict[str, Any]:
    value, _ = read_canonical_identity(
        path, schema=COMPONENT_SCHEMA, expected_file_sha256=expected_sha256
    )
    expected_fields = {
        "schema_version",
        "canonical_encoding",
        "active_behavior_contract",
        "planning_freeze_receipt",
        "upstream_condition_expectation",
        "released",
        "repository_root",
        "active_source_closure",
        "network_policy",
        "identity_sha256",
    }
    if (
        set(value) != expected_fields
        or value.get("canonical_encoding")
        != "utf8-sort-keys-compact-one-terminal-lf-v1"
        or value.get("network_policy")
        != "local-files-only; no torch.hub or network access"
    ):
        raise StandaloneLaunchError("component field inventory differs")
    rows = value["active_source_closure"]
    if not isinstance(rows, list) or [
        row.get("relative_path") for row in rows
    ] != list(ACTIVE_SOURCE_RELATIVE_PATHS):
        raise StandaloneLaunchError("active source closure inventory differs")
    repository = Path(value["repository_root"]).resolve(strict=True)
    if repository != expected_repository_root.resolve(strict=True):
        raise StandaloneLaunchError(
            "component repository root differs from launch repository"
        )
    traced = set(discover_repository_local_import_closure(repository))
    declared = set(ACTIVE_SOURCE_RELATIVE_PATHS)
    missing = sorted(traced - declared, key=lambda item: item.encode("utf-8"))
    if missing:
        raise StandaloneLaunchError(
            "active source closure omits repository-local imports: "
            + ", ".join(missing)
        )
    for row in rows:
        if set(row) != {
            "relative_path", "path", "size_bytes", "sha256", "st_dev"
        }:
            raise StandaloneLaunchError("active source row schema differs")
        relative = PurePosixPath(row["relative_path"])
        expected_path = repository.joinpath(*relative.parts).resolve(strict=True)
        identity = {key: row[key] for key in ("path", "size_bytes", "sha256", "st_dev")}
        if Path(identity["path"]) != expected_path:
            raise StandaloneLaunchError("active source path differs")
        validate_identity(identity, label=f"active source {relative}")
    frozen_component_digests = {
        "active_behavior_contract": EXPECTED_BEHAVIOR_SHA256,
        "planning_freeze_receipt": EXPECTED_FREEZE_SHA256,
    }
    for label, expected_digest in frozen_component_digests.items():
        validate_identity(value[label], label=label)
        if value[label]["sha256"] != expected_digest:
            raise StandaloneLaunchError(f"frozen component differs: {label}")
    upstream = dict(value["upstream_condition_expectation"])
    upstream_semantic = upstream.pop("identity_sha256", None)
    validate_identity(upstream, label="upstream conditioner expectation")
    if (
        upstream["sha256"] != EXPECTED_UPSTREAM_EXPECTATION_FILE_SHA256
        or upstream_semantic
        != EXPECTED_UPSTREAM_EXPECTATION_IDENTITY_SHA256
    ):
        raise StandaloneLaunchError("frozen upstream conditioner differs")
    upstream_payload, _ = stable_payload(upstream["path"])
    try:
        upstream_value = json.loads(upstream_payload.decode("utf-8"))
    except Exception as exc:
        raise StandaloneLaunchError(
            "cannot parse upstream conditioner expectation"
        ) from exc
    if upstream_value.get("identity_sha256") != upstream_semantic:
        raise StandaloneLaunchError(
            "upstream conditioner semantic identity differs"
        )
    if set(value["released"]) != {"config", "raw_checkpoint"}:
        raise StandaloneLaunchError("released artifact inventory differs")
    released_digests = {
        "config": EXPECTED_RELEASED_CONFIG_SHA256,
        "raw_checkpoint": EXPECTED_RELEASED_RAW_SHA256,
    }
    for label, reference in value["released"].items():
        validate_identity(reference, label=f"released {label}")
        if reference["sha256"] != released_digests[label]:
            raise StandaloneLaunchError(f"frozen released {label} differs")
    return value


def _validate_join_manifest(
    path: Path, *, expected_file_sha256: str, expected_identity_sha256: str
) -> dict[str, Any]:
    value, identity = read_canonical_identity(
        path, schema=JOIN_ROOT_SCHEMA, expected_file_sha256=expected_file_sha256
    )
    expected_fields = {
        "schema_version",
        "status",
        "canonical_encoding",
        "row_schema_version",
        "rows_file",
        "row_count",
        "ordered_row_sha256",
        "ordered_pair_key_lf_sha256",
        "counts",
        "source_roots",
        "source_artifacts",
        "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256",
        "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256",
        "publication_protocol",
        "identity_sha256",
    }
    if (
        set(value) != expected_fields
        or value.get("status") != "complete"
        or value.get("identity_sha256")
        != require_sha256(expected_identity_sha256, label="join identity")
        or identity["sha256"] != expected_file_sha256
    ):
        raise StandaloneLaunchError("completed join root differs")

    if (
        value.get("canonical_encoding")
        != "utf8-sort_keys-compact-one-terminal-lf-v1"
        or value.get("row_schema_version")
        != "pixal3d_slat_occluded_amodal_join_row_v1"
        or int(value.get("row_count", -1)) != 120_624
        or value.get("ordered_pair_key_lf_sha256")
        != "cee8a1f1b156bb6d7514aab98b4981ab50fa642a0c999485bd0c14ad40924cda"
        or value.get("publication_protocol")
        != "same-fs-fsync-root-last-renameat2-noreplace-parent-fsync-v1"
    ):
        raise StandaloneLaunchError("completed join frozen literals differ")
    rows = value.get("rows_file")
    if not isinstance(rows, Mapping) or set(rows) != {
        "relative_path",
        "size_bytes",
        "sha256",
    }:
        raise StandaloneLaunchError("completed join rows-file schema differs")
    relative = PurePosixPath(str(rows["relative_path"]))
    if (
        relative.as_posix() != rows["relative_path"]
        or relative.is_absolute()
        or any(part in {"", ".", ".."} for part in relative.parts)
        or int(rows["size_bytes"]) <= 0
        or require_sha256(rows["sha256"], label="join rows")
        != value["ordered_row_sha256"]
    ):
        raise StandaloneLaunchError("completed join rows-file identity differs")
    rows_path = path.parent.joinpath(*relative.parts).resolve(strict=True)
    rows_identity = stable_identity(rows_path)
    if (
        rows_identity["size_bytes"] != int(rows["size_bytes"])
        or rows_identity["sha256"] != rows["sha256"]
    ):
        raise StandaloneLaunchError("completed join rows bytes differ")

    counts = value.get("counts")
    if not isinstance(counts, Mapping) or dict(counts) != {
        "pairs": 120_624,
        "scenes": 6_667,
        "scene_objects": 35_123,
        "scene_views": 42_879,
    }:
        raise StandaloneLaunchError("completed join aggregate counts differ")
    roots = value.get("source_roots")
    if not isinstance(roots, Mapping) or set(roots) != {
        "raw",
        "geometry",
        "latent",
        "surface",
    }:
        raise StandaloneLaunchError("completed join source-root inventory differs")
    for label, root in roots.items():
        root_path = Path(root)
        if not root_path.is_absolute() or not root_path.resolve(strict=True).is_dir():
            raise StandaloneLaunchError(
                f"completed join source root differs: {label}"
            )

    artifacts = value.get("source_artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != {
        "eligibility",
        "latent_snapshot",
        "surface",
        "geometry",
    }:
        raise StandaloneLaunchError(
            "completed join source-artifact inventory differs"
        )
    frozen_source_digests = {
        "eligibility": (
            "88f0e3758e3f8c8044d1e62d72f5efbb7eee9a1840ad1e4e0f367a8fc6447471"
        ),
        "latent_snapshot": (
            "b3c04420d3b533ad5b637a068af19db874d1be9ced96ec3978e5483ce76c2a05"
        ),
        "surface": (
            "3bf5023c190f62d4d32e4a4d24e695bc551525eec7d0abc48e02a276fa44a7b0"
        ),
        "geometry": (
            "3539162a5f868cdb6a0c50448f004d73c2b5be756431669905047dbde8715c1e"
        ),
    }
    for label, reference in artifacts.items():
        if reference.get("sha256") != frozen_source_digests[label]:
            raise StandaloneLaunchError(
                f"completed join frozen source differs: {label}"
            )
        validate_identity(reference, label=f"completed join source {label}")
    for label in (
        "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256",
        "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256",
    ):
        require_sha256(value[label], label=f"completed join {label}")
    return value


def _validate_topology(path: Path, expected_sha256: str) -> dict[str, Any]:
    payload, identity = stable_payload(path)
    if identity["sha256"] != require_sha256(expected_sha256, label="topology"):
        raise StandaloneLaunchError("semantic topology file SHA-256 differs")
    try:
        value = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise StandaloneLaunchError("cannot parse semantic topology") from exc
    pretty = (
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    expected_fields = {
        "canonical_encoding",
        "counts",
        "dependencies",
        "dependency_semantic_identities",
        "identity_sha256",
        "migration",
        "schema_version",
        "target_model",
        "target_only_buffers",
        "target_only_parameters",
    }
    if isinstance(value, dict) and "conditionwise_cfg_identity" in value:
        expected_fields.add("conditionwise_cfg_identity")
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != TOPOLOGY_SCHEMA
        or set(value) != expected_fields
        or payload != pretty
    ):
        raise StandaloneLaunchError("semantic topology schema differs")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != hashlib.sha256(canonical_json_bytes(body)).hexdigest():
        raise StandaloneLaunchError("semantic topology identity differs")
    dependencies = value["dependencies"]
    reviewed = dependencies.get("reviewed_topology_v1")
    if reviewed is None or reviewed.get("sha256") != (
        EXPECTED_REVIEWED_TOPOLOGY_V1_SHA256
    ):
        raise StandaloneLaunchError("reviewed topology parent digest differs")
    for label, reference in dependencies.items():
        actual = stable_identity(reference["path"])
        if {key: actual[key] for key in ("path", "size_bytes", "sha256")} != dict(reference):
            raise StandaloneLaunchError(f"topology dependency differs: {label}")
    reviewed_payload, _ = stable_payload(reviewed["path"])
    reviewed_value = json.loads(reviewed_payload.decode("utf-8"))
    if (
        value["target_only_parameters"]
        != reviewed_value.get("target_only_parameters")
        or value["target_only_buffers"] != reviewed_value.get("target_only_buffers")
        or value["counts"] != reviewed_value.get("counts")
        or value["migration"] != reviewed_value.get("migration")
        or value["target_model"] != reviewed_value.get("target_model")
    ):
        raise StandaloneLaunchError(
            "semantic topology literals differ from reviewed parent"
        )
    return value


def _load_json_object(path: str | Path, *, label: str) -> dict[str, Any]:
    payload, _ = stable_payload(path)
    try:
        value = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise StandaloneLaunchError(f"cannot parse {label}") from exc
    if not isinstance(value, dict):
        raise StandaloneLaunchError(f"{label} root is not an object")
    return value


def _expected_execution_profiles() -> dict[str, dict[str, Any]]:
    return {
        "artifact_test": {
            "requires_cuda": False,
            "world_size": 1,
            "physical_gpu_ids": [],
            "batch_size_per_gpu": 1,
            "batch_split": 1,
        },
        "gpu0_smoke": {
            "requires_cuda": True,
            "world_size": 1,
            "physical_gpu_ids": [0],
            "batch_size_per_gpu": 1,
            "batch_split": 1,
        },
        "production": {
            "requires_cuda": True,
            "world_size": 4,
            "physical_gpu_ids": [4, 5, 6, 7],
            "batch_size_per_gpu": 4,
            "batch_split": 2,
        },
    }


def _validate_frozen_training_recipe(
    *,
    config: Mapping[str, Any],
    marker: Mapping[str, Any],
    component: Mapping[str, Any],
    join: Mapping[str, Any],
    execution_profiles: Mapping[str, Any],
) -> None:
    """Compare the launch recipe to deterministic frozen scientific literals.

    The marker's hash is only a corruption detector.  This reconstruction is
    the trust boundary that rejects an edited config even when an editor also
    recomputes the config preimage and marker hashes.
    """

    if canonical_json_bytes(dict(execution_profiles)) != canonical_json_bytes(
        _expected_execution_profiles()
    ):
        raise StandaloneLaunchError("frozen execution-profile table differs")
    profile = str(marker.get("execution_profile", ""))
    if profile not in {"production", "gpu0_smoke"}:
        raise StandaloneLaunchError("frozen training profile differs")
    released_config_ref = component["released"]["config"]
    released_raw_ref = component["released"]["raw_checkpoint"]
    released = _load_json_object(
        released_config_ref["path"], label="released denoiser config"
    )
    upstream_ref = dict(component["upstream_condition_expectation"])
    upstream_ref.pop("identity_sha256", None)
    upstream = _load_json_object(
        upstream_ref["path"], label="upstream conditioner expectation"
    )
    try:
        normalization = upstream["released"]["normalization"]["value"]
        released_name = released["name"]
        model_args = dict(released["args"])
    except (KeyError, TypeError) as exc:
        raise StandaloneLaunchError(
            "frozen released/upstream recipe fields differ"
        ) from exc

    surface_field_control = {
        "tau_cells": 4.0,
        "use_distance": True,
        "use_direction": True,
        "use_normal": True,
        "use_projected_distance": False,
        "normal_orientation": "raw_winding",
        "allowed_runtime_grid_resolutions": [64],
        "allow_runtime_grid_override": False,
    }
    model_args.update(
        {
            "image_attn_mode": "proj_sdf_control",
            "surface_field_hidden_channels": 256,
            "surface_field_initialization_seed": 3407,
            "surface_interaction_control": {
                "use_usdf_embedding": True,
                "use_source_to_target_direction": True,
                "use_nearby_surface_normal": True,
                "use_interaction_type_embedding": False,
                "num_interaction_types": 16,
                "generic_interaction_type_id": 0,
            },
            "surface_field_control": surface_field_control,
            "slat_occlusion_capability": "masked_dual_null_v1",
            "slat_occlusion_contract_sha256": marker[
                "semantic_topology_sha256"
            ],
        }
    )
    production = profile == "production"
    batch_size = 4 if production else 1
    batch_split = 2 if production else 1
    final_path = str(Path(marker["final_runtime_path"]).resolve(strict=True))
    topology_path = str(
        Path(marker["semantic_topology_path"]).resolve(strict=True)
    )
    expected_without_marker = {
        "_comment": (
            "CUSTOM(SLAT-OCCLUDED-AMODAL): exact 3:7 online frozen "
            "DINO+NAF Shape-SLat training; crop jitter is absent by owner gate."
        ),
        "models": {
            "denoiser": {"name": released_name, "args": model_args}
        },
        "dataset": {
            "name": "ThreeDFrontSLatOccludedAmodalDataset",
            "args": {
                "expected_join_identity_sha256": join["identity_sha256"],
                "expected_final_runtime_sha256": marker[
                    "final_runtime_sha256"
                ],
                "expected_semantic_topology_sha256": marker[
                    "semantic_topology_sha256"
                ],
                "final_runtime_expectation_path": final_path,
                "max_tokens": 32768,
                "normalization": normalization,
                "surface_field_control": surface_field_control,
                "generic_interaction_type_id": 0,
                "launch_mode": "training" if production else "gpu0_smoke",
            },
        },
        "trainer": {
            "name": (
                "ThreeDFrontSLatOccludedAmodalSparseFlowMatchingCFGTrainer"
            ),
            "args": {
                "max_steps": 1_000_000 if production else 2,
                "batch_size_per_gpu": batch_size,
                "batch_split": batch_split,
                "snapshot_batch_size": 1,
                "snapshot_num_samples": 1,
                "num_workers": 8 if production else 0,
                "prefetch_data": False,
                "sampler_resume_policy": "strict",
                "optimizer": {
                    "name": "AdamW",
                    "args": {
                        "lr": 2e-5,
                        "weight_decay": 0.01,
                        "betas": [0.9, 0.95],
                        "eps": 1e-8,
                    },
                },
                "ema_rate": [0.9999],
                "mix_precision_mode": "amp",
                "mix_precision_dtype": "bfloat16",
                "elastic": {
                    "name": "LinearMemoryController",
                    "args": {
                        "target_ratio": 0.75,
                        "max_mem_ratio_start": 0.25,
                    },
                },
                "grad_clip": {
                    "name": "AdaptiveGradClipper",
                    "args": {"max_norm": 1.0, "clip_percentile": 95},
                },
                "finetune_ckpt": {
                    "denoiser": str(
                        Path(released_raw_ref["path"]).resolve(strict=True)
                    )
                },
                "surface_field_finetune": {
                    "mode": "released_proj_to_slat_surface_occlusion_v1",
                    "source_config_path": str(
                        Path(released_config_ref["path"]).resolve(strict=True)
                    ),
                    "source_config_sha256": EXPECTED_RELEASED_CONFIG_SHA256,
                    "source_checkpoint_sha256": EXPECTED_RELEASED_RAW_SHA256,
                    "checkpoint_kind": "normal",
                    "uniform_wrapper_prefix": "",
                    "semantic_topology_path": topology_path,
                    "semantic_topology_sha256": marker[
                        "semantic_topology_sha256"
                    ],
                },
                "image_cond_model": {
                    "name": "SLatOccludedAmodalDinoNafFeatureExtractor",
                    "args": {
                        "final_runtime_expectation_path": final_path,
                        "expected_final_runtime_sha256": marker[
                            "final_runtime_sha256"
                        ],
                        "expected_join_identity_sha256": join[
                            "identity_sha256"
                        ],
                        "expected_semantic_topology_sha256": marker[
                            "semantic_topology_sha256"
                        ],
                        "image_size": 1024,
                        "grid_resolution": 64,
                        "naf_target_size": 512,
                    },
                    "image_attn_mode": "proj_sdf_control",
                },
                "i_print": 10,
                "i_log": 1,
                "i_sample": -1,
                "i_save": 1000 if production else 1,
                "p_uncond": 0.1,
                "paired_training_seed": 20260815,
                "t_schedule": {"name": "uniform", "args": {}},
                "sigma_min": 1e-5,
                "run_projection_test": False,
            },
        },
    }
    observed_without_marker = {
        key: value for key, value in config.items() if key != CONFIG_IDENTITY_KEY
    }
    if canonical_json_bytes(observed_without_marker) != canonical_json_bytes(
        expected_without_marker
    ):
        raise StandaloneLaunchError(
            "active config differs from the frozen deterministic recipe"
        )


def verify_materialized_launch(
    *,
    config_path: str | Path,
    data_root: str | Path,
    repository_root: str | Path,
    num_gpus: int,
    use_wandb: bool = False,
    wandb_resume: str = "allow",
    wandb_id: str = "",
    wandb_project: str = "",
    wandb_entity: str = "",
) -> dict[str, Any]:
    """Authenticate the full config/component/join/topology DAG."""

    config_payload, config_identity = stable_payload(config_path)
    try:
        config = json.loads(config_payload.decode("utf-8"))
    except Exception as exc:
        raise StandaloneLaunchError("cannot parse active training config") from exc
    marker = config.get(CONFIG_IDENTITY_KEY)
    if not isinstance(marker, Mapping) or marker.get("schema_version") != (
        LAUNCH_BINDING_SCHEMA
    ):
        raise StandaloneLaunchError("config is not an active Shape-SLat recipe")
    marker_fields = {
        "schema_version",
        "repository_root",
        "join_root",
        "join_identity_sha256",
        "component_expectation_path",
        "component_expectation_sha256",
        "final_runtime_path",
        "final_runtime_sha256",
        "semantic_topology_path",
        "semantic_topology_sha256",
        "active_behavior_sha256",
        "planning_freeze_sha256",
        "environment_file",
        "execution_profile",
        "config_preimage_sha256",
        "identity_sha256",
    }
    if set(marker) != marker_fields:
        raise StandaloneLaunchError("active config marker fields differ")
    marker_body = dict(marker)
    marker_identity = marker_body.pop("identity_sha256", None)
    if marker_identity != hashlib.sha256(
        canonical_json_bytes(marker_body)
    ).hexdigest():
        raise StandaloneLaunchError("active config marker identity differs")
    normalized = json.loads(config_payload.decode("utf-8"))
    normalized[CONFIG_IDENTITY_KEY]["config_preimage_sha256"] = "0" * 64
    normalized[CONFIG_IDENTITY_KEY].pop("identity_sha256", None)
    normalized_marker = dict(normalized[CONFIG_IDENTITY_KEY])
    normalized[CONFIG_IDENTITY_KEY]["identity_sha256"] = hashlib.sha256(
        canonical_json_bytes(normalized_marker)
    ).hexdigest()
    normalized_payload = (
        json.dumps(
            normalized,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    if hashlib.sha256(normalized_payload).hexdigest() != marker[
        "config_preimage_sha256"
    ]:
        raise StandaloneLaunchError("active config preimage differs")

    repository = Path(repository_root).resolve(strict=True)
    if repository != Path(marker["repository_root"]).resolve(strict=True):
        raise StandaloneLaunchError("active repository root differs")
    joined_root = Path(data_root).resolve(strict=True)
    if joined_root != Path(marker["join_root"]).resolve(strict=True):
        raise StandaloneLaunchError("active data root differs")
    environment_path = validate_identity(
        marker["environment_file"], label="repository .env"
    )
    if environment_path != (repository / ".env").resolve(strict=True):
        raise StandaloneLaunchError("active repository .env path differs")
    if (
        marker["active_behavior_sha256"] != EXPECTED_BEHAVIOR_SHA256
        or marker["planning_freeze_sha256"] != EXPECTED_FREEZE_SHA256
    ):
        raise StandaloneLaunchError("active marker frozen roots differ")

    final, _ = read_canonical_identity(
        marker["final_runtime_path"],
        schema=FINAL_RUNTIME_SCHEMA,
        expected_file_sha256=marker["final_runtime_sha256"],
    )
    if (
        set(final)
        != {
            "schema_version",
            "canonical_encoding",
            "component_expectation",
            "completed_join_manifest",
            "execution_profiles",
            "identity_sha256",
        }
        or final.get("canonical_encoding")
        != "utf8-sort-keys-compact-one-terminal-lf-v1"
    ):
        raise StandaloneLaunchError("final runtime fields differ")
    component_ref = dict(final["component_expectation"])
    component_semantic = component_ref.pop("identity_sha256", None)
    component_path = validate_identity(component_ref, label="component expectation")
    if component_path != Path(
        marker["component_expectation_path"]
    ).resolve(strict=True):
        raise StandaloneLaunchError("component marker path differs")
    component = _validate_component(
        component_path,
        component_ref["sha256"],
        expected_repository_root=repository,
    )
    if Path(component["repository_root"]).resolve(strict=True) != repository:
        raise StandaloneLaunchError(
            "validated component/launch repository roots differ"
        )
    if component["identity_sha256"] != component_semantic or (
        component_ref["sha256"] != marker["component_expectation_sha256"]
    ):
        raise StandaloneLaunchError("component semantic binding differs")
    join_ref = dict(final["completed_join_manifest"])
    join_semantic = join_ref.pop("identity_sha256", None)
    join_path = validate_identity(join_ref, label="completed join manifest")
    if join_path.parent != joined_root:
        raise StandaloneLaunchError("completed join path/data root differs")
    join = _validate_join_manifest(
        join_path,
        expected_file_sha256=join_ref["sha256"],
        expected_identity_sha256=marker["join_identity_sha256"],
    )
    if (
        join["identity_sha256"] != join_semantic
        or join["active_behavior_contract_sha256"]
        != marker["active_behavior_sha256"]
        or join["planning_freeze_receipt_sha256"]
        != marker["planning_freeze_sha256"]
        or join["runtime_component_expectation_sha256"]
        != marker["component_expectation_sha256"]
    ):
        raise StandaloneLaunchError("completed join semantic binding differs")
    closure_digest = hashlib.sha256(
        canonical_json_bytes(component["active_source_closure"])
    ).hexdigest()
    if join["join_builder_source_closure_sha256"] != closure_digest:
        raise StandaloneLaunchError(
            "completed join builder/source closure differs"
        )
    topology = _validate_topology(
        Path(marker["semantic_topology_path"]),
        marker["semantic_topology_sha256"],
    )
    dependency_semantics = topology["dependency_semantic_identities"]
    if (
        dependency_semantics.get("completed_join") != join["identity_sha256"]
        or dependency_semantics.get("final_runtime") != final["identity_sha256"]
    ):
        raise StandaloneLaunchError("topology DAG semantic binding differs")

    profile_name = marker["execution_profile"]
    profiles = final["execution_profiles"]
    _validate_frozen_training_recipe(
        config=config,
        marker=marker,
        component=component,
        join=join,
        execution_profiles=profiles,
    )
    if profile_name not in profiles:
        raise StandaloneLaunchError("execution profile is absent")
    profile = profiles[profile_name]
    expected_profile_fields = {
        "requires_cuda",
        "world_size",
        "physical_gpu_ids",
        "batch_size_per_gpu",
        "batch_split",
    }
    if set(profile) != expected_profile_fields or int(num_gpus) != int(
        profile["world_size"]
    ):
        raise StandaloneLaunchError("execution profile topology differs")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        visible_ids = [int(item.strip()) for item in visible.split(",") if item.strip()]
    except ValueError as exc:
        raise StandaloneLaunchError("CUDA_VISIBLE_DEVICES is not numeric") from exc
    if profile["requires_cuda"] and visible_ids != profile["physical_gpu_ids"]:
        raise StandaloneLaunchError("physical GPU profile differs")
    if profile_name == "production":
        fresh_wandb = wandb_resume == "never" and not bool(wandb_id)
        resume_wandb = wandb_resume == "must" and bool(wandb_id)
        if (
            use_wandb is not True
            or not (fresh_wandb or resume_wandb)
            or not wandb_project
            or not wandb_entity
        ):
            raise StandaloneLaunchError(
                "production requires explicit W&B entity/project and either "
                "fresh never/no-id or native-resume must/id"
            )
    return {
        "schema_version": LAUNCH_BINDING_SCHEMA,
        "config_path": str(Path(config_path).resolve(strict=True)),
        "config_sha256": config_identity["sha256"],
        "identity_sha256": marker_identity,
        "runtime_identity_sha256": final["identity_sha256"],
        "semantic_topology_sha256": marker["semantic_topology_sha256"],
        "execution_profile": profile_name,
    }


__all__ = [
    "ACTIVE_SOURCE_RELATIVE_PATHS",
    "CONFIG_IDENTITY_KEY",
    "StandaloneLaunchError",
    "canonical_json_bytes",
    "discover_repository_local_import_closure",
    "stable_identity",
    "verify_materialized_launch",
]
