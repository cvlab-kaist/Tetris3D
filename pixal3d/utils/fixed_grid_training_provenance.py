"""Fail-closed launch binding for fixed-grid occluded-amodal training."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from ..inference.dino_features import (
    occluded_amodal_local_dino_runtime_identity,
)
from .fixed_grid_occluded_amodal import (
    augmentation_contract,
    canonical_json_line,
    conditioning_contract,
    sha256_canonical_json,
)
from .occluded_amodal_training_provenance import stable_file_identity


FIXED_GRID_MATERIALIZATION_SCHEMA = (
    "fixed-grid-occluded-amodal-config-materialization-v1"
)
FIXED_GRID_CONFIG_SEAL_SCHEMA = "fixed-grid-config-seal-v1"
FIXED_GRID_SOURCE_IDENTITY_SCHEMA = "fixed-grid-source-closure-v3"
FIXED_GRID_SOURCE_CLOSURE_POLICY_SCHEMA = (
    "fixed-grid-recursive-static-import-package-closure-v2"
)
FIXED_GRID_MATERIALIZATION_KEY = "_fixed_grid_materialization"

FIXED_GRID_SOURCE_ROOT_PATHS = (
    "train.py",
    "pixal3d/models/__init__.py",
    "pixal3d/models/sparse_structure_flow.py",
    "pixal3d/datasets/__init__.py",
    "pixal3d/datasets/fixed_grid_complete_partial.py",
    "pixal3d/datasets/fixed_grid_occluded_amodal.py",
    "pixal3d/inference/atomic_io.py",
    "pixal3d/inference/dino_features.py",
    "pixal3d/inference/fixed_grid_complete_partial.py",
    "pixal3d/modules/attention/__init__.py",
    "pixal3d/modules/attention/full_attn.py",
    "pixal3d/modules/attention/modules.py",
    "pixal3d/modules/attention/rope.py",
    "pixal3d/modules/attention/spatial_control_proj_attention.py",
    "pixal3d/modules/spatial_control/__init__.py",
    "pixal3d/modules/spatial_control/config.py",
    "pixal3d/modules/spatial_control/condition_builder.py",
    "pixal3d/modules/spatial_control/depth_aware_field.py",
    "pixal3d/modules/transformer/__init__.py",
    "pixal3d/modules/transformer/blocks.py",
    "pixal3d/modules/transformer/modulated.py",
    "pixal3d/modules/utils.py",
    "pixal3d/trainers/basic.py",
    "pixal3d/trainers/flow_matching/flow_matching.py",
    "pixal3d/trainers/flow_matching/mixins/classifier_free_guidance.py",
    "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/occluded_amodal_local_dino.py",
    "pixal3d/trainers/flow_matching/mixins/spatial_control.py",
    "pixal3d/utils/data_utils.py",
    "pixal3d/utils/fixed_grid_complete_partial.py",
    "pixal3d/utils/fixed_grid_complete_partial_provenance.py",
    "pixal3d/utils/fixed_grid_occluded_amodal.py",
    "pixal3d/utils/fixed_grid_training_provenance.py",
    "pixal3d/utils/occluded_amodal_conditioning.py",
    "scripts/materialize_fixed_grid_occluded_amodal_training.py",
    "scripts/materialize_fixed_grid_complete_partial_training.py",
    "scripts/export_fixed_grid_complete_partial_debug_html.py",
    "scripts/smoke_fixed_grid_complete_partial_gpu0.py",
    "scripts/smoke_fixed_grid_native_resume_gpu0.py",
    "scripts/probe_complete_partial_production_gates.py",
    "scripts/probe_complete_partial_receipt_source_revalidation.py",
    "scripts/custom/train_3dfront_fixed_grid_occluded_amodal_O1_step18000_gpu4567.sh",
    "scripts/custom/train_3dfront_fixed_grid_complete_partial5050_O1_step18000_gpu4567.sh",
    "configs/custom/spatial_control/occluded_amodal/ss_fixed_grid_occluded_amodal_masked_rayfill_depth_occupancy_visible10.template.json",
    "configs/custom/spatial_control/occluded_amodal/ss_fixed_grid_complete_partial5050_masked_rayfill_depth_occupancy_visible10.template.json",
)

FIXED_GRID_DYNAMIC_IMPORT_ROOT_PATHS = (
    "pixal3d/datasets/fixed_grid_complete_partial.py",
    "pixal3d/datasets/fixed_grid_occluded_amodal.py",
    "pixal3d/models/sparse_structure_flow.py",
    "pixal3d/trainers/flow_matching/flow_matching.py",
    "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/occluded_amodal_local_dino.py",
    "pixal3d/modules/sparse/conv/__init__.py",
    "pixal3d/modules/sparse/linear.py",
    "pixal3d/pipelines/samplers/__init__.py",
)

_REPOSITORY_IMPORT_NAMESPACES = ("pixal3d", "data_toolkit")

_MATERIALIZATION_KEYS = {
    "schema_version",
    "template",
    "dataset_root",
    "base_manifest_sha256",
    "filter_receipt",
    "source_checkpoint",
    "online_dino_runtime_identity",
    "online_dino_runtime_identity_sha256",
    "conditioning_contract",
    "conditioning_contract_sha256",
    "augmentation_contract",
    "augmentation_contract_sha256",
    "source_code_identity",
    "training_contract",
    "materialization_identity_sha256",
}
_FILE_IDENTITY_KEYS = {
    "path",
    "size_bytes",
    "sha256",
}
_CHECKPOINT_KEYS = _FILE_IDENTITY_KEYS | {
    "serialization",
    "state_key_count",
    "adapter_block_count",
    "depth_block_count",
    "occupancy_key_count",
    "occlusion_null_key_count",
}
_RECEIPT_KEYS = {
    "path",
    "size_bytes",
    "receipt_file_sha256",
    "receipt_identity_sha256",
    "filter_identity_sha256",
    "filtered_length",
}
_TRAINING_KEYS = {
    "num_gpus",
    "batch_size_per_gpu",
    "batch_split",
    "global_batch_size",
    "num_workers",
    "max_steps",
    "save_interval",
    "sampler_resume_policy",
    "prefetch_data",
    "depth_band_radius",
    "use_rayfill",
    "use_depth",
    "use_occupancy",
    "depth_feature_mode",
    "occlusion_null_capability",
    "occlusion_feature_mode",
}
_SEAL_KEYS = {
    "schema_version",
    "config_path",
    "config_size_bytes",
    "config_sha256",
    "materialization_identity_sha256",
    "seal_identity_sha256",
}


class FixedGridTrainingProvenanceError(RuntimeError):
    """Raised before CUDA/W&B when a fixed-grid launch binding drifts."""


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_int(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FixedGridTrainingProvenanceError(
            f"{name} must be an integer >= {minimum}"
        )
    return value


def _module_name_for_source(relative: str) -> str:
    """Return the importable module name for one repository-relative file."""
    path = Path(relative)
    if path.name == "__init__.py":
        return ".".join(path.parent.parts)
    return ".".join(path.with_suffix("").parts)


def _resolve_repository_module(
    root: Path,
    module_name: str,
) -> str | None:
    """Resolve a local module without importing or following a symlink."""
    if not module_name or not any(
        module_name == namespace
        or module_name.startswith(namespace + ".")
        for namespace in _REPOSITORY_IMPORT_NAMESPACES
    ):
        return None
    parts = module_name.split(".")
    candidates = (
        root.joinpath(*parts).with_suffix(".py"),
        root.joinpath(*parts, "__init__.py"),
    )
    for candidate in candidates:
        if candidate.is_file() and not candidate.is_symlink():
            try:
                return candidate.relative_to(root).as_posix()
            except ValueError as exc:
                raise FixedGridTrainingProvenanceError(
                    "repository import escaped the source root"
                ) from exc
    return None


def _parent_package_initializers(
    root: Path,
    relative: str,
) -> tuple[str, ...]:
    path = Path(relative)
    if path.suffix != ".py" or len(path.parts) < 2:
        return ()
    package_parts = path.parent.parts
    initializers: list[str] = []
    for depth in range(1, len(package_parts) + 1):
        candidate = root.joinpath(
            *package_parts[:depth], "__init__.py"
        )
        if candidate.is_file() and not candidate.is_symlink():
            initializers.append(candidate.relative_to(root).as_posix())
    return tuple(initializers)


def fixed_grid_direct_repository_imports(
    repository_root: str | Path,
    relative: str,
) -> tuple[str, ...]:
    """Return all statically named local imports in one Python source file."""
    root = Path(repository_root).expanduser().resolve(strict=True)
    path = root / relative
    if path.suffix != ".py":
        return ()
    snapshot = read_stable_regular_file(path, allow_empty=True)
    try:
        tree = ast.parse(snapshot.payload, filename=relative)
    except SyntaxError as exc:
        raise FixedGridTrainingProvenanceError(
            f"source closure contains invalid Python: {relative}"
        ) from exc

    current_module = _module_name_for_source(relative)
    current_package = (
        current_module
        if path.name == "__init__.py"
        else current_module.rpartition(".")[0]
    )
    dependencies: set[str] = set()
    for node in ast.walk(tree):
        module_names: list[str] = []
        if isinstance(node, ast.Import):
            module_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package_parts = current_package.split(".")
                retained = len(package_parts) - node.level + 1
                if retained < 0:
                    raise FixedGridTrainingProvenanceError(
                        f"invalid relative import in source closure: {relative}"
                    )
                base = ".".join(package_parts[:retained])
                imported_module = ".".join(
                    part for part in (base, node.module or "") if part
                )
            else:
                imported_module = node.module or ""
            module_names.append(imported_module)
            module_names.extend(
                f"{imported_module}.{alias.name}"
                for alias in node.names
                if alias.name != "*" and imported_module
            )
        for module_name in module_names:
            dependency = _resolve_repository_module(root, module_name)
            if dependency is not None:
                dependencies.add(dependency)
                dependencies.update(
                    _parent_package_initializers(root, dependency)
                )
    return tuple(sorted(dependencies))


def fixed_grid_source_closure_paths(
    repository_root: str | Path,
) -> tuple[str, ...]:
    """Compute the conservative recursive local-import fixed point."""
    root = Path(repository_root).expanduser().resolve(strict=True)
    roots = tuple(
        dict.fromkeys(
            FIXED_GRID_SOURCE_ROOT_PATHS
            + FIXED_GRID_DYNAMIC_IMPORT_ROOT_PATHS
        )
    )
    closure = set(roots)
    for relative in roots:
        closure.update(_parent_package_initializers(root, relative))
    frontier = list(closure)
    while frontier:
        relative = frontier.pop()
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise FixedGridTrainingProvenanceError(
                f"source closure root is missing or unsafe: {relative}"
            )
        for dependency in fixed_grid_direct_repository_imports(root, relative):
            if dependency not in closure:
                closure.add(dependency)
                frontier.append(dependency)
    return tuple(sorted(closure))


def fixed_grid_source_closure_policy() -> dict[str, object]:
    """Describe the source discovery policy as materialized typed ABI."""
    return {
        "schema_version": FIXED_GRID_SOURCE_CLOSURE_POLICY_SCHEMA,
        "repository_import_namespaces": list(
            _REPOSITORY_IMPORT_NAMESPACES
        ),
        "root_paths": list(FIXED_GRID_SOURCE_ROOT_PATHS),
        "dynamic_import_root_paths": list(
            FIXED_GRID_DYNAMIC_IMPORT_ROOT_PATHS
        ),
        "branch_policy": "include_all_static_import_syntax_branches",
        "package_initializer_policy": (
            "include_all_existing_parent_package_initializers"
        ),
        "excluded_direct_imports": [],
    }


def fixed_grid_source_identity(
    repository_root: str | Path,
) -> dict[str, object]:
    """Hash the recursive executable closure without following symlinks."""
    root = Path(repository_root).expanduser().resolve(strict=True)
    rows = []
    aggregate = hashlib.sha256()
    policy = fixed_grid_source_closure_policy()
    aggregate.update(canonical_json_line(policy))
    for relative in fixed_grid_source_closure_paths(root):
        path = root / relative
        snapshot = read_stable_regular_file(path, allow_empty=True)
        row = {
            "path": relative,
            "size_bytes": snapshot.size_bytes,
            "sha256": snapshot.sha256,
        }
        rows.append(row)
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(bytes.fromhex(snapshot.sha256))
        aggregate.update(b"\n")
    return {
        "schema_version": FIXED_GRID_SOURCE_IDENTITY_SCHEMA,
        "closure_policy": policy,
        "ordered_files": rows,
        "aggregate_sha256": aggregate.hexdigest(),
    }


def _seal_path(config_path: Path) -> Path:
    return config_path.with_name(config_path.name + ".seal.json")


def publish_fixed_grid_config_seal(
    config_path: str | Path,
) -> Path:
    """Publish the detached final-config SHA with no-replace semantics."""
    path = Path(config_path).expanduser().resolve(strict=True)
    snapshot = read_stable_regular_file(path)
    try:
        document = json.loads(snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FixedGridTrainingProvenanceError(
            "materialized config is not valid UTF-8 JSON"
        ) from exc
    materialization = document.get(FIXED_GRID_MATERIALIZATION_KEY)
    if not isinstance(materialization, Mapping):
        raise FixedGridTrainingProvenanceError(
            "materialized config lacks fixed-grid binding"
        )
    unsigned = {
        "schema_version": FIXED_GRID_CONFIG_SEAL_SCHEMA,
        "config_path": str(path),
        "config_size_bytes": snapshot.size_bytes,
        "config_sha256": snapshot.sha256,
        "materialization_identity_sha256": materialization.get(
            "materialization_identity_sha256"
        ),
    }
    seal = dict(unsigned)
    seal["seal_identity_sha256"] = sha256_canonical_json(unsigned)
    destination = _seal_path(path)
    payload = canonical_json_line(seal)
    try:
        atomic_write_bytes_noreplace(destination, payload)
    except FileExistsError:
        existing = read_stable_regular_file(destination)
        if existing.payload != payload:
            raise FixedGridTrainingProvenanceError(
                "existing config seal has another identity"
            )
    return destination


def _validate_file_identity(
    value: object,
    *,
    checkpoint: bool = False,
) -> dict[str, Any]:
    expected_keys = _CHECKPOINT_KEYS if checkpoint else _FILE_IDENTITY_KEYS
    if not isinstance(value, dict) or set(value) != expected_keys:
        raise FixedGridTrainingProvenanceError(
            "bound file identity exact-key mismatch"
        )
    if (
        not isinstance(value["path"], str)
        or not value["path"]
        or not _is_sha256(value["sha256"])
    ):
        raise FixedGridTrainingProvenanceError("bound file identity is malformed")
    _strict_int(value["size_bytes"], "size_bytes", minimum=1)
    if checkpoint:
        for key in (
            "state_key_count",
            "adapter_block_count",
            "depth_block_count",
            "occupancy_key_count",
            "occlusion_null_key_count",
        ):
            _strict_int(value[key], key)
        if value["serialization"] not in {
            "safetensors",
            "torch-weights-only",
        }:
            raise FixedGridTrainingProvenanceError(
                "checkpoint serialization is unsupported"
            )
    return value


def build_fixed_grid_materialization(
    *,
    template: Mapping[str, object],
    dataset_root: str,
    base_manifest_sha256: str,
    filter_receipt: Mapping[str, object],
    source_checkpoint: Mapping[str, object],
    online_dino_runtime_identity: Mapping[str, object],
    augmentation: Mapping[str, object],
    source_code_identity: Mapping[str, object],
    training_contract: Mapping[str, object],
) -> dict[str, object]:
    """Build the exact self-hashed materialization object."""
    unsigned = {
        "schema_version": FIXED_GRID_MATERIALIZATION_SCHEMA,
        "template": dict(template),
        "dataset_root": dataset_root,
        "base_manifest_sha256": base_manifest_sha256,
        "filter_receipt": dict(filter_receipt),
        "source_checkpoint": dict(source_checkpoint),
        "online_dino_runtime_identity": dict(
            online_dino_runtime_identity
        ),
        "online_dino_runtime_identity_sha256": sha256_canonical_json(
            online_dino_runtime_identity
        ),
        "conditioning_contract": conditioning_contract(),
        "conditioning_contract_sha256": sha256_canonical_json(
            conditioning_contract()
        ),
        "augmentation_contract": dict(augmentation),
        "augmentation_contract_sha256": sha256_canonical_json(augmentation),
        "source_code_identity": dict(source_code_identity),
        "training_contract": dict(training_contract),
    }
    materialization = dict(unsigned)
    materialization["materialization_identity_sha256"] = (
        sha256_canonical_json(unsigned)
    )
    return materialization


def _validate_materialization(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _MATERIALIZATION_KEYS:
        raise FixedGridTrainingProvenanceError(
            "fixed-grid materialization exact-key mismatch"
        )
    unsigned = dict(value)
    identity = unsigned.pop("materialization_identity_sha256")
    if (
        value["schema_version"] != FIXED_GRID_MATERIALIZATION_SCHEMA
        or not _is_sha256(identity)
        or sha256_canonical_json(unsigned) != identity
        or not _is_sha256(value["base_manifest_sha256"])
    ):
        raise FixedGridTrainingProvenanceError(
            "fixed-grid materialization identity mismatch"
        )
    template = _validate_file_identity(value["template"])
    checkpoint = _validate_file_identity(
        value["source_checkpoint"], checkpoint=True
    )
    receipt = value["filter_receipt"]
    if (
        not isinstance(receipt, dict)
        or set(receipt) != _RECEIPT_KEYS
        or not isinstance(receipt["path"], str)
        or not receipt["path"]
        or any(
            not _is_sha256(receipt[key])
            for key in (
                "receipt_file_sha256",
                "receipt_identity_sha256",
                "filter_identity_sha256",
            )
        )
    ):
        raise FixedGridTrainingProvenanceError(
            "filter receipt binding is malformed"
        )
    _strict_int(receipt["size_bytes"], "receipt size", minimum=1)
    _strict_int(receipt["filtered_length"], "filtered length", minimum=1)
    training = value["training_contract"]
    if not isinstance(training, dict) or set(training) != _TRAINING_KEYS:
        raise FixedGridTrainingProvenanceError(
            "training contract exact-key mismatch"
        )
    for key in (
        "num_gpus",
        "batch_size_per_gpu",
        "batch_split",
        "global_batch_size",
        "max_steps",
        "save_interval",
    ):
        _strict_int(training[key], key, minimum=1)
    _strict_int(training["num_workers"], "num_workers")
    if (
        training["global_batch_size"]
        != training["num_gpus"] * training["batch_size_per_gpu"]
        or training["batch_split"] != 1
        or training["sampler_resume_policy"] != "strict"
        or training["prefetch_data"] is not False
        or training["depth_band_radius"] != 1
        or training["use_rayfill"] is not True
        or training["use_depth"] is not True
        or training["use_occupancy"] is not True
        or training["depth_feature_mode"] != "embedding"
        or training["occlusion_null_capability"]
        not in {"masked_null_mix_v2", "masked_null_mix_v3"}
        or training["occlusion_feature_mode"] != "masked_null_mix"
    ):
        raise FixedGridTrainingProvenanceError(
            "training contract differs from approved O1 fixed-grid recipe"
        )
    expected_augmentation = augmentation_contract(
        enabled=value["augmentation_contract"].get("augmentation_enabled"),
        probability_numerator=value["augmentation_contract"].get(
            "probability_numerator"
        ),
        probability_denominator=value["augmentation_contract"].get(
            "probability_denominator"
        ),
        launch_seed=value["augmentation_contract"].get("launch_seed"),
    )
    if (
        value["augmentation_contract"] != expected_augmentation
        or value["augmentation_contract_sha256"]
        != sha256_canonical_json(expected_augmentation)
        or value["conditioning_contract"] != conditioning_contract()
        or value["conditioning_contract_sha256"]
        != sha256_canonical_json(conditioning_contract())
        or value["online_dino_runtime_identity_sha256"]
        != sha256_canonical_json(value["online_dino_runtime_identity"])
    ):
        raise FixedGridTrainingProvenanceError(
            "materialized runtime contract digest mismatch"
        )
    return value


def validate_fixed_grid_training_launch(
    *,
    config_path: str | Path,
    config_snapshot,
    config: Mapping[str, Any],
    data_dir: str | Path,
    repository_root: str | Path,
    num_gpus: int,
) -> dict[str, Any] | None:
    """Authenticate an opt-in fixed-grid config before mutable runtime state."""
    value = config.get(FIXED_GRID_MATERIALIZATION_KEY)
    if value is None:
        return None
    materialization = _validate_materialization(value)
    path = Path(config_path).expanduser().resolve(strict=True)
    seal_snapshot = read_stable_regular_file(_seal_path(path))
    try:
        seal = json.loads(seal_snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FixedGridTrainingProvenanceError(
            "fixed-grid config seal is invalid JSON"
        ) from exc
    if not isinstance(seal, dict) or set(seal) != _SEAL_KEYS:
        raise FixedGridTrainingProvenanceError(
            "fixed-grid config seal exact-key mismatch"
        )
    unsigned_seal = dict(seal)
    seal_identity = unsigned_seal.pop("seal_identity_sha256")
    if (
        seal["schema_version"] != FIXED_GRID_CONFIG_SEAL_SCHEMA
        or seal["config_path"] != str(path)
        or seal["config_size_bytes"] != config_snapshot.size_bytes
        or seal["config_sha256"] != config_snapshot.sha256
        or seal["materialization_identity_sha256"]
        != materialization["materialization_identity_sha256"]
        or sha256_canonical_json(unsigned_seal) != seal_identity
    ):
        raise FixedGridTrainingProvenanceError(
            "fixed-grid config/seal identity mismatch"
        )

    root = Path(repository_root).expanduser().resolve(strict=True)
    source_identity = fixed_grid_source_identity(root)
    if source_identity != materialization["source_code_identity"]:
        raise FixedGridTrainingProvenanceError(
            "fixed-grid executable source changed after materialization"
        )
    dataset_root = Path(materialization["dataset_root"]).resolve(strict=True)
    if Path(data_dir).expanduser().resolve(strict=True) != dataset_root:
        raise FixedGridTrainingProvenanceError(
            "CLI data_dir differs from fixed-grid materialization"
        )
    manifest = read_stable_regular_file(dataset_root / "manifest.json")
    if manifest.sha256 != materialization["base_manifest_sha256"]:
        raise FixedGridTrainingProvenanceError("base manifest SHA drifted")

    receipt_binding = materialization["filter_receipt"]
    receipt_snapshot = read_stable_regular_file(receipt_binding["path"])
    if (
        receipt_snapshot.size_bytes != receipt_binding["size_bytes"]
        or receipt_snapshot.sha256
        != receipt_binding["receipt_file_sha256"]
    ):
        raise FixedGridTrainingProvenanceError("filter receipt bytes drifted")
    checkpoint = stable_file_identity(
        Path(materialization["source_checkpoint"]["path"]).resolve(
            strict=True
        )
    )
    for key in ("path", "size_bytes", "sha256"):
        if checkpoint[key] != materialization["source_checkpoint"][key]:
            raise FixedGridTrainingProvenanceError(
                "source checkpoint changed after materialization"
            )
    dino_snapshot = materialization["online_dino_runtime_identity"][
        "provider"
    ]["snapshot"]
    if (
        occluded_amodal_local_dino_runtime_identity(dino_snapshot)
        != materialization["online_dino_runtime_identity"]
    ):
        raise FixedGridTrainingProvenanceError(
            "online DINO runtime changed after materialization"
        )

    dataset = config.get("dataset", {})
    trainer = config.get("trainer", {})
    dataset_args = dataset.get("args", {})
    trainer_args = trainer.get("args", {})
    conditioning = trainer_args.get("conditioning", {})
    spatial = conditioning.get("spatial_control", {})
    image_model = conditioning.get("image_cond_model", {})
    expected_dataset = {
        "receipt_path": receipt_binding["path"],
        "expected_manifest_sha256": materialization[
            "base_manifest_sha256"
        ],
        "expected_receipt_sha256": receipt_binding[
            "receipt_file_sha256"
        ],
        "expected_receipt_identity_sha256": receipt_binding[
            "receipt_identity_sha256"
        ],
        "expected_filter_identity_sha256": receipt_binding[
            "filter_identity_sha256"
        ],
        "expected_filtered_length": receipt_binding["filtered_length"],
        "online_dino_runtime_identity": materialization[
            "online_dino_runtime_identity"
        ],
        "augmentation_enabled": materialization["augmentation_contract"][
            "augmentation_enabled"
        ],
        "augmentation_probability_numerator": materialization[
            "augmentation_contract"
        ]["probability_numerator"],
        "augmentation_probability_denominator": materialization[
            "augmentation_contract"
        ]["probability_denominator"],
        "augmentation_launch_seed": materialization[
            "augmentation_contract"
        ]["launch_seed"],
        "verify_pair_sha256": True,
    }
    training = materialization["training_contract"]
    if (
        dataset.get("name") != "FixedGridOccludedAmodalDataset"
        or dataset_args != expected_dataset
        or trainer.get("name")
        != "ImageConditionedProjFlowMatchingCFGTrainer"
        or trainer_args.get("batch_size_per_gpu")
        != training["batch_size_per_gpu"]
        or trainer_args.get("batch_split") != training["batch_split"]
        or trainer_args.get("num_workers") != training["num_workers"]
        or trainer_args.get("max_steps") != training["max_steps"]
        or trainer_args.get("i_save") != training["save_interval"]
        or trainer_args.get("sampler_resume_policy") != "strict"
        or trainer_args.get("prefetch_data") is not False
        or spatial.get("depth_band_radius") != 1
        or spatial.get("depth_feature_mode") != "embedding"
        or spatial.get("use_rayfill") is not True
        or spatial.get("use_depth") is not True
        or spatial.get("use_occupancy") is not True
        or spatial.get("occlusion_null_capability")
        not in {"masked_null_mix_v2", "masked_null_mix_v3"}
        or spatial.get("occlusion_feature_mode") != "masked_null_mix"
        or image_model.get("name")
        != "OccludedAmodalLocalDinoFeatureExtractor"
        or image_model.get("args", {}).get("expected_identity")
        != materialization["online_dino_runtime_identity"]["provider"]
        or trainer_args.get("finetune_ckpt", {}).get("denoiser")
        != materialization["source_checkpoint"]["path"]
        or num_gpus != training["num_gpus"]
    ):
        raise FixedGridTrainingProvenanceError(
            "materialized config semantics drifted"
        )
    return materialization


__all__ = [
    "FIXED_GRID_CONFIG_SEAL_SCHEMA",
    "FIXED_GRID_DYNAMIC_IMPORT_ROOT_PATHS",
    "FIXED_GRID_MATERIALIZATION_KEY",
    "FIXED_GRID_MATERIALIZATION_SCHEMA",
    "FIXED_GRID_SOURCE_CLOSURE_POLICY_SCHEMA",
    "FIXED_GRID_SOURCE_IDENTITY_SCHEMA",
    "FIXED_GRID_SOURCE_ROOT_PATHS",
    "FixedGridTrainingProvenanceError",
    "build_fixed_grid_materialization",
    "fixed_grid_direct_repository_imports",
    "fixed_grid_source_closure_paths",
    "fixed_grid_source_closure_policy",
    "fixed_grid_source_identity",
    "publish_fixed_grid_config_seal",
    "validate_fixed_grid_training_launch",
]
