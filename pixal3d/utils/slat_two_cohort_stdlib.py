"""Pure-stdlib pre-import verifier for Shape-SLat two-cohort v2."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any, Mapping


COMPONENT_SCHEMA = "pixal3d_slat_two_cohort_component_runtime_v2"
FINAL_RUNTIME_SCHEMA = "pixal3d_slat_two_cohort_final_runtime_v2"
LAUNCH_BINDING_SCHEMA = "pixal3d_slat_two_cohort_launch_binding_v2"
JOIN_ROOT_SCHEMA = "pixal3d_slat_occluded_amodal_join_receipt_v2"
JOIN_ROW_SCHEMA = "pixal3d_slat_occluded_amodal_join_row_v2"
AUDIT_ROOT_SCHEMA = "pixal3d_slat_two_cohort_complete_audit_v1"
CONFIG_IDENTITY_KEY = "_slat_occluded_amodal_identity"
CANONICAL_ENCODING = "utf8-sort-keys-compact-one-terminal-lf-v1"

EXPECTED_BEHAVIOR_SHA256 = (
    "3252a9e45784f23c2e2d8a3873cec18b4d75533e88c32b102f81935b2f9b4e3f"
)
EXPECTED_FREEZE_SHA256 = (
    "5c5ce8f2350b795a3d653fbc2c53f0ccba95128e41a6ce29591f7b676e4e7873"
)
EXPECTED_CFG_IDENTITY_SHA256 = (
    "9be6c5b318c4a6dcff0f36514548e66e03c9ba9d7aa62007ff76207f09f353cb"
)
EXPECTED_GPU0_CFG_IDENTITY_SHA256 = (
    "b4772a83d4380624734a5a91b31b5e23ad03e17a32d3cc8c2af8fda4f3b12d3a"
)
EXPECTED_UPSTREAM_FILE_SHA256 = (
    "4998847cf652e1903ed7877ae377231767b8a9dc6b583d622e85e6825ebc6206"
)
EXPECTED_UPSTREAM_IDENTITY_SHA256 = (
    "e2c43e21e498a2f9a415e4aec686140d1a040ad61ed138196986e0b1f28a9ded"
)
EXPECTED_RELEASED_CONFIG_SHA256 = (
    "f47fca56311959a643e8cfd2750229a2c53cbab0027406d8426cd564ce4fb5bc"
)
EXPECTED_RELEASED_RAW_SHA256 = (
    "3e6d1df0e62bc5bc863320d1d63d6b996235eef4abb8b851e878c88f316369f1"
)
EXPECTED_COMPLETE_CANDIDATES = 278_416
EXPECTED_PARTIAL_CANDIDATES = 120_626

SOURCE_SEEDS = (
    "train.py",
    "pixal3d/datasets/three_d_front_slat_two_cohort.py",
    "pixal3d/utils/slat_two_cohort_contract.py",
    "pixal3d/utils/slat_two_cohort_audit.py",
    "pixal3d/utils/slat_two_cohort_join.py",
    "pixal3d/utils/slat_two_cohort_sampler.py",
    "pixal3d/utils/slat_two_cohort_runtime.py",
    "pixal3d/utils/slat_two_cohort_stdlib.py",
    "pixal3d/utils/slat_occluded_amodal_stdlib.py",
    "pixal3d/modules/conditionwise_cfg.py",
    "pixal3d/modules/spatial_control/config.py",
    "pixal3d/modules/spatial_control/condition_builder.py",
    "pixal3d/modules/attention/spatial_control_proj_attention.py",
    "pixal3d/modules/transformer/modulated.py",
    "pixal3d/inference/dino_features.py",
    "pixal3d/modules/sparse/attention/surface_field_attention.py",
    "pixal3d/modules/sparse/transformer/modulated.py",
    "pixal3d/modules/slat_surface_field/checkpoint.py",
    "pixal3d/modules/slat_occluded_amodal/checkpoint.py",
    "pixal3d/models/sparse_structure_flow.py",
    "pixal3d/models/structured_latent_flow.py",
    "pixal3d/trainers/basic.py",
    "pixal3d/trainers/flow_matching/mixins/classifier_free_guidance.py",
    "pixal3d/trainers/flow_matching/mixins/image_conditioned_proj.py",
    "pixal3d/trainers/flow_matching/mixins/slat_surface_field.py",
    "pixal3d/trainers/flow_matching/mixins/slat_3dfront_surface_field.py",
    "pixal3d/trainers/flow_matching/sparse_flow_matching.py",
    "pixal3d/trainers/flow_matching/flow_matching.py",
    "pixal3d/trainers/flow_matching/mixins/slat_occluded_amodal.py",
    "pixal3d/pipelines/slat_surface_field_adapter.py",
    "pixal3d/pipelines/samplers/classifier_free_guidance_mixin.py",
    "pixal3d/pipelines/samplers/guidance_interval_mixin.py",
    "pixal3d/pipelines/samplers/flow_euler.py",
    "pixal3d/inference/generation.py",
    "pixal3d/utils/slat_occluded_amodal_execution.py",
    "pixal3d/utils/slat_occluded_amodal_runtime.py",
    "scripts/materialize_slat_two_cohort_training.py",
    "scripts/build_slat_two_cohort_join.py",
    "scripts/export_slat_two_cohort_actual_debug.py",
    "scripts/export_slat_occluded_amodal_actual_debug.py",
    "scripts/smoke_slat_two_cohort_gpu0.py",
    "scripts/verify_slat_two_cohort_launch.py",
    "scripts/custom/train_3dfront_slat_two_cohort_gpu4567.sh",
    "tests/test_conditionwise_cfg.py",
    "tests/test_depth_aware_spatial_control.py",
    "tests/test_occluded_amodal_spatial_control.py",
    "tests/test_live_spatial_inference.py",
    "tests/test_scene_conditioning_ablation_configs.py",
    "tests/test_slat_surface_field.py",
    "tests/test_slat_occluded_amodal_active.py",
    "tests/test_slat_occluded_amodal_review_oracles.py",
    "tests/test_slat_two_cohort.py",
)


class SLatTwoCohortStandaloneError(RuntimeError):
    """Stable fail-closed error raised before CUDA/package import."""


def _load_v1_stdlib(repository: Path):
    source = repository / "pixal3d/utils/slat_occluded_amodal_stdlib.py"
    spec = importlib.util.spec_from_file_location(
        "_pixal3d_slat_occluded_amodal_stdlib_for_v2", source
    )
    if spec is None or spec.loader is None:
        raise SLatTwoCohortStandaloneError("cannot load stdlib identity primitives")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _canonical(value: Any) -> bytes:
    try:
        return (
            json.dumps(
                value, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SLatTwoCohortStandaloneError("value is not canonical JSON") from exc


def _sha(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or value != value.lower():
        raise SLatTwoCohortStandaloneError(f"{label} is not lowercase SHA-256")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise SLatTwoCohortStandaloneError(f"{label} is not SHA-256") from exc
    return value


def _validate_cfg_identity(
    value: Any,
    *,
    profile: str = "production",
) -> dict[str, Any]:
    """Pure-stdlib validation of the frozen Shape-SLat CFG semantic payload."""
    if profile not in {"production", "gpu0_smoke"}:
        raise SLatTwoCohortStandaloneError("condition-wise CFG profile differs")
    production = profile == "production"
    expected = {
        "behavior_sha256": EXPECTED_BEHAVIOR_SHA256,
        "mode": "all_conditions",
        "p_uncond": 0.1 if production else 1.0,
        "model_family": "shape_slat",
        "ordered_registry": [
            "image", "surface_usdf", "surface_direction", "surface_normal",
            "interaction_type",
        ],
        "topology_active_groups": [
            "image", "surface_usdf", "surface_direction", "surface_normal",
        ],
        "independent_probabilities": {
            "image": 0.05 if production else 0.0,
            "surface_usdf": 0.05 if production else 0.0,
            "surface_direction": 0.05 if production else 0.0,
            "surface_normal": 0.05 if production else 0.0,
            "interaction_type": 0.0,
        },
        "joint_rng_purpose": "cfg_joint_dropout",
        "independent_rng_prefix": "cfg_independent_dropout/",
    }
    if not isinstance(value, Mapping):
        raise SLatTwoCohortStandaloneError("condition-wise CFG identity is absent")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    expected_identity = (
        EXPECTED_CFG_IDENTITY_SHA256
        if production
        else EXPECTED_GPU0_CFG_IDENTITY_SHA256
    )
    if body != expected or claimed != expected_identity or (
        hashlib.sha256(
            json.dumps(
                body,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        ).hexdigest()
        != claimed
    ):
        raise SLatTwoCohortStandaloneError("condition-wise CFG identity differs")
    return dict(value)


def _read_identity(base, path: str | Path, *, schema: str, expected: str | None = None):
    try:
        return base.read_canonical_identity(
            path, schema=schema, expected_file_sha256=expected
        )
    except Exception as exc:
        raise SLatTwoCohortStandaloneError(str(exc)) from exc


def _validate_ref(base, value: Mapping[str, Any], *, label: str) -> Path:
    try:
        return base.validate_identity(value, label=label)
    except Exception as exc:
        raise SLatTwoCohortStandaloneError(str(exc)) from exc


def _component(base, path: Path, expected_sha256: str, repository: Path) -> dict[str, Any]:
    value, _ = _read_identity(
        base, path, schema=COMPONENT_SCHEMA, expected=expected_sha256
    )
    expected_fields = {
        "schema_version", "canonical_encoding", "repository_root",
        "source_seed_paths", "active_source_closure",
        "active_behavior_contract", "frozen_two_cohort_plan",
        "conditionwise_cfg_identity",
        "upstream_condition_expectation", "released", "network_policy",
        "identity_sha256",
    }
    if (
        set(value) != expected_fields
        or value["canonical_encoding"] != CANONICAL_ENCODING
        or value["network_policy"]
        != "local-files-only; no torch.hub or network access"
        or value["source_seed_paths"] != list(SOURCE_SEEDS)
        or Path(value["repository_root"]).resolve(strict=True) != repository
    ):
        raise SLatTwoCohortStandaloneError("v2 component literals differ")
    try:
        traced = set(
            base.discover_repository_local_import_closure(
                repository, seed_paths=SOURCE_SEEDS
            )
        )
    except Exception as exc:
        raise SLatTwoCohortStandaloneError(str(exc)) from exc
    expected_paths = sorted(
        traced | set(SOURCE_SEEDS), key=lambda item: item.encode("utf-8")
    )
    rows = value["active_source_closure"]
    if (
        not isinstance(rows, list)
        or [row.get("relative_path") for row in rows] != expected_paths
    ):
        raise SLatTwoCohortStandaloneError("v2 source closure inventory differs")
    for row in rows:
        if set(row) != {"relative_path", "path", "size_bytes", "sha256", "st_dev"}:
            raise SLatTwoCohortStandaloneError("v2 source row schema differs")
        relative = PurePosixPath(row["relative_path"])
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise SLatTwoCohortStandaloneError("v2 source relative path differs")
        reference = {key: row[key] for key in ("path", "size_bytes", "sha256", "st_dev")}
        actual_path = _validate_ref(base, reference, label=f"v2 source {relative}")
        if actual_path != repository.joinpath(*relative.parts).resolve(strict=True):
            raise SLatTwoCohortStandaloneError("v2 source closure path differs")
    frozen = {
        "active_behavior_contract": EXPECTED_BEHAVIOR_SHA256,
        "frozen_two_cohort_plan": EXPECTED_FREEZE_SHA256,
    }
    for label, digest in frozen.items():
        _validate_ref(base, value[label], label=label)
        if value[label]["sha256"] != digest:
            raise SLatTwoCohortStandaloneError(f"frozen dependency differs: {label}")
    _validate_cfg_identity(value["conditionwise_cfg_identity"])
    upstream = dict(value["upstream_condition_expectation"])
    upstream_semantic = upstream.pop("identity_sha256", None)
    upstream_path = _validate_ref(base, upstream, label="upstream conditioner")
    upstream_value, _ = _read_identity(
        base,
        upstream_path,
        schema="condition_runtime_expectation_v1",
        expected=EXPECTED_UPSTREAM_FILE_SHA256,
    )
    if (
        upstream_semantic != EXPECTED_UPSTREAM_IDENTITY_SHA256
        or upstream_value["identity_sha256"] != upstream_semantic
    ):
        raise SLatTwoCohortStandaloneError("upstream conditioner identity differs")
    if set(value["released"]) != {"config", "raw_checkpoint"}:
        raise SLatTwoCohortStandaloneError("released inventory differs")
    for label, digest in {
        "config": EXPECTED_RELEASED_CONFIG_SHA256,
        "raw_checkpoint": EXPECTED_RELEASED_RAW_SHA256,
    }.items():
        _validate_ref(base, value["released"][label], label=f"released {label}")
        if value["released"][label]["sha256"] != digest:
            raise SLatTwoCohortStandaloneError(f"released {label} differs")
    return value


def _root_path(root: Mapping[str, Any], relative: str) -> Path:
    rel = PurePosixPath(relative)
    if rel.is_absolute() or rel.as_posix() != relative or any(
        part in {"", ".", ".."} for part in rel.parts
    ):
        raise SLatTwoCohortStandaloneError("source relative path is not canonical")
    base = Path(str(root["absolute_realpath"]))
    if base != base.resolve(strict=True) or not base.is_dir() or base.is_symlink():
        raise SLatTwoCohortStandaloneError("source root is not canonical")
    return base.joinpath(*rel.parts)


def _source_ref(base, roots: Mapping[str, Any], reference: Mapping[str, Any], *, label: str):
    if set(reference) != {"root_label", "relative_path", "size_bytes", "sha256", "st_dev"}:
        raise SLatTwoCohortStandaloneError(f"{label} source reference differs")
    root_label = str(reference["root_label"])
    if root_label not in roots:
        raise SLatTwoCohortStandaloneError(f"{label} source root is absent")
    path = _root_path(roots[root_label], str(reference["relative_path"]))
    actual = base.stable_identity(path)
    observed = {
        "path": actual["path"], "size_bytes": actual["size_bytes"],
        "sha256": actual["sha256"], "st_dev": actual["st_dev"],
    }
    expected = {
        "path": str(path.resolve(strict=True)),
        "size_bytes": int(reference["size_bytes"]),
        "sha256": reference["sha256"], "st_dev": int(reference["st_dev"]),
    }
    if observed != expected:
        raise SLatTwoCohortStandaloneError(f"{label} source bytes differ")
    return path


def _validate_schedule(value: Mapping[str, Any], *, nc: int, np_: int) -> None:
    minimum_b = (nc + 2) // 3
    block_count = ((minimum_b + 7) // 8) * 8
    expected_numbers = {
        "Nc": nc, "Np": np_, "B": block_count, "L": 10 * block_count,
        "Sc": 3 * block_count, "Sp": 7 * block_count,
        "sampler_seed": 20260815, "occurrence_width": 4,
    }
    if any(value.get(key) != expected for key, expected in expected_numbers.items()):
        raise SLatTwoCohortStandaloneError("v2 schedule arithmetic differs")
    if value.get("variant_block") != [
        "complete", "complete", "complete", "partial", "partial",
        "partial", "partial", "partial", "partial", "partial",
    ]:
        raise SLatTwoCohortStandaloneError("v2 3:7 variant block differs")
    body = dict(value)
    claimed = body.pop("identity_sha256", None)
    if claimed != hashlib.sha256(_canonical(body)).hexdigest():
        raise SLatTwoCohortStandaloneError("v2 schedule identity differs")
    for key in value:
        if key.endswith("sha256"):
            _sha(value[key], label=f"schedule {key}")


def _join(
    base, path: Path, *, expected_file_sha256: str,
    expected_identity_sha256: str, expected_audit_identity_sha256: str,
) -> dict[str, Any]:
    value, _ = _read_identity(
        base, path, schema=JOIN_ROOT_SCHEMA, expected=expected_file_sha256
    )
    expected_fields = {
        "schema_version", "status", "canonical_encoding", "row_schema_version",
        "rows_file", "row_count", "ordered_row_sha256",
        "ordered_pair_key_lf_sha256", "counts", "source_roots",
        "source_artifacts", "active_behavior_contract_sha256",
        "planning_freeze_receipt_sha256", "runtime_component_expectation_sha256",
        "join_builder_source_closure_sha256", "publication_protocol",
        "complete_audit_file", "pool_counts", "ordered_complete_key_lf_sha256",
        "ordered_partial_key_lf_sha256", "partial_membership_raw_sha256",
        "ordered_physical_token_load_u64be_sha256", "schedule", "identity_sha256",
    }
    if (
        set(value) != expected_fields
        or value["status"] != "complete"
        or value["canonical_encoding"] != CANONICAL_ENCODING
        or value["row_schema_version"] != JOIN_ROW_SCHEMA
        or value["identity_sha256"] != expected_identity_sha256
        or value["publication_protocol"]
        != "same-fs-fsync-audit-and-rows-root-last-renameat2-noreplace-parent-fsync-v2"
    ):
        raise SLatTwoCohortStandaloneError("v2 completed join literals differ")
    roots = value["source_roots"]
    if not isinstance(roots, Mapping) or set(roots) != {
        "join", "repository", "raw", "geometry", "latent", "surface",
        "base_index", "science_receipt_parent",
    }:
        raise SLatTwoCohortStandaloneError("v2 source root inventory differs")
    for label, root in roots.items():
        if not isinstance(root, Mapping) or set(root) != {"absolute_realpath", "st_dev"}:
            raise SLatTwoCohortStandaloneError(f"v2 source root differs: {label}")
        root_path = Path(str(root["absolute_realpath"]))
        if (
            root_path != root_path.resolve(strict=True)
            or root_path.is_symlink() or not root_path.is_dir()
            or int(os.stat(root_path, follow_symlinks=False).st_dev) != int(root["st_dev"])
        ):
            raise SLatTwoCohortStandaloneError(f"v2 source root identity differs: {label}")
    if Path(roots["join"]["absolute_realpath"]) != path.parent:
        raise SLatTwoCohortStandaloneError("v2 join source root differs")
    rows = value["rows_file"]
    if not isinstance(rows, Mapping) or set(rows) != {"relative_path", "size_bytes", "sha256"}:
        raise SLatTwoCohortStandaloneError("v2 rows reference differs")
    rows_path = _root_path(roots["join"], str(rows["relative_path"]))
    rows_identity = base.stable_identity(rows_path)
    if (
        rows_identity["size_bytes"] != int(rows["size_bytes"])
        or rows_identity["sha256"] != rows["sha256"]
        or rows["sha256"] != value["ordered_row_sha256"]
        or int(value["row_count"]) <= 0
    ):
        raise SLatTwoCohortStandaloneError("v2 rows bytes/count differ")
    pools = value["pool_counts"]
    if (
        not isinstance(pools, Mapping)
        or set(pools) != {"candidate", "rejected", "complete", "partial"}
        or int(pools["candidate"]) != EXPECTED_COMPLETE_CANDIDATES
        or int(pools["complete"]) != int(value["row_count"])
        or int(pools["candidate"]) != int(pools["complete"]) + int(pools["rejected"])
        or int(pools["partial"]) != EXPECTED_PARTIAL_CANDIDATES
    ):
        raise SLatTwoCohortStandaloneError("v2 pool counts differ")
    _validate_schedule(value["schedule"], nc=int(pools["complete"]), np_=int(pools["partial"]))
    audit = value["complete_audit_file"]
    if not isinstance(audit, Mapping) or set(audit) != {
        "relative_path", "size_bytes", "sha256", "st_dev", "identity_sha256"
    }:
        raise SLatTwoCohortStandaloneError("v2 complete audit reference differs")
    audit_path = _root_path(roots["join"], str(audit["relative_path"]))
    audit_value, audit_identity = _read_identity(
        base, audit_path, schema=AUDIT_ROOT_SCHEMA, expected=audit["sha256"]
    )
    if (
        audit_identity["size_bytes"] != int(audit["size_bytes"])
        or audit_identity["st_dev"] != int(audit["st_dev"])
        or audit_value["identity_sha256"] != expected_audit_identity_sha256
        or audit["identity_sha256"] != expected_audit_identity_sha256
    ):
        raise SLatTwoCohortStandaloneError("v2 complete audit identity differs")
    artifacts = value["source_artifacts"]
    if not isinstance(artifacts, Mapping) or set(artifacts) != {
        "complete_audit", "legacy_science_receipt", "base_manifest",
        "base_records", "latent_snapshot", "surface", "geometry",
    }:
        raise SLatTwoCohortStandaloneError("v2 source artifact inventory differs")
    for label, reference in artifacts.items():
        _source_ref(base, roots, reference, label=label)
    if value["active_behavior_contract_sha256"] != EXPECTED_BEHAVIOR_SHA256:
        raise SLatTwoCohortStandaloneError("v2 join behavior binding differs")
    if value["planning_freeze_receipt_sha256"] != EXPECTED_FREEZE_SHA256:
        raise SLatTwoCohortStandaloneError("v2 join plan binding differs")
    return value


def _profiles() -> dict[str, dict[str, Any]]:
    return {
        "artifact_test": {"requires_cuda": False, "world_size": 1,
            "physical_gpu_ids": [], "batch_size_per_gpu": 1, "batch_split": 1},
        "gpu0_smoke": {"requires_cuda": True, "world_size": 1,
            "physical_gpu_ids": [0], "batch_size_per_gpu": 1, "batch_split": 1},
        "production": {"requires_cuda": True, "world_size": 4,
            "physical_gpu_ids": [4, 5, 6, 7], "batch_size_per_gpu": 4,
            "batch_split": 2},
    }


def _frozen_recipe(
    base, *, config: Mapping[str, Any], marker: Mapping[str, Any],
    component: Mapping[str, Any], join: Mapping[str, Any], profiles: Mapping[str, Any],
) -> None:
    if _canonical(dict(profiles)) != _canonical(_profiles()):
        raise SLatTwoCohortStandaloneError("v2 execution profiles differ")
    profile = str(marker["execution_profile"])
    if profile not in {"production", "gpu0_smoke"}:
        raise SLatTwoCohortStandaloneError("v2 training profile differs")
    released_payload, _ = base.stable_payload(component["released"]["config"]["path"])
    upstream_ref = dict(component["upstream_condition_expectation"])
    upstream_ref.pop("identity_sha256")
    upstream_payload, _ = base.stable_payload(upstream_ref["path"])
    released = json.loads(released_payload.decode("utf-8"))
    upstream = json.loads(upstream_payload.decode("utf-8"))
    model_args = dict(released["args"])
    surface = {
        "tau_cells": 4.0, "use_distance": True, "use_direction": True,
        "use_normal": True, "use_projected_distance": False,
        "normal_orientation": "raw_winding",
        "allowed_runtime_grid_resolutions": [64],
        "allow_runtime_grid_override": False,
    }
    model_args.update({
        "image_attn_mode": "proj_sdf_control",
        "surface_field_hidden_channels": 256,
        "surface_field_initialization_seed": 3407,
        "surface_interaction_control": {
            "use_usdf_embedding": True, "use_source_to_target_direction": True,
            "use_nearby_surface_normal": True,
            "use_interaction_type_embedding": False,
            "num_interaction_types": 16, "generic_interaction_type_id": 0,
        },
        "surface_field_control": surface,
        "slat_occlusion_capability": "masked_dual_null_v1",
        "slat_occlusion_contract_sha256": marker["semantic_topology_sha256"],
        "cfg_conditioning_mode": "all_conditions",
    })
    production = profile == "production"
    dataset_args = config.get("dataset", {}).get("args", {})
    probe = dataset_args.get("gpu0_probe_sequence")
    if production:
        if probe != [] or dataset_args.get("probe_override_algorithm") is not None:
            raise SLatTwoCohortStandaloneError("production contains GPU0 probe override")
    else:
        if (
            not isinstance(probe, list) or len(probe) != 2
            or [row.get("step") for row in probe] != [1, 2]
            or [row.get("variant") for row in probe] != ["partial", "complete"]
            or probe[0].get("selection_category") != "shared_complete_partial"
            or probe[1].get("selection_category") not in {
                "zero_visible_complete_only", "below_10pct_complete_only",
                "lowest_nonzero_visible_complete_only",
            }
            or dataset_args.get("probe_override_algorithm")
            != "stable-front-listed-logical-indices-preserve-relative-order-v1"
        ):
            raise SLatTwoCohortStandaloneError("GPU0 representative sequence differs")
    batch = 4 if production else 1
    split = 2 if production else 1
    final_path = str(Path(marker["final_runtime_path"]).resolve(strict=True))
    topology_path = str(Path(marker["semantic_topology_path"]).resolve(strict=True))
    expected = {
        "_comment": (
            "CUSTOM(SLAT-TWO-COHORT): exact epoch-aware 3:7 complete/partial "
            "Shape-SLat training; fixed amodal crop; no crop jitter."
        ),
        "models": {"denoiser": {"name": released["name"], "args": model_args}},
        "dataset": {"name": "ThreeDFrontSLatTwoCohortDataset", "args": {
            "expected_join_identity_sha256": join["identity_sha256"],
            "expected_audit_identity_sha256": join["complete_audit_file"]["identity_sha256"],
            "expected_final_runtime_sha256": marker["final_runtime_sha256"],
            "expected_semantic_topology_sha256": marker["semantic_topology_sha256"],
            "final_runtime_expectation_path": final_path, "max_tokens": 32768,
            "normalization": upstream["released"]["normalization"]["value"],
            "surface_field_control": surface, "generic_interaction_type_id": 0,
            "launch_mode": "training" if production else "gpu0_smoke",
            "gpu0_probe_sequence": probe,
            "probe_override_algorithm": None if production else (
                "stable-front-listed-logical-indices-preserve-relative-order-v1"
            ),
        }},
        "trainer": {"name": "ThreeDFrontSLatOccludedAmodalSparseFlowMatchingCFGTrainer", "args": {
            "max_steps": 1_000_000 if production else 2,
            "batch_size_per_gpu": batch, "batch_split": split,
            "snapshot_batch_size": 1, "snapshot_num_samples": 1,
            "num_workers": 8 if production else 0, "prefetch_data": False,
            "sampler_resume_policy": "strict",
            "optimizer": {"name": "AdamW", "args": {"lr": 2e-5,
                "weight_decay": 0.01, "betas": [0.9, 0.95], "eps": 1e-8}},
            "ema_rate": [0.9999], "mix_precision_mode": "amp",
            "mix_precision_dtype": "bfloat16",
            "elastic": {"name": "LinearMemoryController", "args": {
                "target_ratio": 0.75, "max_mem_ratio_start": 0.25}},
            "grad_clip": {"name": "AdaptiveGradClipper", "args": {
                "max_norm": 1.0, "clip_percentile": 95}},
            "finetune_ckpt": {"denoiser": str(Path(component["released"]["raw_checkpoint"]["path"]).resolve(strict=True))},
            "surface_field_finetune": {
                "mode": "released_proj_to_slat_surface_occlusion_v1",
                "source_config_path": str(Path(component["released"]["config"]["path"]).resolve(strict=True)),
                "source_config_sha256": EXPECTED_RELEASED_CONFIG_SHA256,
                "source_checkpoint_sha256": EXPECTED_RELEASED_RAW_SHA256,
                "checkpoint_kind": "normal", "uniform_wrapper_prefix": "",
                "semantic_topology_path": topology_path,
                "semantic_topology_sha256": marker["semantic_topology_sha256"],
            },
            "image_cond_model": {"name": "SLatOccludedAmodalDinoNafFeatureExtractor", "args": {
                "final_runtime_expectation_path": final_path,
                "expected_final_runtime_sha256": marker["final_runtime_sha256"],
                "expected_join_identity_sha256": join["identity_sha256"],
                "expected_semantic_topology_sha256": marker["semantic_topology_sha256"],
                "image_size": 1024, "grid_resolution": 64, "naf_target_size": 512,
            }, "image_attn_mode": "proj_sdf_control"},
            "i_print": 10, "i_log": 1, "i_sample": -1,
            "i_save": 1000 if production else 1,
            "p_uncond": 0.1 if production else 1.0,
            "cfg_conditioning_mode": "all_conditions",
            "cfg_independent_dropout_probabilities": {
                "image": 0.05 if production else 0.0,
                "surface_usdf": 0.05 if production else 0.0,
                "surface_direction": 0.05 if production else 0.0,
                "surface_normal": 0.05 if production else 0.0,
                "interaction_type": 0.0,
            },
            "paired_training_seed": 20260815,
            "t_schedule": {"name": "uniform", "args": {}},
            "sigma_min": 1e-5, "run_projection_test": False,
        }},
    }
    observed = {key: value for key, value in config.items() if key != CONFIG_IDENTITY_KEY}
    if _canonical(observed) != _canonical(expected):
        raise SLatTwoCohortStandaloneError("v2 config differs from frozen recipe")


def verify_materialized_launch(
    *, config_path: str | Path, data_root: str | Path,
    repository_root: str | Path, num_gpus: int, use_wandb: bool = False,
    wandb_resume: str = "allow", wandb_id: str = "",
    wandb_project: str = "", wandb_entity: str = "",
) -> dict[str, Any]:
    """Authenticate v2 without importing Pixal3D/Torch/CUDA code."""
    repository = Path(repository_root).resolve(strict=True)
    base = _load_v1_stdlib(repository)
    config_payload, config_identity = base.stable_payload(config_path)
    try:
        config = json.loads(config_payload.decode("utf-8"))
    except Exception as exc:
        raise SLatTwoCohortStandaloneError("cannot parse v2 config") from exc
    pretty = (json.dumps(config, indent=4, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if not isinstance(config, dict) or pretty != config_payload:
        raise SLatTwoCohortStandaloneError("v2 config canonical bytes differ")
    marker = config.get(CONFIG_IDENTITY_KEY)
    marker_fields = {
        "schema_version", "repository_root", "join_root", "join_identity_sha256",
        "audit_identity_sha256", "component_expectation_path",
        "component_expectation_sha256", "final_runtime_path",
        "final_runtime_sha256", "semantic_topology_path",
        "semantic_topology_sha256", "active_behavior_sha256",
        "planning_freeze_sha256", "environment_file", "execution_profile",
        "conditionwise_cfg_identity",
        "config_preimage_sha256", "identity_sha256",
    }
    if not isinstance(marker, Mapping) or set(marker) != marker_fields or marker.get("schema_version") != LAUNCH_BINDING_SCHEMA:
        raise SLatTwoCohortStandaloneError("v2 config marker differs")
    marker_body = dict(marker)
    claimed = marker_body.pop("identity_sha256")
    if claimed != hashlib.sha256(_canonical(marker_body)).hexdigest():
        raise SLatTwoCohortStandaloneError("v2 marker identity differs")
    normalized = json.loads(config_payload.decode("utf-8"))
    normalized[CONFIG_IDENTITY_KEY]["config_preimage_sha256"] = "0" * 64
    normalized[CONFIG_IDENTITY_KEY].pop("identity_sha256")
    normalized_marker = dict(normalized[CONFIG_IDENTITY_KEY])
    normalized[CONFIG_IDENTITY_KEY]["identity_sha256"] = hashlib.sha256(_canonical(normalized_marker)).hexdigest()
    normalized_payload = (json.dumps(normalized, indent=4, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if hashlib.sha256(normalized_payload).hexdigest() != marker["config_preimage_sha256"]:
        raise SLatTwoCohortStandaloneError("v2 config preimage differs")
    if Path(marker["repository_root"]).resolve(strict=True) != repository:
        raise SLatTwoCohortStandaloneError("v2 repository root differs")
    joined = Path(data_root).resolve(strict=True)
    if Path(marker["join_root"]).resolve(strict=True) != joined:
        raise SLatTwoCohortStandaloneError("v2 data root differs")
    environment_path = _validate_ref(base, marker["environment_file"], label="repository .env")
    if environment_path != (repository / ".env").resolve(strict=True):
        raise SLatTwoCohortStandaloneError("v2 .env path differs")
    if marker["active_behavior_sha256"] != EXPECTED_BEHAVIOR_SHA256 or marker["planning_freeze_sha256"] != EXPECTED_FREEZE_SHA256:
        raise SLatTwoCohortStandaloneError("v2 frozen marker roots differ")
    profile_name = marker["execution_profile"]
    marker_cfg_identity = _validate_cfg_identity(
        marker["conditionwise_cfg_identity"], profile=profile_name
    )
    final, _ = _read_identity(base, marker["final_runtime_path"], schema=FINAL_RUNTIME_SCHEMA, expected=marker["final_runtime_sha256"])
    if set(final) != {
        "schema_version", "canonical_encoding", "component_expectation",
        "completed_join_manifest", "schedule_identity_sha256",
        "audit_identity_sha256", "execution_profiles", "identity_sha256",
        "conditionwise_cfg_identity",
    } or final["canonical_encoding"] != CANONICAL_ENCODING:
        raise SLatTwoCohortStandaloneError("v2 final runtime differs")
    component_ref = dict(final["component_expectation"])
    component_semantic = component_ref.pop("identity_sha256")
    component_path = _validate_ref(base, component_ref, label="v2 component")
    if component_path != Path(marker["component_expectation_path"]).resolve(strict=True) or component_ref["sha256"] != marker["component_expectation_sha256"]:
        raise SLatTwoCohortStandaloneError("v2 component marker binding differs")
    component = _component(base, component_path, component_ref["sha256"], repository)
    if component["identity_sha256"] != component_semantic:
        raise SLatTwoCohortStandaloneError("v2 component semantic binding differs")
    production_cfg_identity = _validate_cfg_identity(
        final["conditionwise_cfg_identity"], profile="production"
    )
    if (
        production_cfg_identity != component["conditionwise_cfg_identity"]
        or (
            profile_name == "production"
            and production_cfg_identity != marker_cfg_identity
        )
    ):
        raise SLatTwoCohortStandaloneError("v2 CFG DAG binding differs")
    join_ref = dict(final["completed_join_manifest"])
    join_semantic = join_ref.pop("identity_sha256")
    join_path = _validate_ref(base, join_ref, label="v2 join")
    if join_path.parent != joined:
        raise SLatTwoCohortStandaloneError("v2 join/data path differs")
    join = _join(
        base, join_path, expected_file_sha256=join_ref["sha256"],
        expected_identity_sha256=marker["join_identity_sha256"],
        expected_audit_identity_sha256=marker["audit_identity_sha256"],
    )
    if (
        join["identity_sha256"] != join_semantic
        or join["runtime_component_expectation_sha256"] != component_ref["sha256"]
        or join["complete_audit_file"]["identity_sha256"] != final["audit_identity_sha256"]
        or join["schedule"]["identity_sha256"] != final["schedule_identity_sha256"]
    ):
        raise SLatTwoCohortStandaloneError("v2 join DAG binding differs")
    closure_digest = hashlib.sha256(_canonical(component["active_source_closure"])).hexdigest()
    if join["join_builder_source_closure_sha256"] != closure_digest:
        raise SLatTwoCohortStandaloneError("v2 builder/source closure differs")
    try:
        topology = base._validate_topology(
            Path(marker["semantic_topology_path"]), marker["semantic_topology_sha256"]
        )
    except Exception as exc:
        raise SLatTwoCohortStandaloneError(str(exc)) from exc
    semantics = topology["dependency_semantic_identities"]
    if semantics.get("completed_join") != join["identity_sha256"] or semantics.get("final_runtime") != final["identity_sha256"]:
        raise SLatTwoCohortStandaloneError("v2 topology DAG binding differs")
    if topology.get("conditionwise_cfg_identity") != production_cfg_identity:
        raise SLatTwoCohortStandaloneError("v2 topology CFG binding differs")
    _frozen_recipe(base, config=config, marker=marker, component=component, join=join, profiles=final["execution_profiles"])
    profile = final["execution_profiles"].get(profile_name)
    if not isinstance(profile, Mapping) or int(profile["world_size"]) != int(num_gpus):
        raise SLatTwoCohortStandaloneError("v2 execution topology differs")
    try:
        visible = [int(item.strip()) for item in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if item.strip()]
    except ValueError as exc:
        raise SLatTwoCohortStandaloneError("CUDA_VISIBLE_DEVICES is not numeric") from exc
    if profile["requires_cuda"] and visible != profile["physical_gpu_ids"]:
        raise SLatTwoCohortStandaloneError("v2 physical GPU profile differs")
    if profile_name == "production":
        fresh = wandb_resume == "never" and not wandb_id
        resume = wandb_resume == "must" and bool(wandb_id)
        if not use_wandb or not (fresh or resume) or not wandb_project or not wandb_entity:
            raise SLatTwoCohortStandaloneError("production W&B lineage differs")
    return {
        "schema_version": LAUNCH_BINDING_SCHEMA,
        "config_path": str(Path(config_path).resolve(strict=True)),
        "config_sha256": config_identity["sha256"],
        "identity_sha256": claimed,
        "runtime_identity_sha256": final["identity_sha256"],
        "join_identity_sha256": join["identity_sha256"],
        "audit_identity_sha256": final["audit_identity_sha256"],
        "schedule_identity_sha256": final["schedule_identity_sha256"],
        "semantic_topology_sha256": marker["semantic_topology_sha256"],
        "conditionwise_cfg_identity": marker["conditionwise_cfg_identity"],
        "execution_profile": profile_name,
    }


__all__ = [
    "CONFIG_IDENTITY_KEY", "SOURCE_SEEDS", "SLatTwoCohortStandaloneError",
    "verify_materialized_launch",
]
