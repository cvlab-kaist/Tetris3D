"""Fail-closed launch binding for exact complete/partial fixed-grid training."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping

from ..inference.atomic_io import (
    atomic_write_bytes_noreplace,
    read_stable_regular_file,
)
from ..inference.dino_features import (
    occluded_amodal_local_dino_runtime_identity,
)
from .fixed_grid_complete_partial import (
    INPUT_MIX_CONTRACT_SHA256,
    SAMPLER_EPOCH_CONTRACT_SHA256,
    canonical_json_line,
    canonical_sha256,
    input_mix_contract,
    sampler_epoch_contract,
)
from .fixed_grid_occluded_amodal import (
    augmentation_contract,
    conditioning_contract,
    sha256_canonical_json,
)
from .fixed_grid_training_provenance import fixed_grid_source_identity
from .occluded_amodal_training_provenance import stable_file_identity


MATERIALIZATION_KEY = "_fixed_grid_complete_partial_materialization"
MATERIALIZATION_SCHEMA = "fixed-grid-complete-partial-materialization-v1"
CONFIG_SEAL_SCHEMA = "fixed-grid-complete-partial-config-seal-v1"
WANDB_IDENTITY_SCHEMA = "fixed-grid-complete-partial-wandb-identity-v1"
WANDB_IDENTITY_FILENAME = "paired_wandb_identity.json"
_WANDB_IDENTITY_KEYS = {
    "schema_version",
    "materialization_identity_sha256",
    "config_sha256",
    "output_dir",
    "entity",
    "project",
    "run_id",
    "identity_sha256",
}

APPROVED_SOURCE_CHECKPOINT_SHA256 = (
    "0343dc3bd188f7e267efc955d9e74f36ec349bdfb8d02162e4ad5d2047542cd0"
)
APPROVED_SOURCE_CHECKPOINT_SIZE_BYTES = 5_833_246_337
APPROVED_SOURCE_CHECKPOINT_STATE_KEY_COUNT = 1_031
APPROVED_SOURCE_CHECKPOINT_TOPOLOGY_SHA256 = (
    "ef0c1a30f77f782aaaf4f4738456f668b9e13ff3be7d8eaf3a2c13c96fe1ac35"
)

_FILE_KEYS = {"path", "size_bytes", "sha256"}
_CHECKPOINT_KEYS = _FILE_KEYS | {
    "serialization",
    "state_key_count",
    "adapter_block_count",
    "depth_block_count",
    "occupancy_key_count",
    "occlusion_null_key_count",
    "topology_signature_sha256",
}
_RECEIPT_KEYS = {
    "path",
    "size_bytes",
    "receipt_file_sha256",
    "receipt_identity_sha256",
    "filter_identity_sha256",
    "base_record_count",
    "science_eligible_pair_count",
    "alignment_drop_pair_count",
    "selected_pair_count",
    "logical_sample_count",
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
    "dataloader_drop_last",
    "complete_fraction_numerator",
    "complete_fraction_denominator",
    "complete_variant_weight",
    "partial_variant_weight",
    "depth_band_radius",
    "use_rayfill",
    "use_depth",
    "use_occupancy",
    "depth_feature_mode",
    "occlusion_null_capability",
    "occlusion_feature_mode",
    "source_checkpoint_role",
}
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
    "input_mix_contract",
    "input_mix_contract_sha256",
    "sampler_epoch_contract",
    "sampler_epoch_contract_sha256",
    "source_code_identity",
    "training_contract",
    "materialization_identity_sha256",
}


def paired_wandb_identity_path(output_dir: str | Path) -> Path:
    """Return the per-run atomic W&B identity path."""
    return Path(output_dir).expanduser().resolve() / WANDB_IDENTITY_FILENAME


def validate_paired_wandb_identity(
    value: Mapping[str, Any],
    *,
    materialization_identity_sha256: str | None = None,
    config_sha256: str | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate one exact, self-hashed paired W&B identity document."""
    if not isinstance(value, Mapping) or set(value) != _WANDB_IDENTITY_KEYS:
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B identity exact-key mismatch"
        )
    document = dict(value)
    unsigned = dict(document)
    identity_sha256 = unsigned.pop("identity_sha256")
    if (
        document["schema_version"] != WANDB_IDENTITY_SCHEMA
        or not all(
            isinstance(document[key], str) and bool(document[key])
            for key in (
                "materialization_identity_sha256",
                "config_sha256",
                "output_dir",
                "entity",
                "project",
                "run_id",
            )
        )
        or not _is_sha256(document["materialization_identity_sha256"])
        or not _is_sha256(document["config_sha256"])
        or not _is_sha256(identity_sha256)
        or canonical_sha256(unsigned) != identity_sha256
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B identity content/hash mismatch"
        )
    expected_output = (
        str(Path(output_dir).expanduser().resolve())
        if output_dir is not None
        else None
    )
    if (
        materialization_identity_sha256 is not None
        and document["materialization_identity_sha256"]
        != materialization_identity_sha256
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B materialization identity mismatch"
        )
    if (
        config_sha256 is not None
        and document["config_sha256"] != config_sha256
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B config identity mismatch"
        )
    if expected_output is not None and document["output_dir"] != expected_output:
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B output directory mismatch"
        )
    return copy.deepcopy(document)


def build_paired_wandb_identity(
    *,
    output_dir: str | Path,
    materialization_identity_sha256: str,
    config_sha256: str,
    entity: str,
    project: str,
    run_id: str,
) -> dict[str, Any]:
    """Build one canonical W&B identity for publication or CPU regression."""
    unsigned = {
        "schema_version": WANDB_IDENTITY_SCHEMA,
        "materialization_identity_sha256": materialization_identity_sha256,
        "config_sha256": config_sha256,
        "output_dir": str(Path(output_dir).expanduser().resolve()),
        "entity": entity,
        "project": project,
        "run_id": run_id,
    }
    document = dict(unsigned)
    document["identity_sha256"] = canonical_sha256(unsigned)
    return validate_paired_wandb_identity(
        document,
        materialization_identity_sha256=materialization_identity_sha256,
        config_sha256=config_sha256,
        output_dir=output_dir,
    )


def publish_paired_wandb_identity(
    *,
    output_dir: str | Path,
    materialization: Mapping[str, Any],
    config_sha256: str,
    entity: str,
    project: str,
    run_id: str,
) -> dict[str, Any]:
    """Atomically publish the actual new W&B identity without replacement."""
    validated_materialization = _validate_materialization(materialization)
    document = build_paired_wandb_identity(
        output_dir=output_dir,
        materialization_identity_sha256=validated_materialization[
            "materialization_identity_sha256"
        ],
        config_sha256=config_sha256,
        entity=entity,
        project=project,
        run_id=run_id,
    )
    try:
        atomic_write_bytes_noreplace(
            paired_wandb_identity_path(output_dir),
            canonical_json_line(document),
        )
    except FileExistsError as exc:
        raise FixedGridCompletePartialProvenanceError(
            "refusing to replace an existing paired W&B identity"
        ) from exc
    return document


def read_paired_wandb_identity(
    *,
    output_dir: str | Path,
    materialization_identity_sha256: str,
    config_sha256: str,
) -> dict[str, Any]:
    """Read and authenticate the original W&B identity for strict resume."""
    snapshot = read_stable_regular_file(paired_wandb_identity_path(output_dir))
    try:
        document = json.loads(snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B identity is not UTF-8 JSON"
        ) from exc
    validated = validate_paired_wandb_identity(
        document,
        materialization_identity_sha256=materialization_identity_sha256,
        config_sha256=config_sha256,
        output_dir=output_dir,
    )
    if snapshot.payload != canonical_json_line(validated):
        raise FixedGridCompletePartialProvenanceError(
            "paired W&B identity is not canonical"
        )
    return validated


def validate_paired_wandb_resume_cli(
    *,
    output_dir: str | Path,
    materialization_identity_sha256: str,
    config_sha256: str,
    entity: str,
    project: str,
    run_id: str,
) -> dict[str, Any]:
    """Require strict-resume CLI identity to equal the sealed original."""
    original = read_paired_wandb_identity(
        output_dir=output_dir,
        materialization_identity_sha256=materialization_identity_sha256,
        config_sha256=config_sha256,
    )
    if (
        entity != original["entity"]
        or project != original["project"]
        or run_id != original["run_id"]
    ):
        raise FixedGridCompletePartialProvenanceError(
            "strict resume W&B entity/project/run ID differs from original"
        )
    return original
_SEAL_KEYS = {
    "schema_version",
    "config_path",
    "config_size_bytes",
    "config_sha256",
    "materialization_identity_sha256",
    "seal_identity_sha256",
}


class FixedGridCompletePartialProvenanceError(RuntimeError):
    """Raised before CUDA/W&B when any sealed paired launch input drifts."""


def checkpoint_topology_signature(state: Mapping[str, object]) -> str:
    """Hash the exact sorted checkpoint key/dtype/shape ABI.

    Tensor payload identity is owned by the full-file SHA above; this digest is
    a human-auditable secondary guard that explains a topology rejection even
    when a different checkpoint happens to preserve coarse suffix counts.
    """
    if not isinstance(state, Mapping) or any(
        not isinstance(key, str) for key in state
    ):
        raise FixedGridCompletePartialProvenanceError(
            "checkpoint state must be string-keyed"
        )
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key]
        if not hasattr(tensor, "dtype") or not hasattr(tensor, "shape"):
            raise FixedGridCompletePartialProvenanceError(
                f"checkpoint value is not tensor-like: {key}"
            )
        digest.update(
            canonical_json_line(
                {
                    "key": key,
                    "dtype": str(tensor.dtype),
                    "shape": list(tensor.shape),
                }
            )
        )
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FixedGridCompletePartialProvenanceError(
            f"{name} must be an integer >= {minimum}"
        )
    return value


def validate_population_scope(
    *,
    manifest_record_count: int,
    receipt_record_count: int,
    audit_mode: bool,
) -> None:
    manifest_count = _integer(
        manifest_record_count, "manifest record_count", minimum=1
    )
    receipt_count = _integer(
        receipt_record_count, "receipt base_record_count", minimum=1
    )
    if receipt_count > manifest_count or (
        not audit_mode and receipt_count != manifest_count
    ):
        raise FixedGridCompletePartialProvenanceError(
            "bounded paired receipt is audit-only; production requires the "
            "full manifest record_count"
        )


def _validate_file(value: object, *, checkpoint: bool = False) -> Mapping[str, Any]:
    keys = _CHECKPOINT_KEYS if checkpoint else _FILE_KEYS
    if not isinstance(value, Mapping) or set(value) != keys:
        raise FixedGridCompletePartialProvenanceError(
            "bound file identity exact-key mismatch"
        )
    if not isinstance(value["path"], str) or not value["path"]:
        raise FixedGridCompletePartialProvenanceError("bound path is invalid")
    _integer(value["size_bytes"], "size_bytes", minimum=1)
    if not _is_sha256(value["sha256"]):
        raise FixedGridCompletePartialProvenanceError("bound SHA is invalid")
    if checkpoint:
        for key in _CHECKPOINT_KEYS - _FILE_KEYS - {
            "serialization",
            "topology_signature_sha256",
        }:
            _integer(value[key], key)
        if value["serialization"] not in {"safetensors", "torch-weights-only"}:
            raise FixedGridCompletePartialProvenanceError(
                "unsupported checkpoint serialization"
            )
        if not _is_sha256(value["topology_signature_sha256"]):
            raise FixedGridCompletePartialProvenanceError(
                "checkpoint topology signature is invalid"
            )
    return value


def build_materialization(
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
    """Build the self-hashed, exact-key paired launch object."""
    unsigned = {
        "schema_version": MATERIALIZATION_SCHEMA,
        "template": dict(template),
        "dataset_root": dataset_root,
        "base_manifest_sha256": base_manifest_sha256,
        "filter_receipt": dict(filter_receipt),
        "source_checkpoint": dict(source_checkpoint),
        "online_dino_runtime_identity": dict(online_dino_runtime_identity),
        "online_dino_runtime_identity_sha256": canonical_sha256(
            online_dino_runtime_identity
        ),
        "conditioning_contract": conditioning_contract(),
        "conditioning_contract_sha256": sha256_canonical_json(
            conditioning_contract()
        ),
        "augmentation_contract": dict(augmentation),
        "augmentation_contract_sha256": sha256_canonical_json(augmentation),
        "input_mix_contract": input_mix_contract(),
        "input_mix_contract_sha256": INPUT_MIX_CONTRACT_SHA256,
        "sampler_epoch_contract": sampler_epoch_contract(),
        "sampler_epoch_contract_sha256": SAMPLER_EPOCH_CONTRACT_SHA256,
        "source_code_identity": dict(source_code_identity),
        "training_contract": dict(training_contract),
    }
    result = dict(unsigned)
    result["materialization_identity_sha256"] = canonical_sha256(unsigned)
    return result


def _validate_materialization(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != _MATERIALIZATION_KEYS:
        raise FixedGridCompletePartialProvenanceError(
            "paired materialization exact-key mismatch"
        )
    unsigned = dict(value)
    identity = unsigned.pop("materialization_identity_sha256")
    if (
        value["schema_version"] != MATERIALIZATION_SCHEMA
        or not _is_sha256(identity)
        or canonical_sha256(unsigned) != identity
        or not _is_sha256(value["base_manifest_sha256"])
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired materialization identity mismatch"
        )
    _validate_file(value["template"])
    _validate_file(value["source_checkpoint"], checkpoint=True)
    source = value["source_checkpoint"]
    if (
        source["sha256"] != APPROVED_SOURCE_CHECKPOINT_SHA256
        or source["size_bytes"]
        != APPROVED_SOURCE_CHECKPOINT_SIZE_BYTES
        or source["state_key_count"]
        != APPROVED_SOURCE_CHECKPOINT_STATE_KEY_COUNT
        or source["topology_signature_sha256"]
        != APPROVED_SOURCE_CHECKPOINT_TOPOLOGY_SHA256
        or source["serialization"] != "torch-weights-only"
    ):
        raise FixedGridCompletePartialProvenanceError(
            "source checkpoint is not the approved RAW O1 step-18K content"
        )
    receipt = value["filter_receipt"]
    if not isinstance(receipt, Mapping) or set(receipt) != _RECEIPT_KEYS:
        raise FixedGridCompletePartialProvenanceError(
            "paired receipt binding exact-key mismatch"
        )
    if not isinstance(receipt["path"], str) or not receipt["path"]:
        raise FixedGridCompletePartialProvenanceError("receipt path is invalid")
    _integer(receipt["size_bytes"], "receipt size", minimum=1)
    for key in (
        "receipt_file_sha256",
        "receipt_identity_sha256",
        "filter_identity_sha256",
    ):
        if not _is_sha256(receipt[key]):
            raise FixedGridCompletePartialProvenanceError(
                f"receipt {key} is invalid"
            )
    for key in _RECEIPT_KEYS - {
        "path",
        "size_bytes",
        "receipt_file_sha256",
        "receipt_identity_sha256",
        "filter_identity_sha256",
    }:
        _integer(receipt[key], key)
    if (
        receipt["selected_pair_count"] % 8
        or receipt["logical_sample_count"]
        != 2 * receipt["selected_pair_count"]
        or receipt["alignment_drop_pair_count"]
        != receipt["science_eligible_pair_count"] % 8
    ):
        raise FixedGridCompletePartialProvenanceError(
            "receipt alignment/count contract mismatch"
        )
    augmentation_value = value["augmentation_contract"]
    if not isinstance(augmentation_value, Mapping):
        raise FixedGridCompletePartialProvenanceError(
            "paired augmentation contract must be a mapping"
        )
    expected_augmentation = augmentation_contract(
        enabled=False,
        probability_numerator=0,
        probability_denominator=1,
        launch_seed=augmentation_value.get("launch_seed"),
    )
    if (
        value["augmentation_contract"] != expected_augmentation
        or value["augmentation_contract_sha256"]
        != sha256_canonical_json(expected_augmentation)
        or value["conditioning_contract"] != conditioning_contract()
        or value["conditioning_contract_sha256"]
        != sha256_canonical_json(conditioning_contract())
        or value["input_mix_contract"] != input_mix_contract()
        or value["input_mix_contract_sha256"] != INPUT_MIX_CONTRACT_SHA256
        or value["sampler_epoch_contract"] != sampler_epoch_contract()
        or value["sampler_epoch_contract_sha256"]
        != SAMPLER_EPOCH_CONTRACT_SHA256
        or value["online_dino_runtime_identity_sha256"]
        != canonical_sha256(value["online_dino_runtime_identity"])
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired runtime contract digest mismatch"
        )
    training = value["training_contract"]
    if not isinstance(training, Mapping) or set(training) != _TRAINING_KEYS:
        raise FixedGridCompletePartialProvenanceError(
            "paired training contract exact-key mismatch"
        )
    for key in (
        "num_gpus",
        "batch_size_per_gpu",
        "batch_split",
        "global_batch_size",
        "max_steps",
        "save_interval",
        "complete_fraction_numerator",
        "complete_fraction_denominator",
        "complete_variant_weight",
        "partial_variant_weight",
    ):
        _integer(training[key], key, minimum=1)
    _integer(training["num_workers"], "num_workers")
    if (
        training["num_gpus"] != 4
        or training["batch_size_per_gpu"] != 4
        or training["batch_split"] != 1
        or training["global_batch_size"] != 16
        or training["save_interval"] != 1000
        or training["sampler_resume_policy"] != "strict"
        or training["prefetch_data"] is not False
        or training["dataloader_drop_last"] is not True
        or training["complete_fraction_numerator"]
        != training["complete_variant_weight"]
        or training["complete_fraction_denominator"]
        != (
            training["complete_variant_weight"]
            + training["partial_variant_weight"]
        )
        or training["depth_band_radius"] != 1
        or training["use_rayfill"] is not True
        or training["use_depth"] is not True
        or training["use_occupancy"] is not True
        or training["depth_feature_mode"] != "embedding"
        or training["occlusion_null_capability"] != "masked_null_mix_v3"
        or training["occlusion_feature_mode"] != "masked_null_mix"
        or training["source_checkpoint_role"] != "model_only_warm_start"
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired training contract differs from approved recipe"
        )
    return value


def _seal_path(config_path: Path) -> Path:
    return config_path.with_name(config_path.name + ".seal.json")


def publish_config_seal(config_path: str | Path) -> Path:
    """Publish a detached config SHA without replacing foreign bytes."""
    path = Path(config_path).expanduser().resolve(strict=True)
    snapshot = read_stable_regular_file(path)
    document = json.loads(snapshot.payload.decode("utf-8"))
    materialization = _validate_materialization(
        document.get(MATERIALIZATION_KEY)
    )
    unsigned = {
        "schema_version": CONFIG_SEAL_SCHEMA,
        "config_path": str(path),
        "config_size_bytes": snapshot.size_bytes,
        "config_sha256": snapshot.sha256,
        "materialization_identity_sha256": materialization[
            "materialization_identity_sha256"
        ],
    }
    seal = dict(unsigned)
    seal["seal_identity_sha256"] = canonical_sha256(unsigned)
    payload = canonical_json_line(seal)
    destination = _seal_path(path)
    try:
        atomic_write_bytes_noreplace(destination, payload)
    except FileExistsError:
        if read_stable_regular_file(destination).payload != payload:
            raise FixedGridCompletePartialProvenanceError(
                "existing paired config seal has another identity"
            )
    return destination


def validate_training_launch(
    *,
    config_path: str | Path,
    config_snapshot,
    config: Mapping[str, Any],
    data_dir: str | Path,
    repository_root: str | Path,
    num_gpus: int,
    audit_mode: bool = False,
    use_wandb: bool | None = None,
    wandb_resume: str | None = None,
    wandb_id: str | None = None,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    output_dir: str | Path | None = None,
) -> Mapping[str, Any] | None:
    """Authenticate the opt-in paired route before output/CUDA/W&B mutation."""
    value = config.get(MATERIALIZATION_KEY)
    if value is None:
        return None
    if not isinstance(audit_mode, bool):
        raise FixedGridCompletePartialProvenanceError(
            "audit_mode must be bool"
        )
    if not audit_mode:
        if use_wandb is not True:
            raise FixedGridCompletePartialProvenanceError(
                "paired production training requires W&B"
            )
        if wandb_resume not in {"never", "must"}:
            raise FixedGridCompletePartialProvenanceError(
                "paired W&B policy must be never (new) or must (resume)"
            )
        if (
            (wandb_resume == "never" and bool(wandb_id))
            or (wandb_resume == "must" and not bool(wandb_id))
        ):
            raise FixedGridCompletePartialProvenanceError(
                "paired W&B ID/resume policy mismatch"
            )
        if not isinstance(wandb_project, str) or not wandb_project:
            raise FixedGridCompletePartialProvenanceError(
                "paired production requires an explicit W&B project"
            )
        if output_dir is None:
            raise FixedGridCompletePartialProvenanceError(
                "paired production requires an explicit output directory"
            )
        if wandb_resume == "must" and (
            not isinstance(wandb_entity, str) or not wandb_entity
        ):
            raise FixedGridCompletePartialProvenanceError(
                "paired strict resume requires the original W&B entity"
            )
    materialization = _validate_materialization(value)
    path = Path(config_path).expanduser().resolve(strict=True)
    seal_snapshot = read_stable_regular_file(_seal_path(path))
    seal = json.loads(seal_snapshot.payload.decode("utf-8"))
    if not isinstance(seal, Mapping) or set(seal) != _SEAL_KEYS:
        raise FixedGridCompletePartialProvenanceError(
            "paired config seal exact-key mismatch"
        )
    unsigned_seal = dict(seal)
    seal_identity = unsigned_seal.pop("seal_identity_sha256")
    if (
        seal["schema_version"] != CONFIG_SEAL_SCHEMA
        or seal["config_path"] != str(path)
        or seal["config_size_bytes"] != config_snapshot.size_bytes
        or seal["config_sha256"] != config_snapshot.sha256
        or seal["materialization_identity_sha256"]
        != materialization["materialization_identity_sha256"]
        or canonical_sha256(unsigned_seal) != seal_identity
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired config/seal identity mismatch"
        )
    if not audit_mode:
        identity_path = paired_wandb_identity_path(output_dir)
        if wandb_resume == "never":
            if identity_path.exists():
                raise FixedGridCompletePartialProvenanceError(
                    "new paired phase already has a sealed W&B identity"
                )
        else:
            validate_paired_wandb_resume_cli(
                output_dir=output_dir,
                materialization_identity_sha256=materialization[
                    "materialization_identity_sha256"
                ],
                config_sha256=config_snapshot.sha256,
                entity=wandb_entity,
                project=wandb_project,
                run_id=wandb_id,
            )
    root = Path(repository_root).expanduser().resolve(strict=True)
    if fixed_grid_source_identity(root) != materialization["source_code_identity"]:
        raise FixedGridCompletePartialProvenanceError(
            "paired executable source changed after materialization"
        )
    dataset_root = Path(materialization["dataset_root"]).resolve(strict=True)
    if Path(data_dir).expanduser().resolve(strict=True) != dataset_root:
        raise FixedGridCompletePartialProvenanceError(
            "CLI data_dir differs from paired materialization"
        )
    manifest_snapshot = read_stable_regular_file(
        dataset_root / "manifest.json"
    )
    if manifest_snapshot.sha256 != materialization["base_manifest_sha256"]:
        raise FixedGridCompletePartialProvenanceError("base manifest SHA drifted")
    try:
        manifest = json.loads(manifest_snapshot.payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FixedGridCompletePartialProvenanceError(
            "base manifest is not UTF-8 JSON"
        ) from exc
    if not isinstance(manifest, Mapping):
        raise FixedGridCompletePartialProvenanceError(
            "base manifest must be an object"
        )
    manifest_record_count = _integer(
        manifest.get("record_count"), "manifest record_count", minimum=1
    )
    records_filename = manifest.get("records_filename")
    if (
        not isinstance(records_filename, str)
        or not records_filename
        or Path(records_filename).name != records_filename
    ):
        raise FixedGridCompletePartialProvenanceError(
            "base manifest records filename is invalid"
        )
    records_snapshot = read_stable_regular_file(
        dataset_root / records_filename
    )
    if records_snapshot.sha256 != manifest.get("records_sha256"):
        raise FixedGridCompletePartialProvenanceError(
            "base records closure differs from manifest"
        )
    receipt_binding = materialization["filter_receipt"]
    receipt_snapshot = read_stable_regular_file(receipt_binding["path"])
    if (
        receipt_snapshot.size_bytes != receipt_binding["size_bytes"]
        or receipt_snapshot.sha256 != receipt_binding["receipt_file_sha256"]
    ):
        raise FixedGridCompletePartialProvenanceError("paired receipt bytes drifted")
    try:
        receipt_document = json.loads(
            receipt_snapshot.payload.decode("utf-8")
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FixedGridCompletePartialProvenanceError(
            "paired receipt is not UTF-8 JSON"
        ) from exc
    if not isinstance(receipt_document, Mapping):
        raise FixedGridCompletePartialProvenanceError(
            "paired receipt must be an object"
        )
    receipt_record_count = _integer(
        receipt_document.get("base_record_count"),
        "receipt base_record_count",
        minimum=1,
    )
    if (
        receipt_document.get("base_records_sha256")
        != records_snapshot.sha256
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired receipt does not bind the full records file"
        )
    validate_population_scope(
        manifest_record_count=manifest_record_count,
        receipt_record_count=receipt_record_count,
        audit_mode=audit_mode,
    )

    from ..datasets.fixed_grid_complete_partial import (
        verify_complete_partial_receipt_sources,
    )

    revalidation_started = time.monotonic()
    source_evidence = verify_complete_partial_receipt_sources(
        dataset_root,
        receipt_document,
        expected_manifest_sha256=materialization["base_manifest_sha256"],
        workers=32,
        show_progress=True,
    )
    print(
        "[COMPLETE-PARTIAL SOURCE REVALIDATION] "
        f"mode={'audit' if audit_mode else 'production-full'} "
        f"base={source_evidence['base_record_count']} "
        f"Q={source_evidence['science_eligible_pair_count']} "
        f"drop={source_evidence['alignment_drop_pair_count']} "
        f"P={source_evidence['selected_pair_count']} "
        f"logical={source_evidence['logical_sample_count']} "
        f"elapsed={time.monotonic() - revalidation_started:.3f}s"
    )
    current_checkpoint = stable_file_identity(
        Path(materialization["source_checkpoint"]["path"]).resolve(strict=True)
    )
    if any(
        current_checkpoint[key] != materialization["source_checkpoint"][key]
        for key in ("path", "size_bytes", "sha256")
    ):
        raise FixedGridCompletePartialProvenanceError(
            "source checkpoint changed after materialization"
        )
    dino_snapshot = materialization["online_dino_runtime_identity"]["provider"][
        "snapshot"
    ]
    if occluded_amodal_local_dino_runtime_identity(dino_snapshot) != materialization[
        "online_dino_runtime_identity"
    ]:
        raise FixedGridCompletePartialProvenanceError(
            "online DINO runtime changed after materialization"
        )

    dataset = config.get("dataset", {})
    trainer = config.get("trainer", {})
    dataset_args = dataset.get("args", {})
    trainer_args = trainer.get("args", {})
    training = materialization["training_contract"]
    expected_dataset = {
        "receipt_path": receipt_binding["path"],
        "expected_manifest_sha256": materialization["base_manifest_sha256"],
        "expected_receipt_sha256": receipt_binding["receipt_file_sha256"],
        "expected_receipt_identity_sha256": receipt_binding[
            "receipt_identity_sha256"
        ],
        "expected_filter_identity_sha256": receipt_binding[
            "filter_identity_sha256"
        ],
        "expected_logical_length": receipt_binding["logical_sample_count"],
        "online_dino_runtime_identity": materialization[
            "online_dino_runtime_identity"
        ],
        "augmentation_enabled": False,
        "augmentation_probability_numerator": 0,
        "augmentation_probability_denominator": 1,
        "augmentation_launch_seed": materialization["augmentation_contract"][
            "launch_seed"
        ],
        "complete_variant_weight": training["complete_variant_weight"],
        "partial_variant_weight": training["partial_variant_weight"],
        "verify_pair_sha256": True,
    }
    spatial = trainer_args.get("conditioning", {}).get("spatial_control", {})
    image_model = trainer_args.get("conditioning", {}).get(
        "image_cond_model", {}
    )
    if (
        dataset.get("name") != "FixedGridCompletePartialDataset"
        or dataset_args != expected_dataset
        or trainer.get("name") != "ImageConditionedProjFlowMatchingCFGTrainer"
        or trainer_args.get("batch_size_per_gpu") != 4
        or trainer_args.get("batch_split") != 1
        or trainer_args.get("num_workers") != training["num_workers"]
        or trainer_args.get("max_steps") != training["max_steps"]
        or trainer_args.get("i_save") != 1000
        or trainer_args.get("sampler_resume_policy") != "strict"
        or trainer_args.get("prefetch_data") is not False
        or spatial.get("depth_band_radius") != 1
        or spatial.get("depth_feature_mode") != "embedding"
        or spatial.get("use_rayfill") is not True
        or spatial.get("use_depth") is not True
        or spatial.get("use_occupancy") is not True
        or spatial.get("occlusion_null_capability") != "masked_null_mix_v3"
        or spatial.get("occlusion_feature_mode") != "masked_null_mix"
        or image_model.get("name") != "OccludedAmodalLocalDinoFeatureExtractor"
        or image_model.get("args", {}).get("expected_identity")
        != materialization["online_dino_runtime_identity"]["provider"]
        or trainer_args.get("finetune_ckpt", {}).get("denoiser")
        != materialization["source_checkpoint"]["path"]
        or num_gpus != 4
    ):
        raise FixedGridCompletePartialProvenanceError(
            "paired materialized config semantics drifted"
        )
    return copy.deepcopy(materialization)


__all__ = [
    "APPROVED_SOURCE_CHECKPOINT_SHA256",
    "APPROVED_SOURCE_CHECKPOINT_SIZE_BYTES",
    "APPROVED_SOURCE_CHECKPOINT_STATE_KEY_COUNT",
    "APPROVED_SOURCE_CHECKPOINT_TOPOLOGY_SHA256",
    "CONFIG_SEAL_SCHEMA",
    "FixedGridCompletePartialProvenanceError",
    "MATERIALIZATION_KEY",
    "MATERIALIZATION_SCHEMA",
    "WANDB_IDENTITY_FILENAME",
    "WANDB_IDENTITY_SCHEMA",
    "build_paired_wandb_identity",
    "build_materialization",
    "checkpoint_topology_signature",
    "paired_wandb_identity_path",
    "publish_paired_wandb_identity",
    "publish_config_seal",
    "read_paired_wandb_identity",
    "validate_paired_wandb_identity",
    "validate_paired_wandb_resume_cli",
    "validate_population_scope",
    "validate_training_launch",
]
