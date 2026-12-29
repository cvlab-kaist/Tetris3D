from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..inference.atomic_io import read_stable_regular_file
from ..modules import sparse as sp
from ..modules.slat_surface_field import SurfaceFieldSpec
from ..utils.data_utils import load_balanced_group_indices
from ..utils.slat_3dfront_training import (
    BUNDLE_SCHEMA,
    DATASET_NAME,
    EXECUTION_RECEIPT_SCHEMA,
    EXECUTION_SPEC_SCHEMA,
    EXPECTATION_SCHEMA,
    GRID_RESOLUTION,
    IMAGE_SIZE,
    INTEGRATION_SCHEMA,
    PIPELINE_STAGE_ID,
    RECORD_SCHEMA,
    ThreeDFrontSLatContractError,
    active_cuda_runtime_version,
    array_payload_sha256,
    canonical_digest,
    ordered_string_set_sha256,
    stable_file_identity,
    validate_file_identity,
    validate_identity_artifact_reference,
    validate_relative_bundle_file,
    validate_three_d_front_generic_interaction_type_id,
)
from .slat_surface_field_sidecar import (
    SLatSurfaceFieldDataError,
    SealedSurfaceFieldIndex,
    SurfaceFieldLogicalKey,
    load_surface_field_sidecar,
    sealed_source_input_sha256,
)


class ThreeDFrontSLatDatasetError(SLatSurfaceFieldDataError):
    pass


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    snapshot = read_stable_regular_file(path)
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise ThreeDFrontSLatDatasetError(f"cannot parse {label}") from exc
    current = stable_file_identity(path, label=label)
    if (
        current["sha256"] != snapshot.sha256
        or current["size_bytes"] != snapshot.size_bytes
        or current["st_dev"] != snapshot.device
    ):
        raise ThreeDFrontSLatDatasetError(f"{label} changed during stable read")
    if not isinstance(value, Mapping):
        raise ThreeDFrontSLatDatasetError(f"{label} must be an object")
    return dict(value)


def _validate_self_digest(
    value: Mapping[str, Any], *, schema: str, label: str
) -> str:
    if value.get("schema_version") != schema:
        raise ThreeDFrontSLatDatasetError(f"{label} schema differs")
    claimed = str(value.get("identity_sha256", ""))
    body = dict(value)
    body.pop("identity_sha256", None)
    if len(claimed) != 64 or canonical_digest(body) != claimed:
        raise ThreeDFrontSLatDatasetError(f"{label} identity differs")
    return claimed


def _decode_image(record: Mapping[str, Any]) -> torch.Tensor:
    identity = record["image"]["file"]
    path = validate_file_identity(identity, label="pilot crop WEBP")
    snapshot = read_stable_regular_file(path)
    if (
        snapshot.sha256 != identity["sha256"]
        or snapshot.size_bytes != int(identity["size_bytes"])
        or snapshot.device != int(identity["st_dev"])
    ):
        raise ThreeDFrontSLatDatasetError("crop WEBP identity changed during read")
    payload = snapshot.payload
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != "WEBP" or image.size != (512, 512):
                raise ThreeDFrontSLatDatasetError("crop must be 512-square WEBP")
            decoded = np.ascontiguousarray(
                np.asarray(image.convert("RGB"), dtype=np.uint8)
            )
    except ThreeDFrontSLatDatasetError:
        raise
    except Exception as exc:
        raise ThreeDFrontSLatDatasetError("cannot decode crop WEBP") from exc
    if array_payload_sha256(decoded) != record["image"][
        "decoded_rgb8_payload_sha256"
    ]:
        raise ThreeDFrontSLatDatasetError("decoded crop RGB bytes differ")
    resized = np.ascontiguousarray(
        np.asarray(
            Image.fromarray(decoded, mode="RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
    )
    if array_payload_sha256(resized) != record["image"][
        "resized_1024_rgb8_payload_sha256"
    ]:
        raise ThreeDFrontSLatDatasetError("1024 LANCZOS crop bytes differ")
    return torch.from_numpy(resized.copy()).permute(2, 0, 1).float().div_(255.0)


def _gpu_zero_runtime() -> dict[str, str]:
    """Resolve physical GPU 0/driver without constructing a CUDA model."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except Exception as exc:
        raise ThreeDFrontSLatDatasetError("cannot identify physical GPU 0") from exc
    rows = [
        [field.strip() for field in row.split(",", 4)]
        for row in output.splitlines()
        if row.strip()
    ]
    matches = [row for row in rows if len(row) == 5 and row[0] == "0"]
    if len(matches) != 1:
        raise ThreeDFrontSLatDatasetError("physical GPU 0 identity is ambiguous")
    return {
        "physical_index": matches[0][0],
        "uuid": matches[0][1],
        "name": matches[0][2],
        "driver_version": matches[0][3],
        "compute_capability": matches[0][4],
    }


def _cuda_runtime_version() -> str:
    try:
        return active_cuda_runtime_version()
    except ThreeDFrontSLatContractError as exc:
        raise ThreeDFrontSLatDatasetError(
            "cannot resolve the active CUDA runtime version"
        ) from exc


def _reject_post_spec_references(value: Any, *, label: str) -> None:
    """Keep the expectation/spec/receipt/config graph acyclic by schema."""
    forbidden = {
        "final_config",
        "final_config_sha256",
        "materialized_config",
        "training_config",
    }
    if isinstance(value, Mapping):
        overlap = forbidden & set(value)
        if overlap:
            raise ThreeDFrontSLatDatasetError(
                f"{label} contains forbidden future reference: {sorted(overlap)}"
            )
        for nested in value.values():
            _reject_post_spec_references(nested, label=label)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_post_spec_references(nested, label=label)


class ThreeDFrontSLatSurfaceFieldDataset(Dataset):
    """Load the exact accepted pair/view rows sealed by one integration file.

    ``integration_manifest`` is the first positional argument because
    ``train.py`` passes ``--data_dir`` there.  No metadata table, random view,
    fallback, or resampling path exists in this class.
    """

    def __init__(
        self,
        integration_manifest: str,
        *,
        condition_execution_spec: str | None = None,
        condition_execution_receipt: str | None = None,
        launch_mode: str = "artifact_test",
        max_tokens: int = 32768,
        generic_interaction_type_id: int = 0,
        normalization: Mapping[str, Any] | None = None,
        expected_integration: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if launch_mode not in {"artifact_test", "training"}:
            raise ThreeDFrontSLatDatasetError("unknown pilot launch mode")
        self.launch_mode = launch_mode
        self.max_tokens = int(max_tokens)
        if self.max_tokens <= 0:
            raise ThreeDFrontSLatDatasetError("max_tokens must be positive")
        try:
            self.generic_interaction_type_id = (
                validate_three_d_front_generic_interaction_type_id(
                    generic_interaction_type_id
                )
            )
        except ThreeDFrontSLatContractError as exc:
            raise ThreeDFrontSLatDatasetError(
                "3D-FRONT generic_interaction_type_id must be exact integer 0"
            ) from exc

        raw_integration = Path(integration_manifest)
        if raw_integration.is_symlink():
            raise ThreeDFrontSLatDatasetError("integration cannot be a symlink")
        self.integration_path = raw_integration.resolve(strict=True)
        self.integration = _read_json(
            self.integration_path, label="training integration"
        )
        self.integration_digest = _validate_self_digest(
            self.integration,
            schema=INTEGRATION_SCHEMA,
            label="training integration",
        )
        self.integration_file_identity = stable_file_identity(
            self.integration_path, label="training integration"
        )
        self.integration_reference = {
            "file": self.integration_file_identity,
            "identity_sha256": self.integration_digest,
        }
        if expected_integration is not None and dict(expected_integration) != (
            self.integration_reference
        ):
            raise ThreeDFrontSLatDatasetError(
                "--data_dir integration differs from materialized config"
            )
        if launch_mode == "training" and expected_integration is None:
            raise ThreeDFrontSLatDatasetError(
                "training requires the config-sealed integration reference"
            )

        bundle_manifest_path = validate_file_identity(
            self.integration["bundle_manifest"], label="bundle manifest"
        )
        self.bundle_root = bundle_manifest_path.parent
        self.bundle = _read_json(bundle_manifest_path, label="bundle manifest")
        bundle_digest = _validate_self_digest(
            self.bundle, schema=BUNDLE_SCHEMA, label="bundle manifest"
        )
        if bundle_digest != self.integration["bundle_identity_sha256"]:
            raise ThreeDFrontSLatDatasetError("integration/bundle digest differs")
        _, self.expectation = validate_identity_artifact_reference(
            self.integration["expectation"],
            expected_schema=EXPECTATION_SCHEMA,
            label="condition expectation",
        )
        if self.integration["expectation"] != self.bundle["expectation"]:
            raise ThreeDFrontSLatDatasetError("bundle expectation reference differs")

        records_path = validate_relative_bundle_file(
            self.bundle_root, self.integration["records"], label="training records"
        )
        if self.integration["records"] != self.bundle["records"]:
            raise ThreeDFrontSLatDatasetError("integration records reference differs")
        try:
            records_snapshot = read_stable_regular_file(records_path)
            if (
                records_snapshot.sha256 != self.integration["records"]["sha256"]
                or records_snapshot.size_bytes
                != int(self.integration["records"]["size_bytes"])
            ):
                raise ThreeDFrontSLatDatasetError(
                    "training records changed during stable read"
                )
            self.records = [
                json.loads(line)
                for line in records_snapshot.payload.decode("utf-8").splitlines()
                if line
            ]
        except ThreeDFrontSLatDatasetError:
            raise
        except Exception as exc:
            raise ThreeDFrontSLatDatasetError("cannot parse training records") from exc
        expected_pair_count = int(
            self.integration.get("accepted_pair_count", -1)
        )
        if expected_pair_count <= 0 or len(self.records) != expected_pair_count:
            raise ThreeDFrontSLatDatasetError(
                "training record count differs from sealed integration"
            )
        if any(record.get("schema_version") != RECORD_SCHEMA for record in self.records):
            raise ThreeDFrontSLatDatasetError("training record schema differs")
        keys = [str(record["pair_key"]) for record in self.records]
        if keys != sorted(keys, key=lambda value: value.encode("utf-8")):
            raise ThreeDFrontSLatDatasetError("training records are not byte-sorted")
        if len(keys) != len(set(keys)):
            raise ThreeDFrontSLatDatasetError("training records contain duplicates")
        if ordered_string_set_sha256(keys) != self.integration[
            "accepted_pair_set_sha256"
        ]:
            raise ThreeDFrontSLatDatasetError("training pair set digest differs")

        sealed_normalization = self.integration["normalization"]["value"]
        if normalization is not None and dict(normalization) != sealed_normalization:
            raise ThreeDFrontSLatDatasetError("configured normalization differs")
        self.normalization = sealed_normalization
        self.mean = torch.tensor(
            self.normalization["mean"], dtype=torch.float32
        ).reshape(1, 32)
        self.std = torch.tensor(
            self.normalization["std"], dtype=torch.float32
        ).reshape(1, 32)
        if not torch.isfinite(self.mean).all() or not bool((self.std > 0).all()):
            raise ThreeDFrontSLatDatasetError("sealed normalization is invalid")

        self.surface_field_spec = SurfaceFieldSpec.from_value(
            self.bundle["surface_field_control"],
            nominal_grid_resolution=GRID_RESOLUTION,
        )
        surface_path = validate_file_identity(
            self.integration["surface_index"], label="surface index"
        )
        self.surface_field_index = SealedSurfaceFieldIndex(
            surface_path,
            expected_contract_digest=self.surface_field_spec.digest_hex,
            expected_query_runtime_identity_digest=self.integration[
                "query_runtime_identity_digest"
            ],
            expected_dataset_adapter_identity=self.integration[
                "dataset_adapter_identity"
            ],
            expected_dataset_adapter_identity_digest=self.integration[
                "dataset_adapter_identity_digest"
            ],
            expected_model_nominal_grid_resolution=GRID_RESOLUTION,
            expected_model_pe_mode="rope",
            expected_dino_projection_grid_resolution=GRID_RESOLUTION,
            expected_source_binding_set_sha256=self.integration[
                "source_binding_set_sha256"
            ],
        )
        logical_keys = [
            SurfaceFieldLogicalKey.from_mapping(record["surface_logical_key"])
            for record in self.records
        ]
        self.surface_field_index.validate_exact_coverage(logical_keys)
        for record, key in zip(self.records, logical_keys):
            expected_source_digest = sealed_source_input_sha256(
                target_id=record["object_id"],
                target_local_to_world=record["target_local_to_world"],
                sources=record["sources"],
            )
            entry = self.surface_field_index.get(key)
            if (
                record.get("source_input_identity_sha256")
                != expected_source_digest
                or entry.get("source_input_identity_sha256")
                != expected_source_digest
            ):
                raise ThreeDFrontSLatDatasetError(
                    "record/index sealed source identity differs"
                )
        self.projection_contract_digest = canonical_digest(
            self.bundle["projection_contract"]
        )

        raw_spec_path = (
            None if condition_execution_spec is None else Path(condition_execution_spec)
        )
        raw_receipt_path = (
            None
            if condition_execution_receipt is None
            else Path(condition_execution_receipt)
        )
        if raw_spec_path is not None and raw_spec_path.is_symlink():
            raise ThreeDFrontSLatDatasetError("execution spec cannot be a symlink")
        if raw_receipt_path is not None and raw_receipt_path.is_symlink():
            raise ThreeDFrontSLatDatasetError("execution receipt cannot be a symlink")
        self.execution_spec_path = (
            None if raw_spec_path is None else raw_spec_path.resolve(strict=True)
        )
        self.execution_receipt_path = (
            None if raw_receipt_path is None else raw_receipt_path.resolve(strict=True)
        )
        self.execution_spec_digest = None
        self.execution_receipt_digest = None
        self.execution_spec_file_identity = None
        self.execution_receipt_file_identity = None
        self.execution_spec = None
        self.execution_receipt = None
        spec = None
        receipt = None
        if self.execution_spec_path is not None:
            spec = _read_json(self.execution_spec_path, label="execution spec")
            self.execution_spec_digest = _validate_self_digest(
                spec, schema=EXECUTION_SPEC_SCHEMA, label="execution spec"
            )
            self.execution_spec = spec
            _reject_post_spec_references(spec, label="execution spec")
            if spec.get("expectation") != self.integration["expectation"]:
                raise ThreeDFrontSLatDatasetError(
                    "execution spec/integration expectation differs"
                )
            self.execution_spec_file_identity = stable_file_identity(
                self.execution_spec_path, label="execution spec"
            )
        if self.execution_receipt_path is not None:
            receipt = _read_json(
                self.execution_receipt_path, label="execution receipt"
            )
            self.execution_receipt_digest = _validate_self_digest(
                receipt,
                schema=EXECUTION_RECEIPT_SCHEMA,
                label="execution receipt",
            )
            self.execution_receipt = receipt
            _reject_post_spec_references(receipt, label="execution receipt")
            self.execution_receipt_file_identity = stable_file_identity(
                self.execution_receipt_path, label="execution receipt"
            )
            if spec is None:
                raise ThreeDFrontSLatDatasetError(
                    "execution receipt requires its execution spec"
                )
            spec_reference = {
                "file": self.execution_spec_file_identity,
                "identity_sha256": self.execution_spec_digest,
            }
            if (
                receipt.get("status") != "PASSED"
                or receipt.get("execution_spec") != spec_reference
                or receipt.get("expectation") != self.integration["expectation"]
            ):
                raise ThreeDFrontSLatDatasetError(
                    "execution receipt DAG references or status differ"
                )

        self.loads = [int(record["latent"]["row_count"]) for record in self.records]
        if any(load <= 0 or load > self.max_tokens for load in self.loads):
            raise ThreeDFrontSLatDatasetError("pilot token count exceeds policy")
        self.surface_field_dataset_identity = {
            **self.surface_field_index.checkpoint_identity(),
            "field_contract_digest": self.surface_field_spec.digest_hex,
            "model_nominal_grid_resolution": GRID_RESOLUTION,
            "model_pe_mode": "rope",
            "dino_projection_grid_resolution": GRID_RESOLUTION,
            "query_runtime_identity_policy": "require_current_exact",
            "query_runtime_identity_digest": self.integration[
                "query_runtime_identity_digest"
            ],
            "source_binding_set_sha256": self.integration[
                "source_binding_set_sha256"
            ],
            "dataset_adapter_identity_digest": self.integration[
                "dataset_adapter_identity_digest"
            ],
            "allowed_runtime_grid_resolutions": [GRID_RESOLUTION],
            "pipeline_stage_id": PIPELINE_STAGE_ID,
            "decoder_output_resolution": IMAGE_SIZE,
            "integration_identity_sha256": self.integration_digest,
            "expectation_identity_sha256": self.integration["expectation"][
                "identity_sha256"
            ],
            "projection_contract_digest": self.projection_contract_digest,
            "execution_spec_identity_sha256": self.execution_spec_digest,
            "execution_receipt_identity_sha256": self.execution_receipt_digest,
        }

    def validate_before_model_construction(self) -> None:
        """Hard launch gate called by ``train.py`` before the 1.3B model."""
        if self.launch_mode != "training":
            raise ThreeDFrontSLatDatasetError(
                "artifact_test dataset cannot enter train.py model construction"
            )
        if self.execution_spec_path is None or self.execution_receipt_path is None:
            raise ThreeDFrontSLatDatasetError(
                "training requires GPU execution spec and receipt"
            )
        spec_reference = {
            "file": stable_file_identity(self.execution_spec_path, label="execution spec"),
            "identity_sha256": self.execution_spec_digest,
        }
        receipt = _read_json(self.execution_receipt_path, label="execution receipt")
        if receipt.get("status") != "PASSED":
            raise ThreeDFrontSLatDatasetError("execution receipt did not pass")
        if receipt.get("execution_spec") != spec_reference:
            raise ThreeDFrontSLatDatasetError("receipt/spec reference differs")
        if receipt.get("expectation") != self.integration["expectation"]:
            raise ThreeDFrontSLatDatasetError("receipt/expectation reference differs")
        from ..trainers.flow_matching.mixins.slat_local_dino_naf_sparse import (
            validate_condition_runtime_expectation,
        )

        validate_condition_runtime_expectation(
            self.integration["expectation"]["file"]["path"],
            self.integration["expectation"]["identity_sha256"],
        )
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible != "0":
            raise ThreeDFrontSLatDatasetError(
                "pilot training requires CUDA_VISIBLE_DEVICES=0"
            )
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ThreeDFrontSLatDatasetError(
                "pilot training requires CUBLAS_WORKSPACE_CONFIG=:4096:8"
            )
        expected_determinism = {
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "torch_deterministic_algorithms": True,
            "cuda_matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "cudnn_deterministic": True,
            "cudnn_benchmark": False,
            "autocast_dtype": "bfloat16",
            "grad_scaler_enabled": False,
        }
        if self.execution_spec.get("determinism") != expected_determinism:
            raise ThreeDFrontSLatDatasetError("execution determinism spec differs")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if (
            not torch.cuda.is_available()
            or torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported()
        ):
            raise ThreeDFrontSLatDatasetError(
                "pilot runtime requires one visible BF16 CUDA GPU"
            )
        current_gpu = _gpu_zero_runtime()
        gpu = receipt.get("gpu")
        if (
            not isinstance(gpu, Mapping)
            or int(gpu.get("physical_index", -1)) != 0
            or str(gpu.get("uuid", "")) != current_gpu["uuid"]
            or str(gpu.get("name", "")) != current_gpu["name"]
            or list(gpu.get("compute_capability", []))
            != list(torch.cuda.get_device_capability(0))
            or ".".join(map(str, gpu.get("compute_capability", [])))
            != current_gpu["compute_capability"]
        ):
            raise ThreeDFrontSLatDatasetError("execution receipt GPU 0 differs")
        runtime = receipt.get("runtime")
        if (
            not isinstance(runtime, Mapping)
            or str(runtime.get("torch_version", "")) != torch.__version__
            or str(runtime.get("torch_cuda_build", "")) != str(torch.version.cuda)
            or str(runtime.get("driver_version", ""))
            != current_gpu["driver_version"]
            or str(runtime.get("cuda_runtime", "")) != _cuda_runtime_version()
        ):
            raise ThreeDFrontSLatDatasetError(
                "execution receipt driver/Torch/CUDA runtime differs"
            )
        if stable_file_identity(
            self.integration_path, label="training integration"
        ) != self.integration_file_identity:
            raise ThreeDFrontSLatDatasetError("integration changed before model build")
        if stable_file_identity(
            self.execution_spec_path, label="execution spec"
        ) != self.execution_spec_file_identity:
            raise ThreeDFrontSLatDatasetError("execution spec changed before model build")
        if stable_file_identity(
            self.execution_receipt_path, label="execution receipt"
        ) != self.execution_receipt_file_identity:
            raise ThreeDFrontSLatDatasetError(
                "execution receipt changed before model build"
            )

    def resume_identity(self) -> dict[str, Any]:
        return dict(self.surface_field_dataset_identity)

    def __len__(self) -> int:
        return len(self.records)

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}\n"
            f"  - accepted pairs: {len(self.records)}\n"
            f"  - latent rows: {sum(self.loads)}\n"
            f"  - integration: {self.integration_path}\n"
            f"  - launch mode: {self.launch_mode}"
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[int(index)]
        try:
            return self._load_record(record)
        except (ThreeDFrontSLatDatasetError, SLatSurfaceFieldDataError):
            raise
        except Exception as exc:
            raise ThreeDFrontSLatDatasetError(
                f"pair load failed without resampling: {record['pair_key']}"
            ) from exc

    def _load_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        latent_path = validate_file_identity(
            record["latent"]["file"], label="latent NPZ"
        )
        validate_file_identity(record["condition"], label="condition NPZ")
        validate_file_identity(record["camera"], label="camera JSON")
        latent_snapshot = read_stable_regular_file(latent_path)
        if (
            latent_snapshot.sha256 != record["latent"]["file"]["sha256"]
            or latent_snapshot.size_bytes
            != int(record["latent"]["file"]["size_bytes"])
        ):
            raise ThreeDFrontSLatDatasetError("latent NPZ changed during read")
        with np.load(io.BytesIO(latent_snapshot.payload), allow_pickle=False) as archive:
            if set(archive.files) != {"coords", "feats"}:
                raise ThreeDFrontSLatDatasetError("latent NPZ schema differs")
            coords = np.ascontiguousarray(archive["coords"])
            feats = np.ascontiguousarray(archive["feats"])
        rows = int(record["latent"]["row_count"])
        if (
            coords.dtype != np.int32
            or coords.shape != (rows, 3)
            or feats.dtype != np.float32
            or feats.shape != (rows, 32)
            or not np.isfinite(feats).all()
            or np.any(coords < 0)
            or np.any(coords >= GRID_RESOLUTION)
            or len(np.unique(coords, axis=0)) != rows
        ):
            raise ThreeDFrontSLatDatasetError("latent arrays are invalid")
        coords_sha = array_payload_sha256(coords)
        payload_sha = array_payload_sha256(coords, feats)
        if (
            coords_sha != record["latent"]["coords_payload_sha256"]
            or payload_sha != record["latent"]["coords_feats_payload_sha256"]
        ):
            raise ThreeDFrontSLatDatasetError("latent payload digest differs")

        projection_path = validate_relative_bundle_file(
            self.bundle_root,
            record["projection"]["file"],
            label="R64 projection",
        )
        projection_snapshot = read_stable_regular_file(projection_path)
        if (
            projection_snapshot.sha256 != record["projection"]["file"]["sha256"]
            or projection_snapshot.size_bytes
            != int(record["projection"]["file"]["size_bytes"])
        ):
            raise ThreeDFrontSLatDatasetError("projection NPZ changed during read")
        with np.load(
            io.BytesIO(projection_snapshot.payload), allow_pickle=False
        ) as archive:
            expected_names = {
                "coords",
                "feature_queries_ndc",
                "camera_depth",
                "in_crop_mask",
                "crop_pixels",
            }
            if set(archive.files) != expected_names:
                raise ThreeDFrontSLatDatasetError("projection NPZ schema differs")
            projection = {
                name: np.ascontiguousarray(archive[name]) for name in archive.files
            }
        if (
            projection["coords"].dtype != np.int32
            or projection["feature_queries_ndc"].dtype != np.float32
            or projection["feature_queries_ndc"].shape != (rows, 2)
            or projection["camera_depth"].dtype != np.float32
            or projection["camera_depth"].shape != (rows,)
            or projection["in_crop_mask"].dtype != np.uint8
            or projection["in_crop_mask"].shape != (rows,)
            or projection["crop_pixels"].dtype != np.float32
            or projection["crop_pixels"].shape != (rows, 2)
            or not np.isfinite(projection["feature_queries_ndc"]).all()
            or not np.isfinite(projection["camera_depth"]).all()
            or not np.isfinite(projection["crop_pixels"]).all()
            or not bool((projection["camera_depth"] > 0).all())
            or not np.isin(projection["in_crop_mask"], [0, 1]).all()
        ):
            raise ThreeDFrontSLatDatasetError("projection arrays are invalid")
        if not np.array_equal(projection["coords"], coords):
            raise ThreeDFrontSLatDatasetError("latent/projection row order differs")
        projection_payload = array_payload_sha256(
            projection["coords"],
            projection["feature_queries_ndc"],
            projection["camera_depth"],
            projection["in_crop_mask"],
            projection["crop_pixels"],
        )
        if (
            projection_payload != record["projection"]["payload_sha256"]
            or array_payload_sha256(projection["feature_queries_ndc"])
            != record["projection"]["query_payload_sha256"]
        ):
            raise ThreeDFrontSLatDatasetError("projection payload digest differs")

        key = SurfaceFieldLogicalKey.from_mapping(record["surface_logical_key"])
        if (
            key.dataset_name != DATASET_NAME
            or key.pipeline_stage_id != PIPELINE_STAGE_ID
            or key.runtime_grid_resolution != GRID_RESOLUTION
        ):
            raise ThreeDFrontSLatDatasetError("surface logical key differs")
        entry = self.surface_field_index.get(key)
        surface, _ = load_surface_field_sidecar(
            sidecar_path=entry["sidecar_path"],
            receipt_path=entry["receipt_path"],
            expected_logical_key=key,
            expected_contract_digest=self.surface_field_spec.digest_hex,
            expected_spec=self.surface_field_spec,
            expected_query_runtime_identity_digest=(
                self.surface_field_index.query_runtime_identity_digest
            ),
            expected_model_nominal_grid_resolution=GRID_RESOLUTION,
            expected_model_pe_mode="rope",
            expected_dino_projection_grid_resolution=GRID_RESOLUTION,
            expected_latent_coords_sha256=coords_sha,
            expected_latent_payload_sha256=payload_sha,
            expected_receipt_sha256=entry["receipt_sha256"],
            expected_source_input_identity_sha256=record[
                "source_input_identity_sha256"
            ],
            expected_source_payload_sha256=entry["source_payload_sha256"],
        )
        if not np.array_equal(surface["coords"], coords):
            raise ThreeDFrontSLatDatasetError("latent/surface row order differs")

        image = _decode_image(record)
        normalized = (
            torch.from_numpy(feats.copy()).float() - self.mean
        ) / self.std
        return {
            "coords": torch.from_numpy(coords.copy()).to(torch.int32),
            "feats": normalized.contiguous(),
            "surface_field_coords": torch.from_numpy(
                surface["coords"].copy()
            ).to(torch.int32),
            "surface_field_features": torch.from_numpy(
                surface["features"].copy()
            ).to(torch.float32),
            "interaction_type_ids": torch.full(
                (coords.shape[0],),
                self.generic_interaction_type_id,
                dtype=torch.int64,
            ),
            "projection_coords": torch.from_numpy(
                projection["coords"].copy()
            ).to(torch.int32),
            "projection_queries": torch.from_numpy(
                projection["feature_queries_ndc"].copy()
            ).to(torch.float32),
            "projection_in_crop_mask": torch.from_numpy(
                projection["in_crop_mask"].astype(np.bool_, copy=True)
            ),
            "cond": image,
            "stage_runtime_grid_resolution": torch.tensor(
                GRID_RESOLUTION, dtype=torch.int32
            ),
            "surface_field_contract_digest": self.surface_field_spec.digest_hex,
            "projection_contract_digest": self.projection_contract_digest,
            "surface_field_logical_key": key.canonical_string(),
            "pair_key": record["pair_key"],
            "view_idx": torch.tensor(record["view_index"], dtype=torch.int32),
            "_dataset_name": DATASET_NAME,
            "_sha256": record["instance_sha256"],
        }

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]], split_size: int | None = None):
        """Apply one permutation to latent, surface, and projection rows."""
        if not batch:
            raise ThreeDFrontSLatDatasetError("cannot collate an empty batch")
        if split_size is None:
            group_indices = [list(range(len(batch)))]
        else:
            group_indices = load_balanced_group_indices(
                [sample["coords"].shape[0] for sample in batch], split_size
            )
        packs = []
        for group in group_indices:
            samples = [batch[index] for index in group]
            latent_coords = []
            latent_feats = []
            surface_coords = []
            surface_feats = []
            interaction_type_ids = []
            projection_coords = []
            projection_queries = []
            projection_in_crop_masks = []
            layout = []
            start = 0
            for batch_index, sample in enumerate(samples):
                rows = sample["coords"].shape[0]
                if (
                    sample["coords"].dtype != torch.int32
                    or sample["surface_field_coords"].dtype != torch.int32
                    or sample["projection_coords"].dtype != torch.int32
                    or not torch.equal(
                        sample["coords"], sample["surface_field_coords"]
                    )
                    or not torch.equal(sample["coords"], sample["projection_coords"])
                ):
                    raise ThreeDFrontSLatDatasetError(
                        "pre-collate 3-way sparse rows differ"
                    )
                prefix = torch.full((rows, 1), batch_index, dtype=torch.int32)
                prefixed = torch.cat([prefix, sample["coords"]], dim=1)
                latent_coords.append(prefixed)
                surface_coords.append(
                    torch.cat([prefix, sample["surface_field_coords"]], dim=1)
                )
                projection_coords.append(
                    torch.cat([prefix, sample["projection_coords"]], dim=1)
                )
                latent_feats.append(sample["feats"])
                surface_feats.append(sample["surface_field_features"])
                type_ids = sample.get(
                    "interaction_type_ids",
                    torch.zeros(rows, dtype=torch.int64),
                )
                if (
                    type_ids.dtype != torch.int64
                    or type_ids.shape != (rows,)
                    or not type_ids.is_contiguous()
                ):
                    raise ThreeDFrontSLatDatasetError(
                        "interaction_type_ids must be contiguous int64 [rows]"
                    )
                interaction_type_ids.append(type_ids)
                projection_queries.append(sample["projection_queries"])
                in_crop = sample.get(
                    "projection_in_crop_mask",
                    torch.ones(rows, dtype=torch.bool),
                )
                if in_crop.dtype != torch.bool or in_crop.shape != (rows,):
                    raise ThreeDFrontSLatDatasetError(
                        "projection_in_crop_mask must be bool [rows]"
                    )
                projection_in_crop_masks.append(in_crop.contiguous())
                layout.append(slice(start, start + rows))
                start += rows
            x_coords = torch.cat(latent_coords).contiguous()
            s_coords = torch.cat(surface_coords).contiguous()
            q_coords = torch.cat(projection_coords).contiguous()
            if not torch.equal(x_coords, s_coords) or not torch.equal(
                x_coords, q_coords
            ):
                raise ThreeDFrontSLatDatasetError(
                    "post-collate 3-way sparse rows differ"
                )
            x_0 = sp.SparseTensor(
                coords=x_coords, feats=torch.cat(latent_feats).contiguous()
            )
            surface_field = sp.SparseTensor(
                coords=s_coords, feats=torch.cat(surface_feats).contiguous()
            )
            projection = sp.SparseTensor(
                coords=q_coords,
                feats=torch.cat(projection_queries).contiguous(),
            )
            x_0._shape = torch.Size([len(samples), 32])
            surface_field._shape = torch.Size([len(samples), 10])
            projection._shape = torch.Size([len(samples), 2])
            for sparse_value in (x_0, surface_field, projection):
                sparse_value.register_spatial_cache("layout", layout)
            pack: dict[str, Any] = {
                "x_0": x_0,
                "surface_field": surface_field,
                "projection_queries": projection,
                "projection_in_crop_mask": torch.cat(
                    projection_in_crop_masks
                ).contiguous(),
                "interaction_type_ids": torch.cat(
                    interaction_type_ids
                ).contiguous(),
            }
            excluded = {
                "coords",
                "feats",
                "surface_field_coords",
                "surface_field_features",
                "interaction_type_ids",
                "projection_coords",
                "projection_queries",
                "projection_in_crop_mask",
            }
            for key in [key for key in samples[0] if key not in excluded]:
                first = samples[0][key]
                if isinstance(first, torch.Tensor):
                    pack[key] = torch.stack([sample[key] for sample in samples])
                elif isinstance(first, list):
                    pack[key] = sum([sample[key] for sample in samples], [])
                else:
                    pack[key] = [sample[key] for sample in samples]
            if len(set(pack["surface_field_contract_digest"])) != 1:
                raise ThreeDFrontSLatDatasetError("surface digests differ in batch")
            if len(set(pack["projection_contract_digest"])) != 1:
                raise ThreeDFrontSLatDatasetError("projection digests differ in batch")
            packs.append(pack)
        return packs[0] if split_size is None else packs


__all__ = [
    "ThreeDFrontSLatDatasetError",
    "ThreeDFrontSLatSurfaceFieldDataset",
]
