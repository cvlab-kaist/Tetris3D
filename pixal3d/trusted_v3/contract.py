"""Canonical ABI helpers for Shape-SLat trusted-v3."""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, localcontext
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import stat
import struct
from typing import Any, Iterable, Mapping, Sequence
import unicodedata

from jsonschema import Draft202012Validator

from ..utils.slat_two_cohort_contract import (
    TwoCohortSchedule,
    _key_bytes as frozen_pair_key_bytes,
    validate_schedule_record,
)
from .path_io import (
    TrustedPathError,
    ensure_real_directory,
    read_secure_regular_file,
)


REPOSITORY_ROOT = Path(__file__).absolute().parents[2]
TASK_ROOT = REPOSITORY_ROOT / (
    "datasets/legacy-slat-spec"
)
LEGACY_SOURCE_CLOSURE_PATH = TASK_ROOT / (
    "106_TRUSTED_V3_LEGACY_SOURCE_CLOSURE_R3.json"
)
ARTIFACT_SCHEMA_PATH = TASK_ROOT / "120_TRUSTED_V3_ARTIFACT_SCHEMA_R6.json"
BEHAVIOR_PATH = TASK_ROOT / (
    "121_TRUSTED_SAMPLE_AUDIT_FALLBACK_BEHAVIOR_R6.json"
)

EXPECTED_FILE_SHA256 = {
    LEGACY_SOURCE_CLOSURE_PATH: (
        "ceabe8e4afd8ad73db39d171d070a97ebbd0cc5e9ebd8504abc128eff525f28f"
    ),
    ARTIFACT_SCHEMA_PATH: (
        "03d9e8e0a09d69558d027652cfa102806438d4924c7f8498451241dc3fbac68a"
    ),
    BEHAVIOR_PATH: (
        "828dfbb9dbec78378d16fe4bf5f264e9b43214f8396187f12b63bc09d340a7ce"
    ),
}


class TrustedV3ContractError(RuntimeError):
    """Raised when trusted-v3 bytes or semantic invariants differ."""


def _load_sealed_json(path: Path) -> dict[str, Any]:
    snapshot = read_secure_regular_file(path)
    expected = EXPECTED_FILE_SHA256.get(path)
    if expected is not None and snapshot.sha256 != expected:
        raise TrustedV3ContractError(f"sealed contract SHA-256 differs: {path}")
    try:
        value = json.loads(snapshot.payload.decode("utf-8"))
    except Exception as exc:
        raise TrustedV3ContractError(f"cannot decode sealed JSON: {path}") from exc
    if not isinstance(value, dict):
        raise TrustedV3ContractError(f"sealed JSON is not an object: {path}")
    return value


SCHEMA = _load_sealed_json(ARTIFACT_SCHEMA_PATH)
BEHAVIOR = _load_sealed_json(BEHAVIOR_PATH)
_VALIDATORS = {
    name: Draft202012Validator(
        {
            "$schema": SCHEMA["$schema"],
            "$defs": SCHEMA["$defs"],
            "$ref": f"#/artifacts/{name}",
            "artifacts": SCHEMA["artifacts"],
        }
    )
    for name in SCHEMA["artifacts"]
}
_PROBE_OBSERVATION_VALIDATOR = Draft202012Validator(
    {
        "$schema": SCHEMA["$schema"],
        "$defs": SCHEMA["$defs"],
        "$ref": "#/$defs/probe_observation",
    }
)
DOMAINS = {
    name: bytes.fromhex(value)
    for name, value in BEHAVIOR["digest_domains_hex"].items()
}
CANONICAL_ENCODING = SCHEMA["published_canonical_encoding_literal"]


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFC", value)
        if normalized != value:
            raise TrustedV3ContractError("string is not NFC-normalized")
        return value
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, tuple):
        return [_nfc(item) for item in value]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TrustedV3ContractError("canonical object keys must be strings")
        return {key: _nfc(item) for key, item in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        raise TrustedV3ContractError("non-finite JSON number is forbidden")
    return value


def canonical_line(value: Any) -> bytes:
    """Return the published compact UTF-8 JSON line with exactly one LF."""
    normalized = _nfc(value)
    try:
        payload = json.dumps(
            normalized,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TrustedV3ContractError("value is not canonical JSON") from exc
    return payload + b"\n"


def canonical_body(value: Any) -> bytes:
    """Return the canonical JSON bytes without the line terminator."""
    return canonical_line(value)[:-1]


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw_digest(value: str, *, label: str = "digest") -> bytes:
    if not isinstance(value, str) or len(value) != 64 or value.lower() != value:
        raise TrustedV3ContractError(f"{label} is not lowercase SHA-256")
    try:
        return bytes.fromhex(value)
    except ValueError as exc:
        raise TrustedV3ContractError(f"{label} is not lowercase SHA-256") from exc


def lp_utf8(value: str) -> bytes:
    _nfc(value)
    payload = value.encode("utf-8")
    if len(payload) >= 2**32:
        raise TrustedV3ContractError("LP UTF-8 value is too long")
    return struct.pack(">I", len(payload)) + payload


def u8(value: int) -> bytes:
    if isinstance(value, bool) or not 0 <= int(value) < 2**8:
        raise TrustedV3ContractError("u8 value is out of range")
    return struct.pack(">B", int(value))


def u32(value: int) -> bytes:
    if isinstance(value, bool) or not 0 <= int(value) < 2**32:
        raise TrustedV3ContractError("u32 value is out of range")
    return struct.pack(">I", int(value))


def u64(value: int) -> bytes:
    if isinstance(value, bool) or not 0 <= int(value) < 2**64:
        raise TrustedV3ContractError("u64 value is out of range")
    return struct.pack(">Q", int(value))


def pair_key_bytes(pair_key: str) -> bytes:
    try:
        return frozen_pair_key_bytes(pair_key)
    except Exception as exc:
        raise TrustedV3ContractError("pair key is not canonical") from exc


def domain_digest(domain: str, *parts: bytes) -> str:
    try:
        prefix = DOMAINS[domain]
    except KeyError as exc:
        raise TrustedV3ContractError(f"unknown digest domain: {domain}") from exc
    return hashlib.sha256(prefix + b"".join(parts)).hexdigest()


def self_digest(domain: str, value: Mapping[str, Any], field: str) -> str:
    body = dict(value)
    if field not in body:
        raise TrustedV3ContractError(f"missing self-hash field: {field}")
    body.pop(field)
    return domain_digest(domain, canonical_line(body))


def with_self_digest(
    domain: str, value: Mapping[str, Any], field: str = "identity_sha256"
) -> dict[str, Any]:
    result = dict(value)
    if field in result:
        raise TrustedV3ContractError(f"self-hash field already present: {field}")
    result[field] = domain_digest(domain, canonical_line(result))
    return result


def validate_artifact(name: str, value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate closed JSON Schema followed by mandatory semantic rules."""
    if name not in _VALIDATORS:
        raise TrustedV3ContractError(f"unknown artifact schema: {name}")
    errors = sorted(_VALIDATORS[name].iter_errors(value), key=lambda item: list(item.path))
    if errors:
        first = errors[0]
        where = "/".join(str(part) for part in first.path) or "<root>"
        raise TrustedV3ContractError(f"{name} schema mismatch at {where}: {first.message}")
    validate_artifact_semantics(name, value)
    return dict(value)


def validate_probe_observation(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one closed R6 pair-local probe observation."""
    errors = sorted(
        _PROBE_OBSERVATION_VALIDATOR.iter_errors(value),
        key=lambda item: list(item.path),
    )
    if errors:
        first = errors[0]
        where = "/".join(str(part) for part in first.path) or "<root>"
        raise TrustedV3ContractError(
            f"probe observation schema mismatch at {where}: {first.message}"
        )
    body = dict(value)
    observed = body.pop("observed_result_sha256")
    identity_body = dict(body)
    identity_body.pop("probe_ordinal")
    expected = domain_digest("probe_result", canonical_line(identity_body))
    if observed != expected:
        raise TrustedV3ContractError("probe observation identity differs")
    tuple_rows = {
        (row["reason_code"], row["stage"]): row
        for row in BEHAVIOR["probe_tuple_table_r5"]
    }
    tuple_row = tuple_rows.get((value["reason_code"], value["stage"]))
    if tuple_row is None or any(
        value[name] != tuple_row[name]
        for name in ("operation", "result_kind", "open_errno")
    ):
        raise TrustedV3ContractError("probe reason/stage operation tuple differs")
    allowed_classes = tuple(tuple_row["allowed_exception_classes"])
    if (
        allowed_classes
        and value["observed_exception_class"] not in allowed_classes
    ) or (
        not allowed_classes and value["observed_exception_class"] is not None
    ):
        raise TrustedV3ContractError("probe exception class differs")

    def stat_identity(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return tuple(
            row[name]
            for name in (
                "exists", "st_dev", "st_ino", "st_mode", "st_size",
                "st_mtime_ns", "sha256",
            )
        )

    parents = [
        value["parent_before"], value["parent_between"], value["parent_after"]
    ]
    if (
        any(not row["exists"] for row in parents)
        or len({stat_identity(row) for row in parents}) != 1
        or not stat.S_ISDIR(int(parents[0]["st_mode"]))
    ):
        raise TrustedV3ContractError("probe parent stat invariants differ")
    if value["result_kind"] == "missing":
        if not (
            value["descriptor_before"] is None
            and value["descriptor_after"] is None
            and not value["leaf_after"]["exists"]
            and value["open_errno"] == "ENOENT"
            and value["bytes_read"] is None
        ):
            raise TrustedV3ContractError("missing probe invariants differ")
    else:
        leaves = [
            value["descriptor_before"],
            value["descriptor_after"],
            value["leaf_after"],
        ]
        if (
            any(row is None or not row["exists"] for row in leaves)
            or len({stat_identity(row) for row in leaves}) != 1
            or not stat.S_ISREG(int(leaves[0]["st_mode"]))
            or value["open_errno"] is not None
            or int(value["bytes_read"]) != int(leaves[0]["st_size"])
        ):
            raise TrustedV3ContractError("present probe invariants differ")
    return dict(value)


def artifact_ref_identity(
    value: Mapping[str, Any],
    *,
    context: str,
) -> str:
    """Recompute one artifact-reference identity at its exact schema site."""
    contexts = BEHAVIOR["artifact_ref_identity_r5"]["context_codes"]
    if context not in contexts:
        raise TrustedV3ContractError(f"unknown artifact-ref context: {context}")
    return domain_digest(
        "artifact_ref",
        u8(int(contexts[context])),
        lp_utf8(str(value["relative_path"])),
        u64(int(value["size_bytes"])),
        raw_digest(str(value["sha256"])),
        u64(int(value["row_count"])),
    )


def validate_artifact_ref_identity(
    value: Mapping[str, Any],
    *,
    context: str,
) -> None:
    if value["identity_sha256"] != artifact_ref_identity(value, context=context):
        raise TrustedV3ContractError(
            f"artifact reference identity differs at {context}"
        )


def _validate_source_closure_refs(value: Mapping[str, Any]) -> None:
    contexts = {
        "conditionwise_source_manifest": (
            "source_closure_conditionwise_source_manifest"
        ),
        "legacy_source_closure": "source_closure_legacy_source_closure",
        "artifact_schema": "source_closure_artifact_schema",
        "behavior": "source_closure_behavior",
        "v1_join_manifest": "source_closure_v1_join_manifest",
        "v1_join_rows": "source_closure_v1_join_rows",
    }
    for name, context in contexts.items():
        validate_artifact_ref_identity(value[name], context=context)


def _validate_container_ref(value: Mapping[str, Any], *, name: str, code: int) -> None:
    if value["root_name"] != name or int(value["container_code"]) != int(code):
        raise TrustedV3ContractError(f"{name} container taxonomy differs")
    expected = domain_digest(
        "container",
        u8(code),
        lp_utf8(name),
        lp_utf8(str(value["manifest_path"])),
        u64(int(value["manifest_size_bytes"])),
        raw_digest(str(value["manifest_sha256"])),
    )
    if value["manifest_identity_sha256"] != expected:
        raise TrustedV3ContractError(f"{name} container identity differs")


def validate_artifact_semantics(name: str, value: Mapping[str, Any]) -> None:
    """Implement the mandatory cross-field checks declared by schema R6."""
    if name == "compact_row":
        latent = value["latent_binding"]
        n = int(value["latent_token_load"])
        if latent["coords_shape"] != [n, 3] or latent["feats_shape"] != [n, 32]:
            raise TrustedV3ContractError("compact latent shape/token load differs")
        expected = self_digest("compact_row", value, "row_sha256")
        if value["row_sha256"] != expected:
            raise TrustedV3ContractError("compact row self hash differs")
        binding_containers = {
            "base_binding": ("base", 1),
            "latent_binding": ("latent", 3),
            "surface_binding": ("surface", 4),
            "geometry_binding": ("geometry", 5),
            "scene_view_binding": ("raw", 6),
            "target_binding": ("geometry", 5),
        }
        for binding_name, (root_name, code) in binding_containers.items():
            _validate_container_ref(
                value[binding_name]["container"], name=root_name, code=code
            )
    elif name in {"accepted_evidence", "rejected_evidence"}:
        expected = self_digest("evidence", value, "evidence_sha256")
        if value["evidence_sha256"] != expected:
            raise TrustedV3ContractError("audit evidence self hash differs")
        expected_variants = BEHAVIOR["audit_abi"]["required_variant_order"][
            value["stratum"]
        ]
        if value["required_variants"] != expected_variants or [
            row["variant"] for row in value["variant_results"]
        ] != expected_variants:
            raise TrustedV3ContractError("audit variant order differs")
        for result in value["variant_results"]:
            probes = list(result["stable_probes"])
            if result["outcome"] == "passed":
                if probes:
                    raise TrustedV3ContractError(
                        "passing audit variant contains probe evidence"
                    )
                continue
            if len(probes) != 2 or [row["probe_ordinal"] for row in probes] != [0, 1]:
                raise TrustedV3ContractError("audit probe ordinals differ")
            for probe in probes:
                validate_probe_observation(probe)
                if (
                    probe["reason_code"] != result["reason_code"]
                    or probe["stage"] != result["stage"]
                ):
                    raise TrustedV3ContractError(
                        "audit result/probe reason-stage differs"
                    )
            left = dict(probes[0])
            right = dict(probes[1])
            left.pop("probe_ordinal")
            right.pop("probe_ordinal")
            if canonical_line(left) != canonical_line(right):
                raise TrustedV3ContractError("audit two-pass probe differs")
        failures = [
            row for row in value["variant_results"]
            if row["outcome"] != "passed"
        ]
        if name == "accepted_evidence" and failures:
            raise TrustedV3ContractError("accepted evidence contains a failure")
        if name == "rejected_evidence":
            if not failures:
                raise TrustedV3ContractError("rejected evidence lacks a failure")
            first = failures[0]
            if any(
                value[field] != first[source]
                for field, source in (
                    ("first_failed_variant", "variant"),
                    ("first_reason_code", "reason_code"),
                    ("first_stage", "stage"),
                )
            ):
                raise TrustedV3ContractError("rejected first-failure fields differ")
    elif name == "audit_root":
        if value["identity_sha256"] != self_digest(
            "audit_root", value, "identity_sha256"
        ):
            raise TrustedV3ContractError("audit root self hash differs")
        counts = value["state_counts"]
        if sum(int(child) for child in counts.values()) != int(
            value["universe"]["candidate_count"]
        ):
            raise TrustedV3ContractError("audit state counts do not cover universe")
        if int(value["accepted_file"]["row_count"]) != int(
            counts["sampled_accepted"]
        ) or int(value["rejected_file"]["row_count"]) != int(
            counts["sampled_rejected"]
        ):
            raise TrustedV3ContractError("audit evidence file counts differ")
        if int(value["selection"]["selected_physical_count"]) != (
            int(counts["sampled_accepted"]) + int(counts["sampled_rejected"])
        ):
            raise TrustedV3ContractError("audit selected/state counts differ")
        _validate_source_closure_refs(value["source_closure"])
        validate_artifact_ref_identity(
            value["accepted_file"], context="audit_accepted_file"
        )
        validate_artifact_ref_identity(
            value["rejected_file"], context="audit_rejected_file"
        )
        validate_artifact_ref_identity(
            value["state_vector_file"], context="audit_state_vector_file"
        )
        for representative in value["representatives"]:
            validate_artifact_ref_identity(
                representative["parity_bundle"],
                context="audit_representative_parity_bundle",
            )
        reason_order = {
            name: ordinal
            for ordinal, name in enumerate(
                SCHEMA["$defs"]["audit_root"]["properties"]
                ["variant_reason_counts"]["items"]["properties"]
                ["reason_code"]["enum"]
            )
        }
        stage_order = {
            name: ordinal
            for ordinal, name in enumerate(
                SCHEMA["$defs"]["audit_root"]["properties"]
                ["variant_reason_counts"]["items"]["properties"]
                ["stage"]["enum"]
            )
        }
        variant_order = BEHAVIOR["taxonomy"]["audit_variant_codes"]
        observed_order = [
            (
                variant_order[row["variant"]],
                reason_order[row["reason_code"]],
                stage_order[row["stage"]],
            )
            for row in value["variant_reason_counts"]
        ]
        if observed_order != sorted(observed_order) or len(observed_order) != len(
            set(observed_order)
        ):
            raise TrustedV3ContractError("audit variant-reason order differs")
    elif name == "compact_root":
        if value["identity_sha256"] != self_digest(
            "compact_root", value, "identity_sha256"
        ):
            raise TrustedV3ContractError("compact root self hash differs")
        record = value["schedule"]["legacy_record"]
        legacy_body = dict(record)
        legacy_claimed = legacy_body.pop("identity_sha256", None)
        if legacy_claimed != hashlib.sha256(canonical_line(legacy_body)).hexdigest():
            raise TrustedV3ContractError("legacy schedule self hash differs")
        if value["schedule"]["legacy_identity_sha256"] != record["identity_sha256"]:
            raise TrustedV3ContractError("legacy schedule identity differs")
        if value["schedule"]["identity_sha256"] != self_digest(
            "schedule_binding", value["schedule"], "identity_sha256"
        ):
            raise TrustedV3ContractError("schedule binding identity differs")
        counts = value["state_counts"]
        expected_rows = int(counts["sampled_accepted"]) + int(
            counts["unsampled_assumed_valid"]
        )
        if int(value["row_count"]) != expected_rows or int(
            value["rows_file"]["row_count"]
        ) != expected_rows:
            raise TrustedV3ContractError("compact row/state counts differ")
        if value["fallback_policy"]["max_replacement_attempts"] != 16:
            raise TrustedV3ContractError("fallback replacement bound differs")
        _validate_source_closure_refs(value["source_closure"])
        validate_artifact_ref_identity(
            value["rows_file"], context="compact_rows_file"
        )
        validate_artifact_ref_identity(
            value["selection_audit"], context="compact_selection_audit"
        )
    elif name == "fallback_event":
        from .fallback import validate_fallback_event

        validate_fallback_event(value)
    elif name == "control_failure":
        if value["identity_sha256"] != self_digest(
            "control_failure", value, "identity_sha256"
        ):
            raise TrustedV3ContractError("control failure self hash differs")
    elif name == "ledger_segment":
        if value["identity_sha256"] != self_digest(
            "segment", value, "identity_sha256"
        ):
            raise TrustedV3ContractError("ledger segment self hash differs")
        if int(value["event_count"]) != int(value["event_file"]["row_count"]):
            raise TrustedV3ContractError("ledger event count differs")
        if int(value["checkpoint_step_stop_exclusive"]) <= int(
            value["checkpoint_step_start"]
        ):
            raise TrustedV3ContractError("ledger checkpoint interval is empty")
        validate_artifact_ref_identity(
            value["event_file"], context="ledger_event_file"
        )
    elif name == "checkpoint_binding":
        if value["identity_sha256"] != self_digest(
            "checkpoint", value, "identity_sha256"
        ):
            raise TrustedV3ContractError("checkpoint binding self hash differs")
        if len(value["counter_vector"]) != 39:
            raise TrustedV3ContractError("checkpoint counter width differs")
        for segment in value["segments"]:
            validate_artifact_ref_identity(
                segment, context="checkpoint_segment_ref"
            )
    elif name == "launch_receipt":
        if value["identity_sha256"] != self_digest(
            "launch_receipt", value, "identity_sha256"
        ):
            raise TrustedV3ContractError("launch receipt self hash differs")


def file_identity(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    snapshot = read_secure_regular_file(target)
    return {
        "size_bytes": int(snapshot.size_bytes),
        "sha256": snapshot.sha256,
        "st_dev": int(snapshot.device),
    }


def relative_file_ref(path: Path, root: Path) -> dict[str, Any]:
    root = ensure_real_directory(root)
    resolved = Path(path)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise TrustedV3ContractError("bound file escaped its declared root") from exc
    text = PurePosixPath(relative).as_posix()
    if not text or any(part in {"", ".", ".."} for part in PurePosixPath(text).parts):
        raise TrustedV3ContractError("bound path is not canonical relative POSIX")
    return {"relative_path": text, **file_identity(resolved)}


def require_free_space(path: str | Path, *, minimum_gib: int = 20) -> int:
    """Fail before a write when the destination filesystem is below its floor."""
    target = Path(path)
    anchor = target if target.exists() else target.parent
    free = int(shutil.disk_usage(anchor).free)
    if free < int(minimum_gib) * 1024**3:
        raise TrustedV3ContractError(
            f"less than {minimum_gib} GiB free at {anchor}: {free} bytes"
        )
    return free


def validate_legacy_source_closure(
    repository_root: str | Path = REPOSITORY_ROOT,
) -> dict[str, Any]:
    """Rehash all 204 frozen sources before any trusted-v3 publication."""
    try:
        root = ensure_real_directory(repository_root)
    except TrustedPathError as exc:
        raise TrustedV3ContractError("repository root contains a symlink") from exc
    closure = _load_sealed_json(LEGACY_SOURCE_CLOSURE_PATH)
    sources = closure.get("sources")
    if not isinstance(sources, list) or len(sources) != 204:
        raise TrustedV3ContractError("legacy source closure cardinality differs")
    seen: set[str] = set()
    for row in sources:
        if set(row) != {"path", "size_bytes", "sha256"}:
            raise TrustedV3ContractError("legacy source closure row schema differs")
        relative = str(row["path"])
        if relative in seen:
            raise TrustedV3ContractError("legacy source closure path is duplicated")
        seen.add(relative)
        path = root / relative
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise TrustedV3ContractError("legacy source path escaped repository") from exc
        try:
            snapshot = read_secure_regular_file(path, allow_empty=True)
        except TrustedPathError as exc:
            raise TrustedV3ContractError(
                f"legacy source path is unsafe: {relative}"
            ) from exc
        if snapshot.size_bytes != int(row["size_bytes"]) or snapshot.sha256 != row["sha256"]:
            raise TrustedV3ContractError(f"legacy source changed: {relative}")
    return closure


def selection_score(pair_key: str, *, stratum: str) -> bytes:
    domain = {
        "partial": "audit_partial",
        "complete_only": "audit_complete_only",
    }.get(stratum)
    if domain is None:
        raise TrustedV3ContractError("unknown selection stratum")
    key = pair_key_bytes(pair_key)
    return hashlib.sha256(DOMAINS[domain] + struct.pack(">I", len(key)) + key).digest()


def exact_stratified_selection(
    partial_keys: Iterable[str], complete_only_keys: Iterable[str]
) -> dict[str, Any]:
    spec = BEHAVIOR["sample_selection"]

    def select(values: Iterable[str], stratum: str) -> list[tuple[bytes, str]]:
        unique = set(values)
        expected = int(spec[stratum]["candidate_count"])
        if len(unique) != expected:
            raise TrustedV3ContractError(
                f"{stratum} candidate count differs: {len(unique)} != {expected}"
            )
        scored = sorted(
            ((selection_score(key, stratum=stratum), key) for key in unique),
            key=lambda item: (item[0], pair_key_bytes(item[1])),
        )
        return scored[: int(spec[stratum]["take_count"])]

    partial = select(partial_keys, "partial")
    complete = select(complete_only_keys, "complete_only")
    union = partial + complete
    selected_digest = domain_digest(
        "audit_selected",
        *(
            score + lp_utf8(key)
            for score, key in union
        ),
    )
    return {
        "partial": tuple(key for _, key in partial),
        "complete_only": tuple(key for _, key in complete),
        "scores": {key: score.hex() for score, key in union},
        "selected_sha256": selected_digest,
    }


def state_set_digest(state: str, ordered_keys: Sequence[str]) -> str:
    domain = {
        "sampled_accepted": "state_accepted",
        "sampled_rejected": "state_rejected",
        "unsampled_assumed_valid": "state_assumed",
    }.get(state)
    if domain is None:
        raise TrustedV3ContractError("unknown trust state")
    return domain_digest(domain, *(lp_utf8(key) for key in ordered_keys))


def wilson_upper_ppm(failures: int, total: int) -> int:
    if isinstance(failures, bool) or isinstance(total, bool) or not 0 <= failures <= total:
        raise TrustedV3ContractError("invalid Wilson count")
    if total <= 0:
        raise TrustedV3ContractError("Wilson denominator must be positive")
    with localcontext() as context:
        context.prec = 50
        z = Decimal("2.3263478740408408")
        n = Decimal(total)
        p = Decimal(failures) / n
        z2 = z * z
        center = p + z2 / (Decimal(2) * n)
        spread = z * (
            (p * (Decimal(1) - p) / n + z2 / (Decimal(4) * n * n)).sqrt()
        )
        upper = (center + spread) / (Decimal(1) + z2 / n)
        return int((upper * Decimal(1_000_000)).to_integral_value(rounding=ROUND_CEILING))


def fallback_cap_ppm(failures: int, total: int) -> int:
    upper = wilson_upper_ppm(failures, total)
    if 2 * upper > 10_000:
        raise TrustedV3ContractError("sampled failure rate exceeds publication gate")
    return max(3_200, 2 * upper)


def build_schedule_binding(
    pair_keys: Sequence[str], partial_membership: Sequence[bool], loads: Sequence[int]
) -> dict[str, Any]:
    schedule = TwoCohortSchedule(
        pair_keys, partial_membership, loads, seed=20260815
    )
    validate_schedule_record(
        schedule.record,
        pair_keys=pair_keys,
        partial_membership=partial_membership,
        physical_loads=loads,
    )
    body = {
        "schema_version": "pixal3d_slat_trusted_schedule_binding_v4",
        "legacy_record": schedule.record,
        "legacy_identity_sha256": schedule.identity_sha256,
    }
    body["identity_sha256"] = domain_digest(
        "schedule_binding", canonical_line(body)
    )
    return body


def hash_file_stream(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "ARTIFACT_SCHEMA_PATH",
    "BEHAVIOR",
    "BEHAVIOR_PATH",
    "CANONICAL_ENCODING",
    "DOMAINS",
    "LEGACY_SOURCE_CLOSURE_PATH",
    "REPOSITORY_ROOT",
    "SCHEMA",
    "TASK_ROOT",
    "TrustedV3ContractError",
    "build_schedule_binding",
    "canonical_body",
    "canonical_line",
    "domain_digest",
    "exact_stratified_selection",
    "fallback_cap_ppm",
    "file_identity",
    "hash_file_stream",
    "lp_utf8",
    "pair_key_bytes",
    "raw_digest",
    "relative_file_ref",
    "require_free_space",
    "selection_score",
    "self_digest",
    "sha256_bytes",
    "state_set_digest",
    "u8",
    "u32",
    "u64",
    "validate_artifact",
    "validate_artifact_semantics",
    "validate_legacy_source_closure",
    "validate_probe_observation",
    "wilson_upper_ppm",
    "with_self_digest",
]
