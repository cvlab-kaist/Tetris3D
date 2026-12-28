"""Strict Draft 2020-12 schema registry."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.cleanroom import read_regular_nofollow
from comob_v2.contracts.errors import SchemaError

SCHEMA_FILES: dict[str, str] = {
    "contract-v1": "contract-v1.schema.json",
    "base-semantic-config-v1": "base-semantic-config-v1.schema.json",
    "semantic-exception-v1": "semantic-exception-v1.schema.json",
    "semantic-authorization-v1": "semantic-authorization-v1.schema.json",
    "semantic-envelope-v1": "semantic-envelope-v1.schema.json",
    "scope-review-manifest-v1": "scope-review-manifest-v1.schema.json",
    "scope-review-decision-v1": "scope-review-decision-v1.schema.json",
    "cache-sample-bundle-v1": "cache-sample-bundle-v1.schema.json",
    "cache-config-v1": "cache-config-v1.schema.json",
    "cache-resource-projection-v1": "cache-resource-projection-v1.schema.json",
    "cache-storage-projection-v1": "cache-storage-projection-v1.schema.json",
    "full-cache-evidence-v1": "full-cache-evidence-v1.schema.json",
    "slice-f-evidence-v1": "slice-f-evidence-v1.schema.json",
    "slice-f-review-manifest-v1": "slice-f-review-manifest-v1.schema.json",
    "slice-f-review-decision-v1": "slice-f-review-decision-v1.schema.json",
    "resume-state-core-v1": "resume-state-core-v1.schema.json",
    "progress-pointer-v1": "progress-pointer-v1.schema.json",
    "operational-admission-v1": "operational-admission-v1.schema.json",
    "balance-policy-v1": "balance-policy-v1.schema.json",
    "balance-projection-definition-v1": "balance-projection-definition-v1.schema.json",
    "balance-measured-manifest-v1": "balance-measured-manifest-v1.schema.json",
    "balance-scene-authority-v1": "balance-scene-authority-v1.schema.json",
    "balance-storage-evidence-v1": "balance-storage-evidence-v1.schema.json",
    "balance-storage-projection-v1": "balance-storage-projection-v1.schema.json",
    "pilot-binding-v1": "pilot-binding-v1.schema.json",
    "projection-manifest-v1": "projection-manifest-v1.schema.json",
    "projection-gate-report-v1": "projection-gate-report-v1.schema.json",
    "balance-projection-result-v1": "balance-projection-result-v1.schema.json",
    "asset-snapshot-v1": "asset-snapshot-v1.schema.json",
    "cache-entry-v1": "cache-entry-v1.schema.json",
    "verified-cache-context-v1": "verified-cache-context-v1.schema.json",
    "rim-candidate-authority-v1": "rim-candidate-authority-v1.schema.json",
    "scene-recipe-v1": "scene-recipe-v1.schema.json",
    "run-state-v1": "run-state-v1.schema.json",
    "shard-manifest-v1": "shard-manifest-v1.schema.json",
    "audit-record-v1": "audit-record-v1.schema.json",
    "source-policy-v1": "source-policy-v1.schema.json",
    "source-root-map-v1": "source-root-map-v1.schema.json",
    "source-probe-scope-v1": "source-probe-scope-v1.schema.json",
    "source-probe-operational-v1": "source-probe-operational-v1.schema.json",
    "source-probe-execution-manifest-v1": "source-probe-execution-manifest-v1.schema.json",
    "source-probe-execution-decision-v1": "source-probe-execution-decision-v1.schema.json",
    "source-probe-claim-v1": "source-probe-claim-v1.schema.json",
    "source-probe-report-v1": "source-probe-report-v1.schema.json",
    "source-probe-ready-v1": "source-probe-ready-v1.schema.json",
    "source-record-v1": "source-record-v1.schema.json",
    "source-snapshot-v1": "source-snapshot-v1.schema.json",
}


def repository_root() -> Path:
    return Path(__file__).absolute().parents[3]


@lru_cache(maxsize=None)
def load_schema(schema_tag: str, schema_root: str | Path | None = None) -> Mapping[str, Any]:
    try:
        filename = SCHEMA_FILES[schema_tag]
    except KeyError as exc:
        raise SchemaError(f"unknown schema tag: {schema_tag!r}") from exc
    root = Path(schema_root).absolute() if schema_root is not None else repository_root() / "schemas"
    value = strict_loads(read_regular_nofollow(root / filename), require_canonical=False)
    if not isinstance(value, dict):
        raise SchemaError(f"schema document is not an object: {filename}")
    return value


def validate_record(
    record: Mapping[str, Any],
    *,
    expected_schema: str | None = None,
    schema_root: str | Path | None = None,
) -> bytes:
    if not isinstance(record, Mapping):
        raise SchemaError("record must be an object")
    schema_tag = record.get("schema")
    if not isinstance(schema_tag, str):
        raise SchemaError("record has no text schema tag")
    if expected_schema is not None and schema_tag != expected_schema:
        raise SchemaError(f"expected schema {expected_schema!r}, got {schema_tag!r}")
    schema = load_schema(schema_tag, schema_root)
    try:
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(schema)
        errors = sorted(validator.iter_errors(dict(record)), key=lambda error: list(error.absolute_path))
    except Exception as exc:
        if isinstance(exc, SchemaError):
            raise
        raise SchemaError(f"schema validation engine failed for {schema_tag}") from exc
    if errors:
        first = errors[0]
        path = "$" + "".join(f"[{part!r}]" for part in first.absolute_path)
        raise SchemaError(f"{schema_tag} validation failed at {path}: {first.message}")
    return canonical_dumps(dict(record))
