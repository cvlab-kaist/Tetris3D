"""Fail-closed CLI skeleton.  Only Slice A contract verification is live."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from comob_v2 import __version__
from comob_v2.assets.canonical import canonicalize_mesh
from comob_v2.assets.importer import import_glb_path
from comob_v2.catalog.admission import verify_probe_authority
from comob_v2.catalog.confined_fs import parse_absolute_path
from comob_v2.catalog.models import DEFAULT_CAPS
from comob_v2.catalog.probe import run_schema_probe_supervised
from comob_v2.catalog.publication import PublicationResult, PublicationSession
from comob_v2.contracts.authority import verify_pinned_documents
from comob_v2.contracts.admission import verify_development_scope
from comob_v2.contracts.canonical_json import canonical_dumps, strict_loads
from comob_v2.contracts.cleanroom import read_regular_nofollow, scan_production_tree
from comob_v2.contracts.contract_data import contract_bundle_hash, contract_file_hashes, load_contracts
from comob_v2.contracts.environment_lock import load_lock
from comob_v2.contracts.errors import CanonicalizationError, ContractError
from comob_v2.contracts.schemas import validate_record


def _repository_root(value: str | None) -> Path:
    if value is not None:
        return Path(value).absolute()
    return Path(__file__).absolute().parents[2]


def _emit(value: object) -> None:
    sys.stdout.buffer.write(canonical_dumps(value) + b"\n")


def _contracts_verify(args: argparse.Namespace) -> int:
    root = _repository_root(args.root)
    authorities = verify_pinned_documents(root)
    contracts = load_contracts(root)
    violations = scan_production_tree((root / "src" / "comob_v2").rglob("*.py"))
    if violations:
        raise ContractError("clean-room source scan failed: " + "; ".join(violations))
    lock = root / "locks" / "conda-linux-64.explicit.txt"
    load_lock(lock)
    lock_hash = hashlib.sha256(read_regular_nofollow(lock, max_bytes=1 << 20)).hexdigest()
    admission_path = root / "configs" / "admissions" / "slice-a-development-scope-v1.json"
    admission_data = read_regular_nofollow(admission_path, max_bytes=1 << 20)
    if not admission_data.endswith(b"\n") or admission_data.endswith(b"\n\n"):
        raise ContractError("development admission must end in exactly one LF")
    admission = strict_loads(admission_data[:-1], require_canonical=True)
    if not isinstance(admission, dict):
        raise ContractError("development admission must be an object")
    envelope_hash = verify_development_scope(root, admission)
    _emit(
        {
            "authority_count": len(authorities),
            "contract_bundle_hash": contract_bundle_hash(root),
            "contract_count": len(contracts),
            "contract_file_hashes": contract_file_hashes(root),
            "environment_lock_hash": lock_hash,
            "slice_a_development_envelope_hash": envelope_hash,
            "slice_a_development_file_hash": hashlib.sha256(admission_data).hexdigest(),
            "package_version": __version__,
            "schema": "contracts-verify-result-v1",
            "status": "PASS",
        }
    )
    return 0


def _blocked_dry_run(args: argparse.Namespace) -> int:
    if not args.dry_run:
        raise ContractError("mutating commands require --dry-run before their Slice is approved")
    _emit(
        {
            "command": args.command_path,
            "protected_bytes_written": 0,
            "reason": "dependent implementation slice is not approved",
            "schema": "blocked-dry-run-v1",
            "status": "BLOCKED",
        }
    )
    return 2


def _load_repository_record(
    repository_root: Path,
    value: str,
    expected_schema: str,
    *,
    max_bytes: int = 2 << 20,
) -> dict[str, object]:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = repository_root / candidate
    candidate = candidate.absolute()
    try:
        candidate.relative_to(repository_root)
    except ValueError as exc:
        raise ContractError("catalog admission records must be inside the repository") from exc
    data = read_regular_nofollow(candidate, max_bytes=max_bytes)
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ContractError(f"{expected_schema} must end in exactly one LF")
    value_record = strict_loads(data[:-1], require_canonical=True)
    if not isinstance(value_record, dict):
        raise ContractError(f"{expected_schema} must contain one object")
    validate_record(value_record, expected_schema=expected_schema)
    return value_record


def _publication_cli_record(
    result: PublicationResult,
    *,
    counters: dict[str, int] | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "claim_hash": result.claim_hash,
        "schema": "catalog-schema-probe-result-v1",
        "status": result.status,
    }
    for field in (
        "report_semantic_hash",
        "report_sha256",
        "ready_hash",
        "ready_file_sha256",
        "sealed_directory_hash",
    ):
        value = getattr(result, field)
        if value is not None:
            record[field] = value
    if counters is not None:
        record["operational_counters"] = counters
    return record


def _catalog_snapshot(args: argparse.Namespace) -> int:
    root = _repository_root(args.repository_root)
    record_specs = {
        "semantic_envelope": (args.semantic_envelope, "semantic-envelope-v1"),
        "source_policy": (args.source_policy, "source-policy-v1"),
        "source_root_map": (args.source_root_map, "source-root-map-v1"),
        "probe_scope": (args.probe_scope, "source-probe-scope-v1"),
        "implementation_manifest": (args.implementation_manifest, "scope-review-manifest-v1"),
        "implementation_decision": (args.implementation_decision, "scope-review-decision-v1"),
        "base_operational": (args.base_operational, "operational-admission-v1"),
        "probe_operational": (args.probe_operational, "source-probe-operational-v1"),
        "execution_manifest": (args.execution_manifest, "source-probe-execution-manifest-v1"),
        "execution_decision": (args.execution_decision, "source-probe-execution-decision-v1"),
    }
    records = {
        name: _load_repository_record(root, path, schema)
        for name, (path, schema) in record_specs.items()
    }
    authority = verify_probe_authority(
        repository_root=str(root),
        expected_execution_decision_sha256=args.expected_execution_decision_sha256,
        control_instruction_paths=tuple(args.control_instruction),
        caps=DEFAULT_CAPS,
        **records,
    )

    source_root_map = records["source_root_map"]
    for entry in source_root_map["roots"]:
        parse_absolute_path(entry["path"], DEFAULT_CAPS)
    parse_absolute_path(source_root_map["manifest"]["path"], DEFAULT_CAPS)
    if len(args.control_instruction) > 64:
        raise ContractError("source control instruction count cap exceeded")
    control_path_bytes = tuple(path.encode("utf-8", "strict") for path in args.control_instruction)
    if len(set(control_path_bytes)) != len(control_path_bytes):
        raise ContractError("duplicate source control instruction path")
    for path in args.control_instruction:
        parse_absolute_path(path, DEFAULT_CAPS)
    parse_absolute_path(args.output_root, DEFAULT_CAPS)

    base_operational = records["base_operational"]
    for name, expected in base_operational["native_thread_env"].items():
        if os.environ.get(name) != expected:
            raise ContractError(f"native thread environment mismatch: {name}")

    with PublicationSession(
        output_root=args.output_root,
        base_operational=base_operational,
        authority=authority,
        caps=DEFAULT_CAPS,
    ) as publication:
        existing = publication.inspect(
            expected_sealed_directory_hash=args.expected_sealed_directory_hash,
        )
        if existing is not None:
            _emit(_publication_cli_record(existing, counters=publication.counters.record()))
            return 0 if existing.status == "ALREADY_SEALED" else 2
        if args.dry_run:
            _emit(
                {
                    "configured_source_opens": 0,
                    "protected_bytes_written": 0,
                    "schema": "catalog-schema-probe-result-v1",
                    "status": "DRY_RUN_ADMITTED",
                }
            )
            return 0
        publication.claim()
        publication.authorize_source_dispatch()
        probe = run_schema_probe_supervised(
            source_policy=records["source_policy"],
            source_root_map=source_root_map,
            expected_control_instruction_set_hash=authority.control_instruction_set_hash,
            control_instruction_paths=tuple(args.control_instruction),
            caps=DEFAULT_CAPS,
            affinity_cpu=base_operational["affinity"][0],
        )
        publication.absorb_probe_counters(probe.counters)
        result = publication.publish(probe.report)
        _emit(_publication_cli_record(result, counters=publication.counters.record()))
        return 0


def _catalog_canonicalize(args: argparse.Namespace) -> int:
    """Run the small C2 core for one inspectable static GLB."""

    try:
        imported = import_glb_path(args.input)
        solid = canonicalize_mesh(imported.vertices, imported.faces)
    except CanonicalizationError as exc:
        _emit(
            {
                "reason": str(exc),
                "rejection_code": getattr(exc, "code", "asset_canonicalization_failed"),
                "schema": "asset-canonicalize-result-v1",
                "source": args.source,
                "status": "REJECTED",
            }
        )
        return 2
    _emit(
        {
            "asset_id": solid.asset_id,
            "component_count": solid.component_count,
            "face_count": solid.face_count,
            "imported_instance_count": imported.instance_count,
            "imported_node_count": imported.node_count,
            "removed_degenerate_faces": solid.removed_degenerate_faces,
            "removed_duplicate_faces": solid.removed_duplicate_faces,
            "schema": "asset-canonicalize-result-v1",
            "source": args.source,
            "status": "ACCEPTED",
            "vertex_count": solid.vertex_count,
        }
    )
    return 0


def _add_blocked_parser(subparsers: argparse._SubParsersAction, name: str, command_path: str) -> None:
    parser = subparsers.add_parser(name)
    parser.add_argument("--dry-run", action="store_true", required=False)
    parser.set_defaults(handler=_blocked_dry_run, command_path=command_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="comob-v2", allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    top = parser.add_subparsers(dest="top", required=True)

    contracts = top.add_parser("contracts", allow_abbrev=False)
    contracts_sub = contracts.add_subparsers(dest="contracts_command", required=True)
    verify = contracts_sub.add_parser("verify", allow_abbrev=False)
    verify.add_argument("--root")
    verify.set_defaults(handler=_contracts_verify)

    catalog = top.add_parser("catalog", allow_abbrev=False)
    catalog_sub = catalog.add_subparsers(dest="catalog_command", required=True)
    snapshot = catalog_sub.add_parser("snapshot", allow_abbrev=False)
    snapshot.add_argument("--schema-probe", action="store_true", required=True)
    snapshot.add_argument("--repository-root")
    snapshot.add_argument("--semantic-envelope", required=True)
    snapshot.add_argument("--source-policy", required=True)
    snapshot.add_argument("--source-root-map", required=True)
    snapshot.add_argument("--probe-scope", required=True)
    snapshot.add_argument("--implementation-manifest", required=True)
    snapshot.add_argument("--implementation-decision", required=True)
    snapshot.add_argument("--base-operational", required=True)
    snapshot.add_argument("--probe-operational", required=True)
    snapshot.add_argument("--execution-manifest", required=True)
    snapshot.add_argument("--execution-decision", required=True)
    snapshot.add_argument("--expected-execution-decision-sha256", required=True)
    snapshot.add_argument("--expected-sealed-directory-hash")
    snapshot.add_argument("--output-root", required=True)
    snapshot.add_argument("--control-instruction", action="append", default=[])
    snapshot.add_argument("--dry-run", action="store_true")
    snapshot.set_defaults(handler=_catalog_snapshot, command_path="catalog snapshot")

    canonicalize = catalog_sub.add_parser("canonicalize", allow_abbrev=False)
    canonicalize.add_argument("--input", required=True)
    canonicalize.add_argument(
        "--source",
        choices=("TRELLIS", "3D_FRONT"),
        default="TRELLIS",
    )
    canonicalize.set_defaults(handler=_catalog_canonicalize, command_path="catalog canonicalize")

    cache = top.add_parser("cache", allow_abbrev=False)
    cache_sub = cache.add_subparsers(dest="cache_command", required=True)
    _add_blocked_parser(cache_sub, "build", "cache build")
    _add_blocked_parser(cache_sub, "audit", "cache audit")

    audit = top.add_parser("audit", allow_abbrev=False)
    audit_sub = audit.add_subparsers(dest="audit_command", required=True)
    _add_blocked_parser(audit_sub, "run", "audit run")

    for name in ("generate", "resume", "materialize", "benchmark"):
        _add_blocked_parser(top, name, name)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except ContractError as exc:
        sys.stderr.write(json.dumps({"status": "ERROR", "error": str(exc)}, sort_keys=True) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
