"""Deterministic multiprocessing tag materializer for the full source catalog."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import resource
import time
from typing import Iterable

from comob_v2.assets.canonical import AssetRejected, canonicalize_mesh
from comob_v2.assets.front_decode import decode_front_occurrence
from comob_v2.assets.importer import ImportRejected, import_glb_bytes
from comob_v2.assets.multiformat import import_alembic_path, import_assimp_path
from comob_v2.catalog.front import FrontOccurrenceRecord, read_front_room_nofollow
from comob_v2.catalog.payload import ConfinedRootSet, materialized_decoder_payload
from comob_v2.catalog.trellis import (
    TERMINAL_ORDER,
    TrellisManifestRow,
    TrellisRejected,
    parse_trellis_manifest,
)
from comob_v2.contracts.canonical_json import canonical_dumps
from comob_v2.contracts.cavity_v2 import (
    FRAMING_SHA256_HEX,
    PRIMARY_SHA256_HEX,
    verify_cavity_v2_bundle,
)
from comob_v2.contracts.errors import ContractError
from comob_v2.descriptors.cavity import build_cavity_descriptors
from comob_v2.descriptors.core import build_asset_descriptors
from comob_v2.descriptors.proxy import (
    build_collision_proxy,
    build_surface_collision_proxy,
    cavity_proxy_valid,
)
from comob_v2.descriptors.tag_bridge import tag_evidence_from_descriptors
from comob_v2.tags.contract import load_tag_contract
from comob_v2.tags.evaluator import (
    CavityEvidence,
    materialize_tags,
    materialize_unresolved_tags,
)
from comob_v2.tags.general import (
    GENERAL_ROLE_CONTRACT_PATH,
    GENERAL_TRELLIS_DECODER_CONTRACT,
    build_general_rigid_bundle,
    general_asset_id,
    general_contract_sha256,
    load_general_role_contract,
)
from comob_v2.tags.surface_cavity import (
    detect_surface_cavities,
    load_surface_cavity_contract,
    surface_cavity_contract_sha256,
    surface_cavity_record,
)


DEFAULT_TRELLIS_ROOTS = ()
DEFAULT_SHARD_SIZE = 4096
PRODUCTION_TARGET_COUNT = 100_000
PRODUCTION_CHECKPOINT_COUNT = 10_000
GENERAL_ONLY_TIMEOUT_MULTIPLIER = 3.0
GENERAL_ONLY_WORKER_LIMIT = 8
_ROOT_SET: ConfinedRootSet | None = None
_FRONT_ROOT: str | None = None
_REPEAT_PROXY = True
STRICT_ENRICHMENT_MAX_NODES = 128
STRICT_ENRICHMENT_MAX_VERTICES = 200_000
STRICT_ENRICHMENT_MAX_FACES = 200_000
_NATIVE_THREAD_ENV = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class TagTask:
    item_id: str
    kind: str
    partition: str
    trellis: TrellisManifestRow | None = None
    front: FrontOccurrenceRecord | None = None
    front_group_id: str | None = None
    front_multiplicity: int = 1
    front_category_counts: tuple[tuple[str, int], ...] = ()
    gltf_input_binding: tuple[str, str] | None = None


def _fraction_record(value: Fraction) -> dict[str, int]:
    return {"den": value.denominator, "num": value.numerator}


def _oracle_record(audit) -> dict[str, object]:
    return {
        "N": audit.size,
        "rows": [
            {
                "digest": row.digest.hex(),
                "distance_class_code": row.distance_class_code,
                "present": int(row.present),
                "region_code": row.region_code,
                "winding_binary64_be_bits": row.winding_binary64_be_bits.hex(),
                "winding_class_code": row.winding_class_code,
                "x": row.x,
                "y": row.y,
                "z_index": row.z_index,
            }
            for row in audit.rows
        ],
        "selected_columns": [list(row) for row in audit.selected_columns],
        "selection_set_digest": audit.selection_set_digest.hex(),
    }


def _worker_initialize(
    trellis_roots: tuple[str, ...],
    front_root: str,
    tag_contract_path: str,
    repeat_proxy: bool,
    load_legacy_contracts: bool = True,
) -> None:
    global _ROOT_SET, _FRONT_ROOT, _REPEAT_PROXY
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = "1"
    _ROOT_SET = ConfinedRootSet(trellis_roots)
    _ROOT_SET.__enter__()
    _FRONT_ROOT = front_root
    _REPEAT_PROXY = repeat_proxy
    load_general_role_contract()
    if load_legacy_contracts:
        load_tag_contract(tag_contract_path)
        load_surface_cavity_contract()
        verify_cavity_v2_bundle()


def _decode_task(task: TagTask):
    if task.kind == "trellis":
        if task.trellis is None or _ROOT_SET is None:
            raise ContractError("Trellis worker state is not initialized")
        if task.trellis.route_suffix == ".gltf":
            if task.gltf_input_binding is None:
                raise ContractError("textual GLTF task lacks its preflight binding")
            binding_status, binding_value = task.gltf_input_binding
            if binding_status == "rejected":
                raise TrellisRejected(
                    binding_value, "textual GLTF source was unavailable at preflight"
                )
            if binding_status != "available":
                raise ContractError("textual GLTF preflight binding is invalid")
        payload = _ROOT_SET.verify(task.trellis)
        payload = _ROOT_SET.reverify(payload)
        if (
            task.trellis.route_suffix == ".gltf"
            and payload.bundle_digest != task.gltf_input_binding[1]
        ):
            raise TrellisRejected(
                "gltf_sidecar_changed_before_decode",
                "textual GLTF bundle differs from the run binding",
            )
        if task.trellis.decoder_id == "C2_GLB_V1":
            return import_glb_bytes(payload.primary), len(payload.primary)
        with materialized_decoder_payload(payload) as path:
            if task.trellis.decoder_id in {"ASSIMP_STATIC_V1", "ASSIMP_GLTF_BUNDLE_V1"}:
                imported = import_assimp_path(path)
            elif task.trellis.decoder_id == "BPY_ALEMBIC_V1":
                imported = import_alembic_path(path)
            else:
                raise ContractError("unknown approved decoder route")
        return imported, len(payload.primary) + sum(len(value) for _, value in payload.sidecar_bytes)
    if task.kind == "front":
        if task.front is None or _FRONT_ROOT is None:
            raise ContractError("3D-FRONT worker state is not initialized")
        room = read_front_room_nofollow(_FRONT_ROOT, task.front.room_relative_path)
        return decode_front_occurrence(room, task.front).mesh, len(room)
    raise ContractError("unknown tagging task kind")


def _task_provenance(task: TagTask) -> dict[str, object]:
    if task.trellis is not None:
        result: dict[str, object] = {
            "declared_sha256": task.trellis.declared_sha256,
            "declared_size": task.trellis.declared_size,
            "manifest_ordinal": task.trellis.ordinal,
            "route_suffix": task.trellis.route_suffix,
        }
        if task.trellis.route_suffix == ".gltf":
            if task.gltf_input_binding is None:
                raise ContractError("textual GLTF provenance lacks its input binding")
            status, value = task.gltf_input_binding
            result["gltf_input_binding"] = (
                {"bundle_digest": value, "status": status}
                if status == "available"
                else {"failure_code": value, "status": status}
            )
        return result
    if task.front is not None:
        return {
            "category_counts": dict(task.front_category_counts),
            "front_group_id": task.front_group_id,
            "multiplicity": task.front_multiplicity,
            "representative_source_record_id": task.front.source_record_id,
            "uuid": task.front.uuid,
        }
    raise ContractError("tagging task has no source provenance")


def _general_asset_id(task: TagTask) -> str:
    if task.trellis is not None:
        primary_identity = task.trellis.declared_sha256
        if task.trellis.route_suffix == ".gltf":
            if (
                task.gltf_input_binding is None
                or task.gltf_input_binding[0] != "available"
            ):
                raise ContractError("textual GLTF has no available geometry binding")
            primary_identity = task.gltf_input_binding[1]
        return general_asset_id(
            kind="trellis",
            primary_identity=primary_identity,
            decoder_id=(
                task.trellis.route_suffix
                + ":"
                + task.trellis.decoder_id
                + ":"
                + GENERAL_TRELLIS_DECODER_CONTRACT
            ),
        )
    if task.front is not None and task.front_group_id is not None:
        return general_asset_id(
            kind="front",
            primary_identity=task.front_group_id,
            decoder_id="FRONT_GLTF_ACCESSOR_V1",
        )
    raise ContractError("tagging task has no general asset identity")


def _binding_record(task: TagTask) -> dict[str, object]:
    if task.trellis is None or task.trellis.route_suffix != ".gltf":
        raise ContractError("only textual GLTF tasks have live input bindings")
    if task.gltf_input_binding is None:
        raise ContractError("textual GLTF task is not preflight-bound")
    status, value = task.gltf_input_binding
    binding = (
        {"bundle_digest": value, "status": status}
        if status == "available"
        else {"failure_code": value, "status": status}
    )
    return {"binding": binding, "item_id": task.item_id}


def _binding_set(tasks: tuple[TagTask, ...]) -> tuple[dict[str, object], ...]:
    return tuple(
        _binding_record(task)
        for task in sorted(tasks, key=lambda row: row.item_id.encode("ascii"))
        if task.trellis is not None and task.trellis.route_suffix == ".gltf"
    )


def bind_gltf_inputs(
    tasks: tuple[TagTask, ...],
    trellis_roots: tuple[str, ...],
    *,
    workers: int,
) -> tuple[TagTask, ...]:
    """Freeze every live textual-GLTF geometry bundle before run identity."""

    gltf_tasks = tuple(
        task
        for task in tasks
        if task.trellis is not None and task.trellis.route_suffix == ".gltf"
    )
    if not gltf_tasks:
        return tasks
    bindings: dict[str, tuple[str, str]] = {}
    with ConfinedRootSet(trellis_roots) as roots:
        def bind_one(task: TagTask) -> tuple[str, tuple[str, str]]:
            try:
                payload = roots.reverify(roots.verify(task.trellis))
            except TrellisRejected as exc:
                return task.item_id, ("rejected", exc.code)
            if payload.bundle_digest is None:
                raise ContractError("textual GLTF verification lacks a bundle digest")
            return task.item_id, ("available", payload.bundle_digest)

        with ThreadPoolExecutor(max_workers=min(workers, len(gltf_tasks))) as executor:
            for index, (item_id, binding) in enumerate(
                executor.map(bind_one, gltf_tasks), start=1
            ):
                bindings[item_id] = binding
                if index % 512 == 0:
                    print(
                        f"tagging: gltf_preflight={index:,}/{len(gltf_tasks):,}",
                        flush=True,
                    )
    return tuple(
        replace(task, gltf_input_binding=bindings[task.item_id])
        if task.item_id in bindings
        else task
        for task in tasks
    )


def _strict_enrichment_allowed(imported, general_rigid) -> bool:
    return (
        imported.node_count <= STRICT_ENRICHMENT_MAX_NODES
        and general_rigid["referenced_vertex_count"]
        <= STRICT_ENRICHMENT_MAX_VERTICES
        and len(imported.faces) <= STRICT_ENRICHMENT_MAX_FACES
    )


def _rejection_record(task: TagTask, stage: str, code: str) -> dict[str, object]:
    return {
        "failure_code": code,
        "failure_stage": stage,
        "item_id": task.item_id,
        "kind": task.kind,
        "partition": task.partition,
        "provenance": _task_provenance(task),
        "schema": "comob-v2-tag-item-v1",
        "status": "rejected",
    }


def _tag_one(
    task: TagTask, *, general_only: bool = False
) -> tuple[bytes, dict[str, object]]:
    started = time.monotonic()
    stage_started = started
    timings: dict[str, float] = {}
    source_bytes = 0
    try:
        imported, source_bytes = _decode_task(task)
        timings["decode"] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        asset_id = _general_asset_id(task)
        general_rigid, general_surface = build_general_rigid_bundle(
            asset_id, imported.vertices, imported.faces
        )
        timings["general_envelope"] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        surface_candidates = detect_surface_cavities(asset_id, general_surface)
        timings["surface_cavity"] = time.monotonic() - stage_started

        strict_failure: dict[str, object] | None = None
        strict_solid_id: str | None = None
        solid = None
        proxy = None
        descriptors = None
        cavities = ()
        valid_cavities = frozenset()
        cavity_failures: dict[str, int] = {}
        cavity_work_counts: dict[str, int] = {}
        scout_pose_count = 0
        routed_pose_count = 0
        if general_only:
            strict_failure = {
                "code": "strict_enrichment_skipped_after_worker_failure",
                "stage": "strict_route",
            }
        elif not _strict_enrichment_allowed(imported, general_rigid):
            strict_failure = {
                "code": "strict_enrichment_complexity_limit",
                "stage": "strict_route",
            }
        else:
            try:
                stage_started = time.monotonic()
                strict_solid = canonicalize_mesh(imported.vertices, imported.faces)
                timings["canonicalize"] = time.monotonic() - stage_started
                strict_solid_id = strict_solid.asset_id
                # Tag decisions use one source-content identity regardless of
                # whether strict solid enrichment happens to be available.
                solid = replace(strict_solid, asset_id=asset_id)
                stage_started = time.monotonic()
                proxy = build_collision_proxy(
                    solid, repeat_determinism_check=_REPEAT_PROXY
                )
                timings["proxy"] = time.monotonic() - stage_started
                stage_started = time.monotonic()
                descriptors = build_asset_descriptors(
                    solid, global_proxy_valid=proxy.valid
                )
                timings["descriptors"] = time.monotonic() - stage_started
                stage_started = time.monotonic()
                if descriptors.shape.convex_hull_to_material_volume <= 1.0 + 1e-10:
                    cavity_failures = {"convex_no_cavity": 1}
                    scout_pose_count = len(descriptors.stable_poses)
                else:
                    cavity_result = build_cavity_descriptors(descriptors)
                    cavities = cavity_result.cavities
                    cavity_failures = dict(cavity_result.failure_counts)
                    cavity_work_counts = dict(cavity_result.work_counts)
                    scout_pose_count = cavity_result.scout_pose_count
                    routed_pose_count = cavity_result.routed_pose_count
                timings["cavity"] = time.monotonic() - stage_started
                stage_started = time.monotonic()
                cavity_evidence = tuple(
                    CavityEvidence(row.cavity_id, row.converged_96_192)
                    for row in cavities
                )
                valid_cavities = frozenset(
                    row.cavity_id
                    for row in cavities
                    if cavity_proxy_valid(row, proxy)
                )
                evidence = tag_evidence_from_descriptors(
                    descriptors,
                    cavities=cavity_evidence,
                    cavity_proxy_valid_by_scale={
                        index: valid_cavities for index in range(8)
                    },
                )
                asset_tags, scale_tags = materialize_tags(evidence)
                timings["tags"] = time.monotonic() - stage_started
            except AssetRejected as exc:
                strict_failure = {"code": exc.code, "stage": "canonicalize"}
            except MemoryError:
                strict_failure = {"code": "memory_error", "stage": "strict_route"}
            except ContractError as exc:
                strict_failure = {
                    "code": "contract_error_"
                    + hashlib.sha256(str(exc).encode("utf-8")).hexdigest()[:16],
                    "stage": "strict_route",
                }
            except Exception as exc:
                strict_failure = {
                    "code": "unexpected_"
                    + type(exc).__name__.lower()
                    + "_"
                    + hashlib.sha256(
                        str(exc).encode("utf-8", "replace")
                    ).hexdigest()[:12],
                    "stage": "strict_route",
                }

        if strict_failure is not None:
            asset_tags, scale_tags = materialize_unresolved_tags(asset_id)
            solid = None
            proxy = None
            descriptors = None
            cavities = ()
            valid_cavities = frozenset()
            strict_solid_id = None
            cavity_failures = {"strict_solid_unavailable": 1}
            cavity_work_counts = {}
            scout_pose_count = 0
            routed_pose_count = 0

        surface_proxy = proxy if proxy is not None and proxy.valid else None
        surface_proxy_authority = (
            "strict_coacd_v1" if surface_proxy is not None else None
        )
        if surface_candidates and surface_proxy is None:
            stage_started = time.monotonic()
            surface_proxy = build_surface_collision_proxy(
                asset_id,
                general_surface,
                repeat_determinism_check=_REPEAT_PROXY,
            )
            surface_proxy_authority = "surface_coacd_v1"
            timings["surface_proxy"] = time.monotonic() - stage_started
        surface_cavity = surface_cavity_record(
            asset_id,
            general_surface,
            surface_candidates,
            proxy=surface_proxy,
            proxy_authority=surface_proxy_authority,
        )

        if solid is None:
            canonical_record: dict[str, object] = {
                "component_count": 0,
                "face_count": general_rigid["retained_face_count"],
                "intrinsic_extent": {"den": 1, "num": 1},
                "mode": "general_surface_v1",
                "strict_asset_id": None,
                "vertex_count": general_rigid["referenced_vertex_count"],
            }
            proxy_record: dict[str, object] = {
                "authority": "general_envelope_aabb_v1",
                "failure_reason": None,
                "part_count": 1,
                "proxy_hash": general_rigid["envelope_id"],
                "valid": True,
            }
        else:
            spans = tuple(
                int(np_max - np_min)
                for np_min, np_max in zip(
                    np_minimum(solid.vertices_int),
                    np_maximum(solid.vertices_int),
                    strict=True,
                )
            )
            canonical_record = {
                "component_count": solid.component_count,
                "face_count": solid.face_count,
                "intrinsic_extent": _fraction_record(
                    Fraction(max(spans), 1_000_000_000)
                ),
                "mode": "strict_closed_solid_v1",
                "strict_asset_id": strict_solid_id,
                "vertex_count": solid.vertex_count,
            }
            proxy_record = {
                "authority": "strict_coacd_v1",
                "failure_reason": proxy.reason,
                "part_count": proxy.part_count,
                "proxy_hash": proxy.proxy_hash,
                "valid": proxy.valid,
            }

        record: dict[str, object] = {
            "asset_id": asset_id,
            "asset_tags": [row.record() for row in asset_tags],
            "canonical": canonical_record,
            "cavity": {
                "count": len(cavities),
                "failure_counts": cavity_failures,
                "work_counts": cavity_work_counts,
                "proxy_valid_count": len(valid_cavities),
                "routed_pose_count": routed_pose_count,
                "rows": [
                    {
                        "cavity_id": row.cavity_id,
                        "depth_cells": row.fine.maximum_depth_cells,
                        "floor_face_ids": list(row.fine.floor.floor_face_ids),
                        "floor_face_ties": [
                            {"face_ids": list(face_ids), "x": x, "y": y}
                            for (y, x), face_ids in sorted(
                                row.fine.floor.floor_face_ties.items()
                            )
                        ],
                        "floor_z": _fraction_record(row.fine.floor.floor_z),
                        "heightfield_cavity_v2_framing_sha256": FRAMING_SHA256_HEX,
                        "heightfield_cavity_v2_primary_sha256": PRIMARY_SHA256_HEX,
                        "opening_column_count": len(row.fine.component_columns),
                        "opening_inradius_cells": row.fine.opening_inradius_cells,
                        "rim_face_ids": list(row.fine.rim_face_ids),
                        "spill_z": _fraction_record(row.fine.spill_z),
                        "stable_pose_id": row.stable_pose_id,
                        "wall_face_ids": list(row.fine.wall_face_ids),
                        "oracle_audits": {
                            "N32": _oracle_record(row.scout_audit),
                            "N96": _oracle_record(row.coarse.audit),
                            "N192": _oracle_record(row.fine.audit),
                        },
                        "flood_certificates": {
                            "N96_hex": row.coarse.flood_certificate_bytes.hex(),
                            "N96_sha256": hashlib.sha256(
                                row.coarse.flood_certificate_bytes
                            ).hexdigest(),
                            "N192_hex": row.fine.flood_certificate_bytes.hex(),
                            "N192_sha256": hashlib.sha256(
                                row.fine.flood_certificate_bytes
                            ).hexdigest(),
                        },
                    }
                    for row in cavities
                ],
                "scout_pose_count": scout_pose_count,
            },
            "general_rigid": general_rigid,
            "item_id": task.item_id,
            "kind": task.kind,
            "partition": task.partition,
            "provenance": _task_provenance(task),
            "proxy": proxy_record,
            "scale_tags": [row.record() for row in scale_tags],
            "schema": "comob-v2-tag-item-v1",
            "status": "tagged",
            "strict_evidence": {
                "asset_id": strict_solid_id,
                "failure": strict_failure,
                "status": "unavailable" if strict_failure is not None else "available",
            },
            "surface_cavity": surface_cavity,
        }
    except TrellisRejected as exc:
        record = _rejection_record(task, "source", exc.code)
    except ImportRejected as exc:
        record = _rejection_record(task, "decode", exc.code)
    except AssetRejected as exc:
        record = _rejection_record(task, "canonicalize", exc.code)
    except MemoryError:
        record = _rejection_record(task, "infrastructure", "memory_error")
    except ContractError as exc:
        record = _rejection_record(
            task,
            "descriptor",
            "contract_error_" + hashlib.sha256(str(exc).encode("utf-8")).hexdigest()[:16],
        )
    except Exception as exc:
        record = _rejection_record(
            task,
            "infrastructure",
            "unexpected_"
            + type(exc).__name__.lower()
            + "_"
            + hashlib.sha256(str(exc).encode("utf-8", "replace")).hexdigest()[:12],
        )
    elapsed = time.monotonic() - started
    maxrss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    completed_attempt = {
        "disposition": "completed",
        "elapsed_seconds": elapsed,
        "maxrss_kib": maxrss_kib,
        "source_bytes": source_bytes,
    }
    telemetry = {
        "attempt_count": 1,
        "attempts": [completed_attempt],
        "elapsed_seconds": elapsed,
        "item_id": task.item_id,
        "maxrss_kib": maxrss_kib,
        "schema": "comob-v2-tag-telemetry-v1",
        "source_bytes": source_bytes,
        "status": record["status"],
        "timings": timings,
    }
    return canonical_dumps(record), telemetry


def np_minimum(values):
    # Local imports keep worker initialization in control of native thread env.
    import numpy as np

    return tuple(int(value) for value in np.min(values, axis=0))


def np_maximum(values):
    import numpy as np

    return tuple(int(value) for value in np.max(values, axis=0))


def _front_record(value: dict[str, object]) -> FrontOccurrenceRecord:
    return FrontOccurrenceRecord(
        source_record_id=value["source_record_id"],
        room_id=value["room_id"],
        room_relative_path=value["room_relative_path"],
        room_size=value["room_size"],
        room_sha256=value["room_sha256"],
        room_instance_path=tuple(tuple(pair) for pair in value["room_instance_path"]),
        uuid=value["uuid"],
        node_name=value["node_name"],
        category_hint=value["category_hint"],
        accessor_collection_sha256=value["accessor_collection_sha256"],
        primitive_count=value["primitive_count"],
    )


def load_tasks(
    manifest_path: Path,
    front_groups_path: Path,
    *,
    sample_membership_path: Path | None,
) -> tuple[TagTask, ...]:
    trellis_rows = parse_trellis_manifest(manifest_path.read_bytes())
    trellis_by_id = {row.source_record_id: row for row in trellis_rows}
    front_by_id: dict[str, TagTask] = {}
    for raw in front_groups_path.read_bytes().splitlines():
        value = json.loads(raw)
        representative = _front_record(value["representative"])
        task = TagTask(
            item_id=value["front_group_id"],
            kind="front",
            partition="3D_FRONT",
            front=representative,
            front_group_id=value["front_group_id"],
            front_multiplicity=value["multiplicity"],
            front_category_counts=tuple(sorted(value["category_counts"].items())),
        )
        front_by_id[task.item_id] = task
    all_tasks = [
        TagTask(
            item_id=row.source_record_id,
            kind="trellis",
            partition=row.partition,
            trellis=row,
        )
        for row in trellis_rows
    ]
    all_tasks.extend(front_by_id.values())
    preserve_order = False
    if sample_membership_path is None:
        tasks = all_tasks
    else:
        membership = json.loads(sample_membership_path.read_bytes())
        preserve_order = membership.get("schema") == (
            "comob-v2-production-tagging-membership-v1"
        )
        if preserve_order:
            from comob_v2.pipeline.membership import (
                validate_production_membership_against_catalog,
            )

            validate_production_membership_against_catalog(
                membership,
                ((task.partition, task.item_id) for task in all_tasks),
            )
            if membership["manifest_sha256"] != _sha256_file(manifest_path):
                raise ContractError("production membership manifest binding differs")
            if membership["front_groups_sha256"] != _sha256_file(front_groups_path):
                raise ContractError("production membership 3D-FRONT binding differs")
        tasks = []
        for partition, item_id in membership["item_ids"]:
            if partition == "3D_FRONT":
                try:
                    tasks.append(front_by_id[item_id])
                except KeyError as exc:
                    raise ContractError("sample references an unknown 3D-FRONT group") from exc
            else:
                try:
                    row = trellis_by_id[item_id]
                except KeyError as exc:
                    raise ContractError("sample references an unknown Trellis row") from exc
                if preserve_order and row.partition != partition:
                    raise ContractError("production membership partition binding differs")
                tasks.append(
                    TagTask(item_id, "trellis", row.partition, trellis=row)
                )
    ordered = (
        tuple(tasks)
        if sample_membership_path is not None and preserve_order
        else tuple(sorted(tasks, key=lambda row: row.item_id.encode("ascii")))
    )
    if len({row.item_id for row in ordered}) != len(ordered):
        raise ContractError("tagging membership contains duplicate item IDs")
    return ordered


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _implementation_sha256() -> str:
    example_path = _REPOSITORY_ROOT / "src" / "comob_v2" / "pipeline" / "examples.py"
    paths = tuple(
        sorted(
            (
                *(
                    path
                    for path in (_REPOSITORY_ROOT / "src" / "comob_v2").rglob("*.py")
                    if path != example_path
                ),
                *(_REPOSITORY_ROOT / "configs").rglob("*.json"),
            ),
            key=lambda path: path.relative_to(_REPOSITORY_ROOT)
            .as_posix()
            .encode("utf-8"),
        )
    )
    digest = hashlib.sha256()
    for path in paths:
        relative = path.relative_to(_REPOSITORY_ROOT).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _validate_production_cli_options(
    membership: dict[str, object],
    *,
    limit: int | None,
    stop_after_committed_items: int | None,
) -> None:
    """Keep the real 10K as a stop of the one frozen 100K identity."""

    if limit is not None:
        raise ContractError("--limit is forbidden for production membership")
    if (
        stop_after_committed_items is not None
        and stop_after_committed_items != membership["checkpoint_count"]
    ):
        raise ContractError(
            "production checkpoint stop differs from frozen membership"
        )
    if (
        membership["target_count"] != PRODUCTION_TARGET_COUNT
        or membership["checkpoint_count"] != PRODUCTION_CHECKPOINT_COUNT
    ):
        raise ContractError(
            "production CLI requires the frozen 100K cohort and 10K checkpoint"
        )


def _binding_set_sha256(rows: tuple[dict[str, object], ...]) -> str:
    return hashlib.sha256(
        canonical_dumps(
            {"rows": list(rows), "schema": "comob-v2-gltf-input-binding-set-v1"}
        )
    ).hexdigest()


def build_run_identity(
    tasks: tuple[TagTask, ...],
    *,
    manifest_path: Path,
    front_groups_path: Path,
    source_snapshot_path: Path,
    catalog_summary_path: Path,
    tag_contract_path: Path,
    environment_lock_path: Path,
    workers: int,
    shard_size: int,
    task_timeout_seconds: float,
    repeat_proxy: bool,
) -> dict[str, object]:
    catalog = json.loads(catalog_summary_path.read_bytes())
    manifest_sha256 = _sha256_file(manifest_path)
    front_groups_sha256 = _sha256_file(front_groups_path)
    source_snapshot_sha256 = _sha256_file(source_snapshot_path)
    if catalog.get("manifest_sha256") != manifest_sha256:
        raise ContractError("catalog summary manifest hash mismatch")
    if catalog.get("front_group_jsonl_sha256") != front_groups_sha256:
        raise ContractError("catalog summary 3D-FRONT group hash mismatch")
    if catalog.get("source_snapshot_sha256") != source_snapshot_sha256:
        raise ContractError("catalog summary source snapshot hash mismatch")
    if catalog.get("source_snapshot_bytes") != source_snapshot_path.stat().st_size:
        raise ContractError("catalog summary source snapshot size mismatch")
    membership = canonical_dumps(
        {
            "item_ids": [task.item_id for task in tasks],
            "schema": "comob-v2-tagging-membership-v1",
        }
    )
    implementation_sha256 = _implementation_sha256()
    binding_rows = _binding_set(tasks)
    record: dict[str, object] = {
        "catalog_summary_sha256": _sha256_file(catalog_summary_path),
        "environment_lock_sha256": _sha256_file(environment_lock_path),
        "front_groups_sha256": front_groups_sha256,
        "general_role_contract_sha256": general_contract_sha256(),
        "gltf_input_binding_count": len(binding_rows),
        "gltf_input_bindings": list(binding_rows),
        "gltf_input_bindings_sha256": _binding_set_sha256(binding_rows),
        "heightfield_cavity_v2_framing_sha256": FRAMING_SHA256_HEX,
        "heightfield_cavity_v2_primary_sha256": PRIMARY_SHA256_HEX,
        "implementation_sha256": implementation_sha256,
        "manifest_sha256": manifest_sha256,
        "membership_count": len(tasks),
        "membership_sha256": hashlib.sha256(membership).hexdigest(),
        "repeat_proxy_determinism_check": repeat_proxy,
        "schema": "comob-v2-tagging-run-identity-v1",
        "shard_size": shard_size,
        "source_snapshot_sha256": source_snapshot_sha256,
        "surface_cavity_contract_sha256": surface_cavity_contract_sha256(),
        "tag_contract_sha256": _sha256_file(tag_contract_path),
        "task_timeout_seconds": task_timeout_seconds,
        "worker_count": workers,
    }
    record["run_identity_sha256"] = hashlib.sha256(canonical_dumps(record)).hexdigest()
    return record


def _shard_commit_record(
    *,
    shard_index: int,
    expected: tuple[TagTask, ...],
    semantic: bytes,
    telemetry: bytes,
    run_identity_sha256: str,
    processing_seconds: float,
) -> dict[str, object]:
    return {
        "first_item_id": expected[0].item_id,
        "item_count": len(expected),
        "last_item_id": expected[-1].item_id,
        "processing_seconds": processing_seconds,
        "run_identity_sha256": run_identity_sha256,
        "schema": "comob-v2-tagging-shard-commit-v1",
        "semantic_sha256": hashlib.sha256(semantic).hexdigest(),
        "shard_index": shard_index,
        "telemetry_sha256": hashlib.sha256(telemetry).hexdigest(),
    }


def _verify_run_identity(record: dict[str, object]) -> str:
    if record.get("schema") != "comob-v2-tagging-run-identity-v1":
        raise ContractError("invalid tagging run identity schema")
    claimed = record.get("run_identity_sha256")
    unsigned = dict(record)
    unsigned.pop("run_identity_sha256", None)
    actual = hashlib.sha256(canonical_dumps(unsigned)).hexdigest()
    if claimed != actual:
        raise ContractError("tagging run identity self-hash mismatch")
    if "gltf_input_bindings" in record:
        rows = record["gltf_input_bindings"]
        if not isinstance(rows, list):
            raise ContractError("run identity GLTF binding set is invalid")
        row_tuple = tuple(rows)
        item_ids: list[str] = []
        for row in row_tuple:
            if not isinstance(row, dict) or set(row) != {"binding", "item_id"}:
                raise ContractError("run identity GLTF binding row is invalid")
            item_id = row["item_id"]
            binding = row["binding"]
            if not isinstance(item_id, str) or not isinstance(binding, dict):
                raise ContractError("run identity GLTF binding identity is invalid")
            status = binding.get("status")
            if (
                status == "available"
                and set(binding) == {"bundle_digest", "status"}
                and isinstance(binding["bundle_digest"], str)
                and len(binding["bundle_digest"]) == 64
            ):
                pass
            elif (
                status == "rejected"
                and set(binding) == {"failure_code", "status"}
                and isinstance(binding["failure_code"], str)
                and binding["failure_code"] in TERMINAL_ORDER
            ):
                pass
            else:
                raise ContractError("run identity GLTF binding payload is invalid")
            item_ids.append(item_id)
        if item_ids != sorted(set(item_ids), key=lambda value: value.encode("ascii")):
            raise ContractError("run identity GLTF bindings are duplicate or reordered")
        if record.get("gltf_input_binding_count") != len(row_tuple):
            raise ContractError("run identity GLTF binding count mismatch")
        if record.get("gltf_input_bindings_sha256") != _binding_set_sha256(row_tuple):
            raise ContractError("run identity GLTF binding set hash mismatch")
    return actual


def _valid_existing_shard(
    semantic_path: Path,
    telemetry_path: Path,
    commit_path: Path,
    expected: tuple[TagTask, ...],
    *,
    shard_index: int,
    run_identity_sha256: str,
) -> dict[str, object] | None:
    if not semantic_path.is_file() or not telemetry_path.is_file() or not commit_path.is_file():
        return None
    try:
        semantic = semantic_path.read_bytes()
        telemetry = telemetry_path.read_bytes()
        semantic_rows = tuple(json.loads(row) for row in semantic.splitlines())
        telemetry_rows = tuple(json.loads(row) for row in telemetry.splitlines())
        commit_bytes = commit_path.read_bytes()
        commit = json.loads(commit_bytes)
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None
    expected_ids = tuple(task.item_id for task in expected)
    semantic_ids = tuple(row.get("item_id") for row in semantic_rows)
    telemetry_ids = tuple(row.get("item_id") for row in telemetry_rows)
    if semantic_ids != expected_ids or telemetry_ids != expected_ids:
        return None
    for task, row in zip(expected, semantic_rows, strict=True):
        if (
            row.get("schema") != "comob-v2-tag-item-v1"
            or row.get("kind") != task.kind
            or row.get("partition") != task.partition
            or row.get("provenance") != _task_provenance(task)
            or row.get("status") not in {"tagged", "rejected"}
        ):
            return None
        if row["status"] == "tagged" and "asset_id" not in row:
            return None
        if row["status"] == "rejected" and not {
            "failure_code",
            "failure_stage",
        } <= set(row):
            return None
    for row in telemetry_rows:
        attempts = row.get("attempts")
        if (
            row.get("schema") != "comob-v2-tag-telemetry-v1"
            or not isinstance(attempts, list)
            or not attempts
            or row.get("attempt_count") != len(attempts)
        ):
            return None
        try:
            attempt_total = sum(float(attempt["elapsed_seconds"]) for attempt in attempts)
        except (KeyError, TypeError, ValueError):
            return None
        if any(
            not isinstance(attempt.get("disposition"), str)
            or isinstance(attempt.get("elapsed_seconds"), bool)
            or not isinstance(attempt.get("elapsed_seconds"), (int, float))
            or not 0 <= attempt["elapsed_seconds"] < float("inf")
            or (
                attempt.get("maxrss_kib") is not None
                and (
                    isinstance(attempt.get("maxrss_kib"), bool)
                    or not isinstance(attempt.get("maxrss_kib"), int)
                    or attempt["maxrss_kib"] < 0
                )
            )
            or (
                attempt.get("source_bytes") is not None
                and (
                    isinstance(attempt.get("source_bytes"), bool)
                    or not isinstance(attempt.get("source_bytes"), int)
                    or attempt["source_bytes"] < 0
                )
            )
            or set(attempt) != {
                "disposition",
                "elapsed_seconds",
                "maxrss_kib",
                "source_bytes",
            }
            for attempt in attempts
        ):
            return None
        if not isinstance(row.get("elapsed_seconds"), (int, float)) or isinstance(
            row.get("elapsed_seconds"), bool
        ) or abs(float(row["elapsed_seconds"]) - attempt_total) > 1e-9:
            return None
    if tuple(row.get("status") for row in semantic_rows) != tuple(
        row.get("status") for row in telemetry_rows
    ):
        return None
    processing_seconds = commit.get("processing_seconds")
    if (
        isinstance(processing_seconds, bool)
        or not isinstance(processing_seconds, (int, float))
        or not 0 <= processing_seconds < float("inf")
    ):
        return None
    expected_commit = _shard_commit_record(
        shard_index=shard_index,
        expected=expected,
        semantic=semantic,
        telemetry=telemetry,
        run_identity_sha256=run_identity_sha256,
        processing_seconds=float(processing_seconds),
    )
    if commit != expected_commit:
        return None
    if commit_bytes != canonical_dumps(commit) + b"\n":
        return None
    return commit


def _worker_failure(
    task: TagTask,
    code: str,
    attempts: tuple[dict[str, object], ...],
) -> tuple[bytes, dict[str, object]]:
    record = _rejection_record(
        task, "infrastructure", code
    )
    return canonical_dumps(record), {
        "attempt_count": len(attempts),
        "attempts": list(attempts),
        "elapsed_seconds": sum(float(row["elapsed_seconds"]) for row in attempts),
        "item_id": task.item_id,
        "maxrss_kib": None,
        "schema": "comob-v2-tag-telemetry-v1",
        "source_bytes": None,
        "status": "rejected",
        "timings": {},
    }


def _combine_attempt_history(
    telemetry: dict[str, object],
    history: tuple[dict[str, object], ...],
) -> dict[str, object]:
    """Join failed and completed attempts without hiding unavailable measurements."""

    combined = history + tuple(telemetry["attempts"])
    result = dict(telemetry)
    result["attempt_count"] = len(combined)
    result["attempts"] = list(combined)
    result["elapsed_seconds"] = sum(
        float(row["elapsed_seconds"]) for row in combined
    )
    return result


def _supervised_worker(
    worker_token: int,
    input_queue,
    result_queue,
    trellis_roots: tuple[str, ...],
    front_root: str,
    tag_contract_path: str,
    repeat_proxy: bool,
    worker_mode: str = "legacy",
) -> None:
    try:
        _worker_initialize(
            trellis_roots,
            front_root,
            tag_contract_path,
            repeat_proxy,
            load_legacy_contracts=worker_mode == "legacy",
        )
        if worker_mode == "essential_v2":
            from comob_v2.pipeline.tagging_v2 import initialize_worker

            initialize_worker()
    except BaseException as exc:
        result_queue.put(
            (
                "initializer_failed",
                worker_token,
                -1,
                f"{type(exc).__name__}:{exc}",
            )
        )
        return
    while True:
        row = input_queue.get()
        if row is None:
            return
        ordinal, task, general_only = row
        if worker_mode == "legacy":
            tag_one = _tag_one
        elif worker_mode == "essential_v2":
            from comob_v2.pipeline.tagging_v2 import tag_one_task

            tag_one = tag_one_task
        else:
            result_queue.put(
                (
                    "initializer_failed",
                    worker_token,
                    -1,
                    f"unknown tagging worker mode: {worker_mode}",
                )
            )
            return
        result_queue.put(
            (
                "completed",
                worker_token,
                ordinal,
                tag_one(task, general_only=general_only),
            )
        )


def _run_supervised_batch(
    indexed_tasks: tuple[tuple[int, TagTask], ...],
    *,
    workers: int,
    context: mp.context.BaseContext,
    trellis_roots: tuple[str, ...],
    front_root: str,
    tag_contract_path: str,
    repeat_proxy: bool,
    task_timeout_seconds: float,
    worker_mode: str = "legacy",
) -> dict[int, tuple[bytes, dict[str, object]]]:
    """Keep healthy workers running while retrying only a dead worker's task."""

    if not indexed_tasks:
        return {}
    pending = deque((ordinal, task, False) for ordinal, task in indexed_tasks)
    tasks_by_ordinal = dict(indexed_tasks)
    attempt_history: dict[int, list[dict[str, object]]] = {}
    completed: dict[int, tuple[bytes, dict[str, object]]] = {}
    result_queue = context.Queue()
    slots: dict[int, dict[str, object]] = {}
    next_worker_token = 0
    fallback_phase = False

    def spawn_slot() -> None:
        nonlocal next_worker_token
        worker_token = next_worker_token
        next_worker_token += 1
        input_queue = context.Queue(maxsize=1)
        process = context.Process(
            target=_supervised_worker,
            args=(
                worker_token,
                input_queue,
                result_queue,
                trellis_roots,
                front_root,
                tag_contract_path,
                repeat_proxy,
                worker_mode,
            ),
        )
        process.start()
        if process.pid is None:
            raise ContractError("tagging worker did not receive a PID")
        slots[worker_token] = {
            "active": None,
            "input": input_queue,
            "process": process,
            "started": 0.0,
        }

    def assign(slot: dict[str, object]) -> None:
        if slot["active"] is not None or not pending:
            return
        if pending[0][2]:
            if not fallback_phase:
                return
            active_general_only = sum(
                candidate["active"] is not None and candidate["active"][2]
                for candidate in slots.values()
            )
            if active_general_only >= min(GENERAL_ONLY_WORKER_LIMIT, target_workers):
                return
        row = pending.popleft()
        slot["active"] = row
        slot["started"] = time.monotonic()
        slot["input"].put(row)

    target_workers = min(workers, len(indexed_tasks))
    for _ in range(target_workers):
        spawn_slot()
    for slot in slots.values():
        assign(slot)

    def retire(worker_token: int, failure_code: str | None) -> None:
        slot = slots.pop(worker_token)
        process = slot["process"]
        if process.is_alive():
            process.terminate()
        process.join(timeout=5.0)
        input_queue = slot["input"]
        input_queue.close()
        active = slot["active"]
        if active is None:
            return
        ordinal, task, general_only = active
        elapsed = time.monotonic() - float(slot["started"])
        if failure_code == "worker_timeout":
            timeout_limit = task_timeout_seconds * (
                GENERAL_ONLY_TIMEOUT_MULTIPLIER if general_only else 1.0
            )
            elapsed = max(elapsed, timeout_limit)
        history = attempt_history.setdefault(ordinal, [])
        history.append(
            {
                "disposition": failure_code or "native_worker_terminated",
                "elapsed_seconds": elapsed,
                "maxrss_kib": None,
                "source_bytes": None,
            }
        )
        if not general_only and len(history) < 2:
            # Finish the ordinary workload before the memory-heavy salvage
            # tail.  Running dozens of million-triangle fallback tasks at once
            # is slower and can turn valid sources into repeated timeouts.
            pending.append((ordinal, task, True))
            print(
                f"tagging: {failure_code}; item={task.item_id} "
                "fallback=general_only",
                flush=True,
            )
        else:
            if worker_mode == "essential_v2":
                from comob_v2.pipeline.tagging_v2 import worker_failure

                completed[ordinal] = worker_failure(
                    task,
                    failure_code or "native_worker_terminated",
                    tuple(history),
                )
            else:
                completed[ordinal] = _worker_failure(
                    task,
                    failure_code or "native_worker_terminated",
                    tuple(history),
                )

    try:
        while len(completed) < len(indexed_tasks):
            try:
                kind, worker_token, ordinal, payload = result_queue.get(timeout=0.2)
            except Empty:
                pass
            else:
                if kind == "initializer_failed":
                    raise ContractError(f"tagging worker initializer failed: {payload}")
                slot = slots.get(worker_token)
                if slot is None:
                    # A timeout may race with a result already entering the
                    # queue.  The retired attempt remains a timeout and its
                    # late bytes are intentionally ignored.
                    continue
                if (
                    kind != "completed"
                    or slot["active"] is None
                    or slot["active"][0] != ordinal
                ):
                    raise ContractError("tagging supervisor received an invalid worker result")
                semantic, telemetry = payload
                history = attempt_history.get(ordinal, [])
                if history:
                    telemetry = _combine_attempt_history(
                        telemetry, tuple(history)
                    )
                completed[ordinal] = (semantic, telemetry)
                if len(completed) % 256 == 0:
                    print(
                        f"tagging: current_shard={len(completed):,}/"
                        f"{len(indexed_tasks):,}",
                        flush=True,
                    )
                slot["active"] = None
                for candidate in slots.values():
                    assign(candidate)

            now = time.monotonic()
            for worker_token, slot in tuple(slots.items()):
                process = slot["process"]
                active = slot["active"]
                if active is not None:
                    _, _, general_only = active
                    timeout_limit = task_timeout_seconds * (
                        GENERAL_ONLY_TIMEOUT_MULTIPLIER if general_only else 1.0
                    )
                    if now - slot["started"] >= timeout_limit:
                        retire(worker_token, "worker_timeout")
                        continue
                if not process.is_alive():
                    retire(worker_token, "native_worker_terminated")

            if (
                not fallback_phase
                and pending
                and pending[0][2]
                and not any(slot["active"] is not None for slot in slots.values())
            ):
                # Strict/CoACD workers may retain fragmented or swapped native
                # heaps after the ordinary pass.  Start the bounded salvage
                # tail in clean processes so valid large meshes do not inherit
                # that resource state and become false repeated timeouts.
                for worker_token in tuple(slots):
                    retire(worker_token, None)
                fallback_phase = True

            while pending and len(slots) < target_workers:
                desired_workers = (
                    min(GENERAL_ONLY_WORKER_LIMIT, target_workers)
                    if pending[0][2]
                    else target_workers
                )
                if len(slots) >= desired_workers:
                    break
                spawn_slot()
                assign(slots[next(reversed(slots))])
            for slot in slots.values():
                assign(slot)
    finally:
        for slot in slots.values():
            process = slot["process"]
            if process.is_alive():
                slot["input"].put(None)
        for slot in slots.values():
            process = slot["process"]
            process.join(timeout=5.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
            slot["input"].close()
        result_queue.close()

    if set(completed) != set(tasks_by_ordinal):
        raise ContractError("tagging supervisor did not complete its exact batch")
    return completed


def run_tagging(
    tasks: tuple[TagTask, ...],
    output_root: Path,
    *,
    workers: int,
    trellis_roots: tuple[str, ...],
    front_root: str,
    tag_contract_path: str,
    run_identity: dict[str, object],
    repeat_proxy: bool,
    shard_size: int = DEFAULT_SHARD_SIZE,
    task_timeout_seconds: float = 120.0,
    stop_after_committed_items: int | None = None,
) -> dict[str, object]:
    if workers <= 0:
        raise ContractError("worker count must be positive")
    if shard_size <= 0:
        raise ContractError("shard size must be positive")
    if task_timeout_seconds <= 0:
        raise ContractError("task timeout must be positive")
    if stop_after_committed_items is not None:
        if (
            isinstance(stop_after_committed_items, bool)
            or stop_after_committed_items <= 0
            or stop_after_committed_items >= len(tasks)
        ):
            raise ContractError(
                "checkpoint item count must be positive and smaller than membership"
            )
        if stop_after_committed_items % shard_size:
            raise ContractError("checkpoint item count must end on a shard boundary")
    run_identity_sha256 = _verify_run_identity(run_identity)
    if run_identity.get("membership_count") != len(tasks):
        raise ContractError("run identity membership count mismatch")
    if run_identity.get("shard_size") != shard_size:
        raise ContractError("run identity shard size mismatch")
    if run_identity.get("task_timeout_seconds") != task_timeout_seconds:
        raise ContractError("run identity timeout mismatch")
    if run_identity.get("repeat_proxy_determinism_check") is not repeat_proxy:
        raise ContractError("run identity proxy mode mismatch")
    if run_identity.get("worker_count") != workers:
        raise ContractError("run identity worker count mismatch")
    if "gltf_input_bindings" in run_identity and run_identity[
        "gltf_input_bindings"
    ] != list(_binding_set(tasks)):
        raise ContractError("run identity GLTF bindings differ from bound tasks")
    if run_identity.get("implementation_sha256") != _implementation_sha256():
        raise ContractError("run identity implementation hash mismatch")
    # Spawned interpreters import NumPy/SciPy before their initializer runs, so
    # native thread limits must already be present in the inherited environment.
    for name in _NATIVE_THREAD_ENV:
        os.environ[name] = "1"
    started = time.monotonic()
    identity_path = output_root / "run-identity.json"
    identity_bytes = canonical_dumps(run_identity) + b"\n"
    if identity_path.exists():
        if identity_path.read_bytes() != identity_bytes:
            raise ContractError("output root belongs to another tagging run identity")
    else:
        _atomic_write(identity_path, identity_bytes)
    shards = tuple(
        tasks[offset : offset + shard_size]
        for offset in range(0, len(tasks), shard_size)
    )
    shard_root = output_root / "shards"
    telemetry_root = output_root / "telemetry"
    commit_root = output_root / "commits"
    invocation_path = output_root / "invocation-start.json"
    initial_commits: dict[int, dict[str, object]] = {}
    initial_commit_hashes: dict[int, str] = {}
    initial_rows: list[dict[str, object]] = []
    for shard_index, shard in enumerate(shards):
        semantic_path = shard_root / f"shard-{shard_index:05d}.jsonl"
        telemetry_path = telemetry_root / f"shard-{shard_index:05d}.jsonl"
        commit_path = commit_root / f"shard-{shard_index:05d}.json"
        existing = _valid_existing_shard(
            semantic_path,
            telemetry_path,
            commit_path,
            shard,
            shard_index=shard_index,
            run_identity_sha256=run_identity_sha256,
        )
        if existing is None:
            continue
        initial_commits[shard_index] = existing
        initial_commit_hashes[shard_index] = _sha256_file(commit_path)
        initial_rows.append(
            {
                "commit_sha256": initial_commit_hashes[shard_index],
                "item_count": len(shard),
                "processing_seconds": float(existing["processing_seconds"]),
                "shard_index": shard_index,
            }
        )
    checkpoint_shard_count = (
        stop_after_committed_items // shard_size
        if stop_after_committed_items is not None
        else None
    )
    if checkpoint_shard_count is not None and any(
        index >= checkpoint_shard_count for index in initial_commits
    ):
        raise ContractError("checkpoint run already contains post-checkpoint shards")
    invocation_record = {
        "initial_committed_shards": initial_rows,
        "run_identity_sha256": run_identity_sha256,
        "schema": "comob-v2-tagging-invocation-start-v1",
        "shard_count": len(shards),
    }
    invocation_bytes = canonical_dumps(invocation_record) + b"\n"
    # This durable record precedes every fresh shard publication and is the
    # independent authority for the final fresh/resumed split.
    _atomic_write(invocation_path, invocation_bytes)
    invocation_record_sha256 = hashlib.sha256(invocation_bytes).hexdigest()
    completed = 0
    resumed = 0
    resumed_shard_indices: list[int] = []
    fresh_shard_indices: list[int] = []
    cumulative_processing_seconds = 0.0
    resumed_processing_seconds = 0.0
    context = mp.get_context("spawn")

    def finish_checkpoint() -> dict[str, object]:
        if stop_after_committed_items is None or completed != stop_after_committed_items:
            raise ContractError("checkpoint was requested at a noncommitted boundary")
        if run_identity.get("implementation_sha256") != _implementation_sha256():
            raise ContractError("implementation changed during tagging checkpoint")
        output_root.mkdir(parents=True, exist_ok=True)
        target_path = output_root / "checkpoint-tag-results.jsonl"
        temporary_path = target_path.with_name(target_path.name + f".tmp.{os.getpid()}")
        digest = hashlib.sha256()
        output_bytes = 0
        status_counts = {"rejected": 0, "tagged": 0}
        with temporary_path.open("xb") as target:
            for prefix_index in range(checkpoint_shard_count):
                prefix_shard = shards[prefix_index]
                semantic_path = shard_root / f"shard-{prefix_index:05d}.jsonl"
                telemetry_path = telemetry_root / f"shard-{prefix_index:05d}.jsonl"
                commit_path = commit_root / f"shard-{prefix_index:05d}.json"
                commit = _valid_existing_shard(
                    semantic_path,
                    telemetry_path,
                    commit_path,
                    prefix_shard,
                    shard_index=prefix_index,
                    run_identity_sha256=run_identity_sha256,
                )
                if commit is None:
                    raise ContractError("checkpoint prefix is not fully committed")
                payload = semantic_path.read_bytes()
                target.write(payload)
                digest.update(payload)
                output_bytes += len(payload)
                for raw in payload.splitlines():
                    status_counts[json.loads(raw)["status"]] += 1
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, target_path)
        descriptor = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        invocation_elapsed = time.monotonic() - started
        fresh_count = completed - resumed
        summary = {
            "checkpoint_item_count": completed,
            "checkpoint_results_bytes": output_bytes,
            "checkpoint_results_sha256": digest.hexdigest(),
            "checkpoint_shard_count": checkpoint_shard_count,
            "cumulative_processing_seconds": cumulative_processing_seconds,
            "first_item_id": tasks[0].item_id,
            "fresh_count": fresh_count,
            "fresh_shard_indices": fresh_shard_indices,
            "invocation_elapsed_seconds": invocation_elapsed,
            "invocation_record_sha256": invocation_record_sha256,
            "last_item_id": tasks[completed - 1].item_id,
            "membership_count": len(tasks),
            "next_shard_index": checkpoint_shard_count,
            "repeat_proxy_determinism_check": repeat_proxy,
            "resumed_count": resumed,
            "resumed_processing_seconds": resumed_processing_seconds,
            "resumed_shard_indices": resumed_shard_indices,
            "run_identity_sha256": run_identity_sha256,
            "schema": "comob-v2-tagging-checkpoint-summary-v1",
            "shard_size": shard_size,
            "status_counts": status_counts,
            "task_timeout_seconds": task_timeout_seconds,
            "throughput_fresh_items_per_second": (
                fresh_count / invocation_elapsed if fresh_count else None
            ),
            "throughput_items_per_second": completed
            / max(cumulative_processing_seconds, 1e-9),
            "worker_count": workers,
        }
        _atomic_write(
            output_root / "checkpoint-summary.json",
            canonical_dumps(summary) + b"\n",
        )
        return summary

    for shard_index, shard in enumerate(shards):
        semantic_path = shard_root / f"shard-{shard_index:05d}.jsonl"
        telemetry_path = telemetry_root / f"shard-{shard_index:05d}.jsonl"
        commit_path = commit_root / f"shard-{shard_index:05d}.json"
        existing = initial_commits.get(shard_index)
        if existing is not None:
            if _sha256_file(commit_path) != initial_commit_hashes[shard_index]:
                raise ContractError("initially committed shard changed during invocation")
            completed += len(shard)
            resumed += len(shard)
            shard_seconds = float(existing["processing_seconds"])
            cumulative_processing_seconds += shard_seconds
            resumed_processing_seconds += shard_seconds
            resumed_shard_indices.append(shard_index)
            if completed == stop_after_committed_items:
                return finish_checkpoint()
            continue
        shard_started = time.monotonic()
        indexed = tuple(enumerate(shard))
        by_index = _run_supervised_batch(
            indexed,
            workers=workers,
            context=context,
            trellis_roots=trellis_roots,
            front_root=front_root,
            tag_contract_path=tag_contract_path,
            repeat_proxy=repeat_proxy,
            task_timeout_seconds=task_timeout_seconds,
        )
        outputs = tuple(by_index[index] for index in range(len(shard)))
        semantic = b"".join(row + b"\n" for row, _ in outputs)
        telemetry = b"".join(
            canonical_dumps(row) + b"\n" for _, row in outputs
        )
        _atomic_write(semantic_path, semantic)
        _atomic_write(telemetry_path, telemetry)
        shard_seconds = time.monotonic() - shard_started
        commit = _shard_commit_record(
            shard_index=shard_index,
            expected=shard,
            semantic=semantic,
            telemetry=telemetry,
            run_identity_sha256=run_identity_sha256,
            processing_seconds=shard_seconds,
        )
        _atomic_write(commit_path, canonical_dumps(commit) + b"\n")
        cumulative_processing_seconds += shard_seconds
        fresh_shard_indices.append(shard_index)
        completed += len(shard)
        elapsed = time.monotonic() - started
        rate = (completed - resumed) / elapsed if elapsed > 0 else 0.0
        remaining = len(tasks) - completed
        eta = remaining / rate if rate > 0 else float("inf")
        print(
            f"tagging: {completed:,}/{len(tasks):,} "
            f"new_rate={rate:.3f}/s eta={eta / 60:.1f}m",
            flush=True,
        )
        if completed == stop_after_committed_items:
            return finish_checkpoint()

    if run_identity.get("implementation_sha256") != _implementation_sha256():
        raise ContractError("implementation changed during tagging run")
    output_root.mkdir(parents=True, exist_ok=True)
    merged_temp = output_root / f"tag-results.jsonl.tmp.{os.getpid()}"
    digest = hashlib.sha256()
    output_bytes = 0
    tagged = 0
    rejected = 0
    with merged_temp.open("xb") as target:
        for shard_index, shard in enumerate(shards):
            semantic_path = shard_root / f"shard-{shard_index:05d}.jsonl"
            telemetry_path = telemetry_root / f"shard-{shard_index:05d}.jsonl"
            commit_path = commit_root / f"shard-{shard_index:05d}.json"
            commit = _valid_existing_shard(
                semantic_path,
                telemetry_path,
                commit_path,
                shard,
                shard_index=shard_index,
                run_identity_sha256=run_identity_sha256,
            )
            if commit is None:
                raise ContractError("committed shard changed before final merge")
            payload = semantic_path.read_bytes()
            target.write(payload)
            digest.update(payload)
            output_bytes += len(payload)
            for row in payload.splitlines():
                if json.loads(row)["status"] == "tagged":
                    tagged += 1
                else:
                    rejected += 1
        target.flush()
        os.fsync(target.fileno())
    os.replace(merged_temp, output_root / "tag-results.jsonl")
    descriptor = os.open(output_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    invocation_elapsed = time.monotonic() - started
    fresh_count = len(tasks) - resumed
    summary = {
        "cumulative_processing_seconds": cumulative_processing_seconds,
        "elapsed_seconds": cumulative_processing_seconds,
        "fresh_count": fresh_count,
        "invocation_elapsed_seconds": invocation_elapsed,
        "invocation_record_sha256": invocation_record_sha256,
        "item_count": len(tasks),
        "output_bytes": output_bytes,
        "rejected_count": rejected,
        "repeat_proxy_determinism_check": repeat_proxy,
        "resumed_count": resumed,
        "resumed_processing_seconds": resumed_processing_seconds,
        "resumed_shard_indices": resumed_shard_indices,
        "run_identity_sha256": run_identity_sha256,
        "schema": "comob-v2-tagging-run-summary-v1",
        "shard_size": shard_size,
        "tag_results_sha256": digest.hexdigest(),
        "tagged_count": tagged,
        "task_timeout_seconds": task_timeout_seconds,
        "fresh_shard_indices": fresh_shard_indices,
        "throughput_fresh_items_per_second": (
            fresh_count / invocation_elapsed if fresh_count else None
        ),
        "throughput_items_per_second": len(tasks)
        / max(cumulative_processing_seconds, 1e-9),
        "worker_count": workers,
    }
    _atomic_write(output_root / "run-summary.json", canonical_dumps(summary) + b"\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--front-groups", type=Path, required=True)
    parser.add_argument("--source-snapshot", type=Path, required=True)
    parser.add_argument("--catalog-summary", type=Path, required=True)
    parser.add_argument("--front-root", required=True)
    parser.add_argument("--sample-membership", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--task-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--stop-after-committed-items", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--trellis-root", action="append", default=[])
    parser.add_argument(
        "--tag-contract", default="configs/tags/tag-contract-v1.json"
    )
    parser.add_argument(
        "--environment-lock", default="locks/conda-linux-64.explicit.txt"
    )
    parser.add_argument("--single-proxy-run", action="store_true")
    args = parser.parse_args()
    production_membership = None
    if args.sample_membership is not None:
        candidate_membership = json.loads(args.sample_membership.read_bytes())
        if candidate_membership.get("schema") == (
            "comob-v2-production-tagging-membership-v1"
        ):
            from comob_v2.pipeline.membership import validate_production_membership

            production_membership = validate_production_membership(candidate_membership)
            _validate_production_cli_options(
                production_membership,
                limit=args.limit,
                stop_after_committed_items=args.stop_after_committed_items,
            )
            if production_membership["source_snapshot_sha256"] != _sha256_file(
                args.source_snapshot
            ) or production_membership["catalog_summary_sha256"] != _sha256_file(
                args.catalog_summary
            ):
                raise ContractError("production membership catalog binding differs")
    tasks = load_tasks(
        args.manifest,
        args.front_groups,
        sample_membership_path=args.sample_membership,
    )
    if args.limit is not None:
        if args.limit <= 0:
            raise ContractError("limit must be positive")
        tasks = tasks[: args.limit]
    roots = tuple(args.trellis_root) or DEFAULT_TRELLIS_ROOTS
    tasks = bind_gltf_inputs(tasks, roots, workers=args.workers)
    repeat_proxy = not args.single_proxy_run
    run_identity = build_run_identity(
        tasks,
        manifest_path=args.manifest,
        front_groups_path=args.front_groups,
        source_snapshot_path=args.source_snapshot,
        catalog_summary_path=args.catalog_summary,
        tag_contract_path=Path(args.tag_contract),
        environment_lock_path=Path(args.environment_lock),
        workers=args.workers,
        shard_size=args.shard_size,
        task_timeout_seconds=args.task_timeout_seconds,
        repeat_proxy=repeat_proxy,
    )
    summary = run_tagging(
        tasks,
        args.output_root,
        workers=args.workers,
        trellis_roots=roots,
        front_root=args.front_root,
        tag_contract_path=args.tag_contract,
        run_identity=run_identity,
        repeat_proxy=repeat_proxy,
        shard_size=args.shard_size,
        task_timeout_seconds=args.task_timeout_seconds,
        stop_after_committed_items=args.stop_after_committed_items,
    )
    print(canonical_dumps(summary).decode("utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
