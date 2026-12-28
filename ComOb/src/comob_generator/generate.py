from __future__ import annotations

from collections import Counter, OrderedDict
from functools import lru_cache
import json
import fcntl
import hashlib
from pathlib import Path
import time

import numpy as np

from comob_v2.contracts.errors import ContractError
from comob_v2.pipeline import composition as v2
from comob_v2.pipeline.composition_cache import load_cached_materialized_arrays
from comob_v3 import simulation as v3
from comob_v3.primitives import PrimitiveContractError

from .common import (
    INTERACTIONS, Simulation, atomic_bytes, atomic_json, atomic_jsonl, bind_identity,
    digest, exclusive_lock, file_sha, producer_hash, read_json, read_jsonl, runtime_versions,
)
from .workers import bounded_map


class CachedMaterializer:
    """Shared pool resolver; does not require the historical 79,671-object catalog."""
    def __init__(self, maximum_entries=4, physics=False, strict_cavity=True):
        self.cache = OrderedDict()
        self.maximum_entries = maximum_entries
        self.physics = physics
        self.strict_cavity = strict_cavity

    def get(self, row):
        cache_key=(row.item_id,(row.record.get('interaction_collision') or {}).get('cache_key'))
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
            return self.cache[cache_key]
        arrays = load_cached_materialized_arrays(Path(row.record["cache_root"]), item_id=row.item_id,
                                                asset_id=row.asset_id, surface_id=row.surface_id)
        if arrays is None:
            raise ValueError(f"Missing prepared geometry for {row.item_id}")
        parts, metadata = None, None
        if self.physics:
            from comob_v2.pipeline.physics_helpers import get as get_physics_helpers
            bounds,samples=get_physics_helpers(row,arrays.surface_vertices,arrays.surface_faces)
            from .collision import materialize
            parts, metadata = materialize(row, arrays.surface_vertices, arrays.surface_faces,
                strict_cavity=self.strict_cavity,envelope_vertices=bounds)
        else:
            bounds,samples=v2._exact_bounds_vertices(arrays.surface_vertices),None
        result = v2.MaterializedAsset(v2.ProxyMesh(arrays.proxy_vertices, arrays.proxy_faces),
                                      arrays.surface_vertices, arrays.surface_faces,
                                      bounds, parts, metadata, samples)
        self.cache[cache_key] = result
        while len(self.cache) > self.maximum_entries:
            self.cache.popitem(last=False)
        return result

    def source_locator(self, row):
        return {"kind": "mesh", "path": row.record["source"]["mesh"], "archive_member": None,
                "source_sha256": row.record["source"]["source_sha256"],
                "dataset": row.record["source"]["dataset"],
                "source_object_id": row.record["source"]["object_id"]}


def inventory_rows(records):
    return tuple(v2.InventoryRow(r["item_id"], r["asset_id"], r["general_object"]["surface_equivalence_id"], r)
                 for r in records)


@lru_cache(maxsize=1)
def _context(inventory_path, inventory_sha, mode):
    if file_sha(inventory_path) != inventory_sha:
        raise ValueError("Generation inventory snapshot changed")
    rows = inventory_rows(read_jsonl(inventory_path))
    index = v2._build_selection_index(rows) if mode == "object-only" else None
    return rows, index, CachedMaterializer(physics=True)


def _seed(*values):
    return int(digest(values)[:16], 16)


def _normalise_record(record, task, rows_by_item, materializer):
    if task['interaction'] == 'containing' and len(record['objects']) != 2:
        raise ValueError('Containing requires one container and one payload (two objects total)')
    record = dict(record)
    record.pop("scene_id", None)
    native_schema = record.get("schema", "comob-v2-composition-scene-v1")
    if task["mode"] == "object-only":
        record["evidence"] = record.pop("simulation")
        for obj in record["objects"]:
            obj.update(kind="real_object", static_scaffold=False, primitive=None, primitive_kind=None,
                       surface_id=obj["surface_equivalence_id"])
    else:
        record["evidence"].pop("stage_timing_seconds", None)
    for obj in record["objects"]:
        if obj["kind"] == "real_object":
            row = rows_by_item[obj["item_id"]]
            obj["source"] = materializer.source_locator(row)
            obj["cache_root"] = row.record["cache_root"]
    record.update(schema="comob-generator-scene-v1", native_schema=native_schema,
                  mode=task["mode"], interaction=task["interaction"], cell_id=task["cell_id"],
                  requested_sample_index=task["sample_index"], simulation_config=task["simulation"],
                  dynamic_object_ids=[o["object_id"] for o in record["objects"] if not o["static_scaffold"]],
                  fixed_object_ids=["ground"] + [o["object_id"] for o in record["objects"] if o["static_scaffold"]])
    record['placement_policy'] = task.get('placement_policy', 'legacy')
    if task.get('anchor_source_key'):
        anchors=[o for o in record['objects'] if o.get('item_id')==task['anchor_item_id']]
        if len(anchors)!=1:raise ValueError('Requested anchor must appear exactly once')
        record['anchor']={'source_key':task['anchor_source_key'],'object_id':anchors[0]['object_id'],
            'item_id':task['anchor_item_id'],'slot':task.get('anchor_slot',0),
            'source_object_id':anchors[0]['source']['source_object_id'],'dataset':anchors[0]['source']['dataset']}
    record["scene_id"] = "comob_" + digest(record)
    return record


def run_cell(task):
    if task.get('catalog_path'):
        from .anchored_context import load
        rows,index,materializer=load(task)
        task={**task,'anchor_item_id':rows[0].item_id}
    else:
        rows, index, materializer = _context(task["inventory_path"], task["inventory_sha"], task["mode"])
    rows_by_item = {r.item_id: r for r in rows}
    anchor=rows_by_item.get(task.get('anchor_item_id'))
    simulation = Simulation(task["simulation"]["seconds"], task["simulation"]["timestep"],
                            task["simulation"]["quiet_seconds"])
    category, sample = task["interaction"], task["sample_index"]
    balanced_policy = task.get('placement_policy') == 'regions-v4'
    region_policy = task.get('placement_policy') in ('regions-v3','regions-v4')
    ledger = None
    if balanced_policy:
        from comob_v2.pipeline.usage_balance import Ledger
        ledger = Ledger(task['balance_db'])
    failures, object_failures = Counter(), Counter()
    details = []
    seed = _seed(task["seed"], category, sample, task["mode"])
    if task["mode"] == "primitive":
        ordered = sorted(rows, key=lambda row: _seed(task["seed"], category if region_policy else '', row.item_id, "object-rank"))
        source = ordered[sample % len(ordered)]
        primitive_sample = (sample // len(ordered)) % 3
        primitive_seed = _seed(task["seed"], sample // (3 * len(ordered)), "primitive-cycle")
    else:
        period = 4 if category in ("stacking", "containing") else 3 if category == "piled" else 1
        ordinal = sample % period
    started = time.monotonic()
    attempted = 0
    offset=int(task.get("attempt_offset",0))
    for attempt in range(offset,offset+task["max_attempts"]):
        attempted += 1
        selected = None
        usage_token = None
        usage_evidence = None
        try:
            if ledger:
                from comob_v2.pipeline.region_placement_v4 import choose, select
                def picker(counts):
                    if task['mode']=='primitive':
                        rng=np.random.default_rng(_seed(seed,attempt,'balanced-primitive'))
                        source=anchor or choose(rows,category,'real_object',set(),counts,rng)
                        return ((source,'real_object',4),)
                    if anchor:
                        from comob_v2.pipeline.anchored_sampling import select as select_anchor
                        return select_anchor(rows,anchor,category,ordinal,attempt,seed,counts)
                    return select(rows,category,ordinal,attempt,seed,object_failures,index,counts)
                selected,usage_token,usage_evidence=ledger.reserve(task['run_identity_sha'],task['cell_id'],
                    attempt,task['mode'],category,picker)
            if task["mode"] == "primitive":
                if ledger:
                    source=selected[0][0]
                elif region_policy:
                    source = ordered[(sample + attempt//8) % len(ordered)]
                proposal = v3.build_proposal(source, materializer.get(source), interaction=category,
                                             sample_index=primitive_sample, attempt=attempt, base_seed=primitive_seed,
                                             region_interactions=task['placement_policy'] if balanced_policy else region_policy,
                                             object_scale_m=task.get('object_size',.4) if balanced_policy else task.get('primitive_scale', .4),
                                             size_jitter=task.get('size_jitter',.1),maximum_size_ratio=task.get('max_size_ratio',1.5))
                evidence = v3.simulate_proposal(proposal, **simulation.v3_arguments(),
                    region_interactions=task['placement_policy'] if balanced_policy else region_policy,
                    maximum_size_ratio=task.get('max_size_ratio',1.5))
                record = v3.scene_record(proposal, evidence)
            else:
                if balanced_policy:
                    pass  # The shared ledger has already reserved this proposal.
                elif region_policy:
                    from comob_v2.pipeline.region_placement import select
                    selected = select(rows, category, ordinal, attempt, seed, object_failures, index)
                else:
                    selected = v2._select_rows(rows, Counter(), object_failures, 16, category, ordinal,
                                               attempt, seed, selection_index=index)
                record, _xml = v2._execute_attempt(materializer, selected, category, ordinal,
                    attempt, seed, {**simulation.v2_config(), 'region_interactions': region_policy,
                        'placement_policy':task.get('placement_policy'), 'object_size_m':task.get('object_size',.4),
                        'size_jitter_fraction':task.get('size_jitter',.1), 'maximum_final_size_ratio':task.get('max_size_ratio',1.5),
                        'optimize_proposals':task.get('optimize_proposals',False),
                        'settled_poses':task.get('settled_poses',False)})
        except (ContractError, PrimitiveContractError) as exc:
            detail = str(exc)
            if ledger and usage_token:ledger.reject(usage_token,detail[:1000])
            code = detail.split(":", 1)[0]
            failures[code] += 1
            if attempted % 32 == 0:
                print(f"{task['cell_id']}: attempt={attempted}/{task['max_attempts']} "
                      f"elapsed={time.monotonic()-started:.1f}s failures={dict(failures.most_common(4))}", flush=True)
            if len(details) < 8:
                details.append(detail[:1000])
            if selected is not None:
                for i in v2._failure_object_indices(detail, len(selected)):
                    row, role, _ = selected[i]
                    object_failures[(category, role, row.surface_id)] += 1
            if code == "empty_candidate_pool":
                role = detail.split(":")[-1]
                # A sampled container/scale/parent can have no partner even
                # when the role pool is nonempty. Retry that proposal; only
                # a globally absent role makes the whole cell impossible.
                if role not in ('region_payload',) and (index is None or not index.by_role.get(role, ()) or (
                    category == "stacking" and not index.stacking_first_providers
                )):
                    break
            continue
        if record.get("evidence", record.get("simulation", {})).get("classification") != category:
            raise ValueError("Accepted scene's relation classifier disagrees with its requested interaction")
        preview = None
        if sample < task["preview_count"]:
            if task["mode"] == "primitive":
                preview = v3.export_scene_glb(record, proposal)
            else:
                preview = v2._preview_glb(record, rows_by_item, materializer)
        if usage_evidence is not None:
            record['appearance_balance']={'reservation_token':usage_token,'selected':usage_evidence,
                'selection_rule':'least published+reserved appearances, then role, pair reuse, attempts, seeded tie-break'}
        record = _normalise_record(record, task, rows_by_item, materializer)
        return {"status": "accepted", "record": record, "preview": preview, "attempts": attempted,
                "usage_token": usage_token,
                "failures": dict(failures), "failure_examples": details,
                "wall_seconds": time.monotonic() - started}
    return {"status": "exhausted", "attempts": attempted, "failures": dict(failures),
            "failure_examples": details, "wall_seconds": time.monotonic() - started}


def load_pools(paths, mode):
    records, bindings = [], []
    filename = "tagged-inventory.jsonl" if mode == "object-only" else "inventory.jsonl"
    stage = "tag" if mode == "object-only" else "prepare"
    for path in paths:
        pool = Path(path).resolve()
        if not (pool / filename).exists():
            raise ValueError(f"Missing {pool / filename}; run {stage} first")
        # Stage writers take LOCK_EX. Bind the summary and inventory to one
        # snapshot, then release the lock before any expensive simulation.
        lock_path = pool / ".lock"
        if not lock_path.exists():
            raise ValueError(f"Incomplete prepared pool (missing lock file): {pool}")
        with lock_path.open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Pool is being updated: {pool}") from exc
            summary = read_json(pool / f"{stage}-summary.json")
            if not summary.get("terminal"):
                raise ValueError(f"{stage} is still running: {pool}")
            payload = (pool / filename).read_bytes()
            payload_sha = hashlib.sha256(payload).hexdigest()
            if summary.get("inventory_sha256") != payload_sha:
                raise ValueError(f"Inventory does not match its stage summary; rerun {stage}: {pool}")
            if mode == "object-only" and summary.get("input_inventory_sha256") != file_sha(pool / "inventory.jsonl"):
                raise ValueError(f"Prepared pool changed after tagging; rerun tag: {pool}")
        selected = [json.loads(line) for line in payload.splitlines() if line.strip()]
        if mode == "object-only" and any(r.get("tag_stage") != "essential" for r in selected):
            raise ValueError("Object-only mode requires the separate essential tagging stage")
        records.extend(selected)
        bindings.append({"path": str(pool / filename), "sha256": payload_sha,
                         "stage_requested": summary["requested"], "stage_accepted": summary["accepted"],
                         "stage_failed": summary["failed"]})
    by_surface = {}
    for row in sorted(records, key=lambda row: (row["item_id"], row["source"]["mesh"])):
        by_surface.setdefault(row["general_object"]["surface_equivalence_id"], row)
    result = sorted(by_surface.values(), key=lambda row: row["item_id"])
    if not result:
        raise ValueError("No eligible objects in the selected pools")
    return result, sorted(bindings, key=lambda row: row["path"])


def _summarise(root, tasks, receipts, *, mode, started, population, terminal=False, interrupted=False):
    accepted, failed, unique = Counter(), Counter(), set()
    attempts, reasons = Counter(), Counter()
    for cell_id, receipt in receipts.items():
        category = receipt["interaction"]
        attempts[category] += receipt.get("attempts", 0)
        reasons.update(receipt.get("failures", {}))
        if receipt["status"] == "accepted":
            accepted[category] += 1
            unique.update(receipt["real_object_item_ids"])
        else:
            failed[category] += 1
    targets = Counter(task["interaction"] for task in tasks)
    summary = dict(schema="comob-generator-run-summary-v1", mode=mode, target_scenes=len(tasks),
                   accepted=sum(accepted.values()), failed=sum(failed.values()),
                   pending=len(tasks) - len(receipts), complete=len(receipts) == len(tasks) and not failed,
                   terminal=terminal, interrupted=interrupted, population=population,
                   accepted_per_interaction={k: accepted[k] for k in targets},
                   target_per_interaction=dict(targets), failed_per_interaction={k: failed[k] for k in targets},
                   attempts_per_interaction=dict(attempts), failure_reasons=dict(reasons),
                   unique_real_objects=len(unique), invocation_elapsed_seconds=time.monotonic() - started)
    atomic_json(root / "summary.json", summary)
    return summary


def validate_scene(record, mode, simulation):
    objects = record["objects"]
    if record.get('anchor'):
        anchor=record['anchor'];matches=[o for o in objects if o['object_id']==anchor['object_id']]
        if len(matches)!=1 or matches[0]['item_id']!=anchor['item_id']:
            raise ValueError('Scene does not contain its scheduled anchor')
        if matches[0]['source']['dataset']!=anchor['dataset'] or matches[0]['source']['source_object_id']!=anchor['source_object_id']:
            raise ValueError('Anchor source differs from the delivered object')
        if digest([anchor['dataset'],str(anchor['source_object_id'])])!=anchor['source_key']:
            raise ValueError('Anchor source identity mismatch')
    ids = [o["object_id"] for o in objects]
    if not 2 <= len(objects) <= 5 or len(set(ids)) != len(ids):
        raise ValueError("Invalid scene object count/IDs")
    if record["mode"] != mode or record["simulation_config"] != simulation.record():
        raise ValueError("Scene mode or simulation duration differs from the run")
    evidence = record["evidence"]
    if evidence["classification"] != record["interaction"] or evidence["steps"] != simulation.steps:
        raise ValueError("Scene classification/actual simulation steps differ from the request")
    if not evidence.get("relations"):
        raise ValueError("Scene has no relation graph")
    if mode == "object-only":
        if any(o["kind"] != "real_object" or o["static_scaffold"] for o in objects):
            raise ValueError("A primitive or a fixed object leaked into object-only mode")
        if set(record["dynamic_object_ids"]) != set(ids) or record["fixed_object_ids"] != ["ground"]:
            raise ValueError("Object-only scene must release every real object")
    else:
        if sum(o["kind"] == "real_object" for o in objects) != 1:
            raise ValueError("Primitive mode must have exactly one real object")
        dynamic = [o["object_id"] for o in objects if o["kind"] == "real_object"]
        fixed = ["ground"] + [o["object_id"] for o in objects if o["kind"] == "primitive"]
        if any(o["static_scaffold"] != (o["kind"] == "primitive") for o in objects):
            raise ValueError("Primitive scaffold must be fixed and the real object must be dynamic")
        if record["dynamic_object_ids"] != dynamic or record["fixed_object_ids"] != fixed:
            raise ValueError("Primitive scene dynamics metadata differs from its objects")
    for obj in objects:
        if not np.isfinite(obj["position_xyz_m"]).all() or not np.isclose(np.linalg.norm(obj["quaternion_wxyz"]), 1):
            raise ValueError("Nonfinite or invalid object pose")
    if evidence.get("quality_policy") == "source-physics-v2":
        if any(evidence.get(key) != 0 for key in
               ("pose_corrections_after_release", "velocity_resets_after_release", "joint_damping")):
            raise ValueError("v2 rollout contains an artificial correction or damping")
        if (evidence["maximum_linear_speed_m_s"] > .01 or evidence["maximum_angular_speed_rad_s"] > .05
                or evidence["quiet_window_translation_m"] > .002 or evidence["quiet_window_angle_degrees"] > 2):
            raise ValueError("v2 rollout did not settle")
        if not np.isclose(evidence["quiet_window_seconds"], simulation.quiet_seconds):
            raise ValueError("v2 quiet window differs from the requested duration")
        frames = evidence.get("trajectory", [])
        if not frames or frames[0]["step"] != 0 or frames[-1]["step"] != simulation.steps:
            raise ValueError("v2 trajectory does not cover the requested rollout")
        dynamic = [next(o for o in objects if o["object_id"] == name) for name in record["dynamic_object_ids"]]
        for frame in frames:
            qpos = np.asarray(frame["qpos"])
            if qpos.shape != (7*len(dynamic),) or not np.isfinite(qpos).all():
                raise ValueError("v2 trajectory contains an invalid state")
            if not np.isclose(frame["time_seconds"], frame["step"]*simulation.timestep):
                raise ValueError("v2 trajectory timestamps do not match physics steps")
        for i, obj in enumerate(dynamic):
            final = frames[-1]["qpos"][i*7:(i+1)*7]
            if not np.allclose(final, [*obj["position_xyz_m"], *obj["quaternion_wxyz"]], atol=1e-8):
                raise ValueError("v2 preview pose differs from the final simulated state")
    if record.get('placement_policy') in ('regions-v3','regions-v4'):
        if record['placement_policy']=='regions-v4':
            from comob_v2.pipeline.region_placement_v4 import POLICY
        else:
            from comob_v2.pipeline.region_placement import POLICY
        balance = evidence.get('balance')
        if not balance or balance['samples'] < 1 or balance['policy'] != POLICY:
            raise ValueError('Missing current balance evidence')
        if (balance['maximum_force_residual_weight_fraction'] > POLICY['balance_force_residual_weight_max']
                or balance['maximum_torque_residual_weight_length_fraction'] > POLICY['balance_torque_residual_weight_length_max']):
            raise ValueError('Unbalanced measured contact wrenches')
        if balance['minimum_stack_margin_m'] is not None and balance['minimum_stack_margin_m'] < -.0002:
            raise ValueError('Stack load lies outside the actual contact support')
        if record['placement_policy']=='regions-v4':
            parameters=record.get('parameters',record.get('proposal_parameters',{}))
            ratio=parameters.get('final_world_size_ratio')
            if ratio is None:
                extents=[o['world_aabb_max_extent_m'] for o in objects]
                ratio=max(extents)/min(extents)
            if ratio>parameters.get('maximum_final_size_ratio',1.5)+1e-9:
                raise ValueError('Accepted scene exceeds the comparable-size limit')
            if not record.get('appearance_balance'):
                raise ValueError('Missing shared appearance balancing evidence')
    saved = record["scene_id"]
    core = {k: v for k, v in record.items() if k != "scene_id"}
    if saved != "comob_" + digest(core):
        raise ValueError("Scene content hash mismatch")


def generate(args, simulation):
    if getattr(args,'optimize_proposals',False) and (args.mode!='object-only' or args.placement_policy!='regions-v4'):
        raise ValueError('Optimized proposals currently require object-only regions-v4')
    categories = tuple(args.interaction or INTERACTIONS)
    if len(set(categories)) != len(categories):
        raise ValueError("Duplicate interaction")
    if args.scenes_per_interaction <= 0 or args.max_attempts <= 0 or args.workers <= 0:
        raise ValueError("Scene count, attempts and workers must be positive")
    if args.preview_count < 0 or not np.isfinite(args.cell_timeout) or args.cell_timeout <= 0:
        raise ValueError("Invalid preview count or cell timeout")
    if (not np.isfinite(getattr(args,'object_size',.4)) or getattr(args,'object_size',.4)<=0
        or not 0<=getattr(args,'size_jitter',.1)<=.2
        or not np.isfinite(getattr(args,'max_size_ratio',1.5)) or getattr(args,'max_size_ratio',1.5)<1):
        raise ValueError('Invalid comparable-size settings')
    records, bindings = load_pools(args.pool, args.mode)
    population = {"unique_geometry": len(records), "source_pools": bindings}
    if args.mode == "object-only":
        rows = inventory_rows(records)
        index = v2._build_selection_index(rows)
        population["eligible_roles"] = {role: len(values) for role, values in index.by_role.items()}
        population["stacking_first_providers"] = len(index.stacking_first_providers)
    identity = dict(schema="comob-generator-run-identity-v1", mode=args.mode,
                    inventory_sha256=digest(records), source_pools=bindings,
                    interactions=list(categories), scenes_per_interaction=args.scenes_per_interaction,
                    simulation=simulation.record(), seed=args.seed, max_attempts=args.max_attempts,
                    preview_count=args.preview_count, producer=producer_hash("generate"), runtime=runtime_versions())
    identity.update(placement_policy=getattr(args, 'placement_policy', 'legacy'),
                    primitive_scale=getattr(args, 'primitive_scale', .4),
                    object_size=getattr(args,'object_size',.4), size_jitter=getattr(args,'size_jitter',.1),
                    max_size_ratio=getattr(args,'max_size_ratio',1.5),
                    balance_db=str(args.balance_db.resolve()) if getattr(args,'balance_db',None) else None)
    if getattr(args,'optimize_proposals',False):identity['optimize_proposals']=True
    plan = {"identity": identity, "population": population,
            "target_scenes": len(categories) * args.scenes_per_interaction}
    if args.dry_run:
        print(json.dumps(plan, indent=2), flush=True)
        return 0
    root = Path(args.output).resolve()
    started = time.monotonic()
    with exclusive_lock(root):
        bind_identity(root, identity)
        ledger=None
        if identity['placement_policy']=='regions-v4':
            from comob_v2.pipeline.usage_balance import Ledger
            ledger=Ledger(identity['balance_db'] or root/'appearance-ledger.sqlite3')
        inventory_path = root / "input-inventory.jsonl"
        if inventory_path.exists():
            if read_jsonl(inventory_path) != records:
                raise ValueError("Run inventory snapshot mismatch")
        else:
            atomic_jsonl(inventory_path, records)
        inventory_sha = file_sha(inventory_path)
        atomic_json(root / "run-operational.json", {"workers": args.workers, "cell_timeout": args.cell_timeout,
                                                   "retry_failed": args.retry_failed})
        tasks = [dict(mode=args.mode, interaction=category, sample_index=i,
                      placement_policy=identity['placement_policy'], primitive_scale=identity['primitive_scale'],
                      object_size=identity['object_size'],size_jitter=identity['size_jitter'],max_size_ratio=identity['max_size_ratio'],
                      balance_db=ledger.path if ledger else None,run_identity_sha=digest(identity),
                      optimize_proposals=identity.get('optimize_proposals',False),
                      cell_id=f"{category}-{i:06d}", simulation=simulation.record(), seed=args.seed,
                      max_attempts=args.max_attempts, preview_count=args.preview_count,
                      inventory_path=str(inventory_path), inventory_sha=inventory_sha)
                 for i in range(args.scenes_per_interaction) for category in categories]
        receipts = {}
        for task in tasks:
            path = root / "cells" / f"{task['cell_id']}.json"
            if not path.exists():
                continue
            receipt = read_json(path)
            if receipt.get("identity_sha256") != digest(identity) or receipt["cell_id"] != task["cell_id"]:
                raise ValueError(f"Cell identity mismatch: {path}")
            if receipt["status"] == "accepted":
                scene = root / receipt["scene"]
                if file_sha(scene) != receipt["scene_sha256"]:
                    raise ValueError(f"Committed scene changed: {scene}")
                validate_scene(read_json(scene), args.mode, simulation)
                if receipt.get("preview"):
                    if file_sha(root / receipt["preview"]) != receipt["preview_sha256"]:
                        raise ValueError(f"Committed preview changed: {receipt['preview']}")
            elif args.retry_failed:
                archive = root / "cell-history" / f"{task['cell_id']}-{time.time_ns()}.json"
                atomic_json(archive, receipt)
                continue
            receipts[task["cell_id"]] = receipt
        pending = [t for t in tasks if t["cell_id"] not in receipts]
        if ledger:ledger.reconcile(digest(identity),receipts.values())
        print(f"generate {args.mode}: {len(records)} objects; {len(receipts)}/{len(tasks)} cells already terminal; "
              f"{simulation.seconds}s simulation = {simulation.steps} steps; timeout={args.cell_timeout}s", flush=True)
        _summarise(root, tasks, receipts, mode=args.mode, started=started, population=population)
        try:
            for index, outcome in bounded_map(run_cell, pending, workers=args.workers, timeout=args.cell_timeout):
                task = pending[index]
                receipt = {"cell_id": task["cell_id"], "interaction": task["interaction"],
                           "identity_sha256": digest(identity), "cell_timeout": args.cell_timeout}
                if not outcome["ok"]:
                    if ledger:ledger.cancel_cell(digest(identity),task['cell_id'])
                    receipt.update(status="failed", failures={outcome["error"].split(":", 1)[0]: 1},
                                   failure_examples=[outcome["error"]], traceback=outcome.get("traceback"),
                                   wall_seconds=outcome.get("wall_seconds"))
                else:
                    value = outcome["value"]
                    record, preview = value.pop("record", None), value.pop("preview", None)
                    receipt.update(value)
                    if record is not None:
                        validate_scene(record, args.mode, simulation)
                        scene_path = Path("scenes") / f"{task['cell_id']}.json"
                        atomic_json(root / scene_path, record)
                        receipt.update(scene=str(scene_path), scene_sha256=file_sha(root / scene_path),
                                       real_object_item_ids=[o["item_id"] for o in record["objects"] if o["kind"] == "real_object"],
                                       real_object_surface_ids=[o["surface_id"] for o in record["objects"] if o["kind"] == "real_object"],
                                       accepted_scene_id=record['scene_id'])
                        if preview is not None:
                            preview_path = Path("previews") / f"{task['cell_id']}.glb"
                            atomic_bytes(root / preview_path, preview)
                            receipt.update(preview=str(preview_path), preview_sha256=file_sha(root / preview_path))
                atomic_json(root / "cells" / f"{task['cell_id']}.json", receipt)
                if ledger and receipt['status']=='accepted':ledger.publish(receipt['usage_token'],receipt['accepted_scene_id'])
                receipts[task["cell_id"]] = receipt
                summary = _summarise(root, tasks, receipts, mode=args.mode, started=started, population=population)
                print(f"{task['cell_id']}: {receipt['status']} accepted={summary['accepted']}/{len(tasks)} "
                      f"failed={summary['failed']} pending={summary['pending']}", flush=True)
        except KeyboardInterrupt:
            _summarise(root, tasks, receipts, mode=args.mode, started=started, population=population,
                       terminal=True, interrupted=True)
            return 130
        summary = _summarise(root, tasks, receipts, mode=args.mode, started=started, population=population, terminal=True)
        atomic_jsonl(root / "scene-index.jsonl", [receipts[t["cell_id"]] for t in tasks
                                                 if receipts[t["cell_id"]]["status"] == "accepted"])
        if ledger:atomic_json(root/'appearance-balance.json',ledger.summary(r['general_object']['surface_equivalence_id'] for r in records))
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if summary["complete"] else 2
