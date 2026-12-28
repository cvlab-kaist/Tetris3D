"""Recover metadata excluded by importer resource caps, without changing physics.

Uses the same deterministic geometry importer with a separately identified resource
profile. Texture decoding is unnecessary for geometry metadata and is omitted. This
module never edits the pinned importer or relaxes its format/finite-geometry checks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sqlite3
import time

import numpy as np
import trimesh
from trimesh.exchange import gltf

from comob_v2.assets import importer
from comob_v2.tags.essential import build_lightweight_proxy, _face_rows, _stable_standing
from comob_v2.tags.general import build_general_rigid_bundle
from .common import ROOT, DEFAULT_TAG_CONFIG, digest, exclusive_lock, file_sha, read_json, atomic_json, atomic_bytes
from .measurements import measure_one
from .metadata_pipeline import (WORK, DEFAULT_POLICY, connect, packed, unpacked, set_state,
                               enqueue, select_one, store_outcome, get_state)
from .metadata_policy import policy_identity, validate_policy
from .pool import _write_cache, _blank_tag
from .workers import bounded_map

PROFILE = {"name": "geometry-metadata-large-v2", "max_payload_bytes": 4*2**30,
           "max_nodes": 200000, "max_vertices": 40000000, "max_faces": 40000000,
           "skip_materials": True, "address_space_gib": 28, "literal_mesh_names": True}


@contextmanager
def importer_profile(profile=PROFILE):
    keys = {"MAX_PAYLOAD_BYTES": profile["max_payload_bytes"], "MAX_NODES": profile["max_nodes"],
            "MAX_VERTICES": profile["max_vertices"], "MAX_FACES": profile["max_faces"]}
    previous = {k:getattr(importer,k) for k in keys}
    original_load = trimesh.load
    original_unique_name = gltf.unique_name
    def unique_name(start, contains, counts=None):
        # trimesh 4.12.2 formats a duplicate mesh name as a Python format
        # string. Braces in valid GLTF names must instead remain literal.
        if not isinstance(start,str) or not any(c in start for c in "{}"):
            return original_unique_name(start,contains,counts=counts)
        if start not in contains:
            return start
        increment = counts.get(start,0) if counts is not None else 0
        prefix = start
        split = start.rsplit('_',1)
        if len(split)==2 and increment==0:
            try:
                increment = int(split[1])
                prefix = split[0]
            except ValueError:
                pass
        for i in range(increment+1,2+increment+len(contains)):
            candidate = prefix+'_'+str(i)
            if candidate not in contains:
                if counts is not None: counts[start]=i
                return candidate
        raise ValueError('Unable to establish unique mesh name')
    def load(*args, **kwargs):
        if kwargs.get("file_type") == "glb":
            kwargs["skip_materials"] = profile["skip_materials"]
        return original_load(*args,**kwargs)
    try:
        for k,v in keys.items(): setattr(importer,k,v)
        trimesh.load = load
        gltf.unique_name = unique_name
        yield
    finally:
        trimesh.load = original_load
        gltf.unique_name = original_unique_name
        for k,v in previous.items(): setattr(importer,k,v)


def recovery_producer(baseline):
    return digest({"baseline_measurement_producer": baseline, "resource_profile": PROFILE,
                   "recovery_code_sha256": file_sha(__file__),
                   "import_code": {name: file_sha(ROOT / "vendor/comob-v2/src/comob_v2/assets" / name)
                                   for name in ("importer.py", "gltf_rest_pose.py", "gltf_skin_grid.py")}})


def prepare_raw(task):
    source = task["source"]
    path = Path(source["mesh"])
    before = path.stat()
    if path.is_symlink() or before.st_size != source["verified_size"] or before.st_mtime_ns != source["verified_mtime_ns"]:
        raise ValueError("Source no longer matches verified download metadata")
    if before.st_size > PROFILE["max_payload_bytes"]:
        raise ValueError("Source exceeds the geometry metadata recovery resource profile")
    if file_sha(path) != source["source_sha256"]:
        raise ValueError("Source SHA256 no longer matches verified download")
    with importer_profile():
        imported = importer.import_glb_path(path)
    after = path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino) != (after.st_size,after.st_mtime_ns,after.st_ino):
        raise ValueError("Source changed during geometry import")
    vertices = np.ascontiguousarray(imported.vertices,dtype=np.float64)
    faces = np.ascontiguousarray(imported.faces,dtype=np.int64)
    asset_id = "a_" + hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
    general,surface = build_general_rigid_bundle(asset_id,vertices,faces)
    proxy = build_lightweight_proxy(surface,vertex_limit=task["stable_config"]["proxy_vertex_limit"])
    stable = _stable_standing(proxy,_face_rows(proxy),task["stable_config"])
    item_id = "src_" + digest([source["dataset"],source["object_id"],source["source_sha256"]])
    cache = Path(task["asset_cache"])
    _write_cache(cache,item_id,asset_id,surface,proxy)
    return {"schema":"comob-generator-inventory-v1","status":"tagged","tag_stage":"general",
        "item_id":item_id,"asset_id":asset_id,"partition":source["dataset"],"kind":"general_object",
        "general_record":general,"general_object":{"eligible":True,"eligible_scale_bins":list(range(len(general["scale_rows"]))),
            "normalized_extent_xyz":general["normalized_extent_xyz"],"surface_equivalence_id":surface.surface_equivalence_id,"reason":None},
        "stable_standing":stable,"stack_provider":_blank_tag(),"can_contain":_blank_tag(),
        "source":{**source,"coordinate_transform":"gltf_y_up_to_z_up","coordinate_transform_matrix":importer.Y_UP_TO_Z_UP.tolist(),
                  "metadata_import_resource_profile":PROFILE},"cache_root":str(cache),"preparation_producer":task["producer"],
        "tag_producer":task["producer"],"tag_config_sha256":digest(task["stable_config"]),
        "proxy":{"mode":"bounded_convex_hull_or_box_v1","vertex_count":len(proxy.vertices),"face_count":len(proxy.faces)}}


def recover_one(task):
    # Workers are isolated from the ordinary metadata service. Bound pathological assets.
    _,hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = int(PROFILE["address_space_gib"]*2**30)
    resource.setrlimit(resource.RLIMIT_AS,(min(limit,hard) if hard != resource.RLIM_INFINITY else limit,hard))
    if "record" not in task:
        task = {**task,"record":prepare_raw(task)}
    measured = measure_one(task)
    return select_one({"receipt":measured["path"],"policy":task["policy"],"output":task["selection_root"]})


def setup_table(db):
    db.execute("CREATE TABLE IF NOT EXISTS recovery (dataset TEXT, object_id TEXT, source_version TEXT, producer TEXT, "
               "state TEXT, attempts INTEGER DEFAULT 0, error TEXT, updated REAL, PRIMARY KEY(dataset,object_id,source_version,producer))")
    db.commit()


def ingest_previous_failures(db, root, work, producer):
    """Do not silently narrow dataset coverage to the old successfully prepared pool."""
    for dataset in ("3dfuture","abo","hssd"):
        path = work/dataset/"normalize-failures.json"
        if not path.exists(): continue
        for failure in read_json(path):
            source_path = Path(failure["source"])
            object_id = source_path.stem
            if db.execute("SELECT 1 FROM jobs WHERE dataset=? AND object_id=?",(dataset,object_id)).fetchone():
                continue
            stat = source_path.stat()
            checksum = file_sha(source_path)
            source = {"dataset":dataset,"object_id":object_id,"mesh":str(source_path),"source_sha256":checksum,
                      "verified_size":stat.st_size,"verified_mtime_ns":stat.st_mtime_ns,
                      "previous_normalize_failure":failure["error"]}
            task = {"dataset":dataset,"object_id":object_id,"source_version":digest([checksum,stat.st_size,stat.st_mtime_ns]),
                    "source":source,"producer":producer,"root":str(root),
                    "asset_cache":str(root/dataset/"asset-cache"),
                    "stable_config":read_json(DEFAULT_TAG_CONFIG)["stable_standing"]}
            # Insert and mark failed atomically so the ordinary Objaverse worker cannot claim it.
            enqueue(db,task)
            db.execute("UPDATE jobs SET state='failed',error=? WHERE dataset=? AND object_id=?",
                       (json.dumps({"ok":False,"error":"inherited_normalize_failure: "+failure["error"]}),dataset,object_id))
            set_state(db,"recovery_exports_revision",get_state(db,"recovery_exports_revision",0)+1)
            db.commit()


def claim(db, root, producer, policy, limit):
    tasks = []
    records = db.execute("SELECT j.dataset,j.object_id,j.source_version,j.task,j.error FROM jobs j "
        "LEFT JOIN recovery r ON r.dataset=j.dataset AND r.object_id=j.object_id AND r.source_version=j.source_version AND r.producer=? "
        "WHERE j.state='failed' AND r.object_id IS NULL ORDER BY CASE j.dataset WHEN 'objaverse' THEN 1 ELSE 0 END,j.object_id",(producer,)).fetchall()
    for dataset,object_id,source_version,data,error in records:
        failure=json.loads(error)
        reason=failure["error"]
        literal_name_error=("trimesh could not decode" in reason and
                            "unique_name" in failure.get("traceback","") and
                            "formatter.format(i)" in failure.get("traceback",""))
        if not literal_name_error and not any(k in reason for k in ("cap exceeded","C2 cap","task_timeout","worker_exit","inherited_normalize_failure")):
            continue
        task=unpacked(data)
        storage=Path(task.get("asset_cache",root))
        while not storage.exists(): storage=storage.parent
        if min(shutil.disk_usage(storage).free,shutil.disk_usage(root).free)<20*2**30:
            continue
        task.update(producer=producer,policy=policy,selection_root=str(root/"profiles"/policy_identity(policy)))
        changed=db.execute("UPDATE jobs SET state='running_large',updated=? WHERE dataset=? AND object_id=? AND source_version=? AND state='failed'",
                           (time.time(),dataset,object_id,source_version)).rowcount
        if not changed:
            db.rollback()
            continue
        db.execute("INSERT INTO recovery VALUES (?,?,?,?,?,1,NULL,?)",(dataset,object_id,source_version,producer,"running",time.time()))
        db.commit()
        tasks.append(task)
        if len(tasks)>=limit: break
    return tasks


def finish(db,task,result):
    if result["ok"]:
        store_outcome(db,task,result)
        state="done"
    else:
        db.execute("UPDATE jobs SET state='failed',error=?,updated=? WHERE dataset=? AND object_id=? AND source_version=?",
            (json.dumps(result),time.time(),task["dataset"],task["object_id"],task["source_version"]))
        db.commit()
        state="failed"
    db.execute("UPDATE recovery SET state=?,error=?,updated=? WHERE dataset=? AND object_id=? AND source_version=? AND producer=?",
        (state,None if result["ok"] else json.dumps(result),time.time(),task["dataset"],task["object_id"],task["source_version"],task["producer"]))
    set_state(db,"recovery_exports_revision",get_state(db,"recovery_exports_revision",0)+1)
    db.commit()


class RecoveryTasks:
    def __init__(self,db,root,producer,policy,seeds,once=False):
        self.db,self.root,self.producer,self.policy=db,root,producer,policy
        self.seeds=list(seeds)
        self.initial=len(seeds)
        self.once=once
        self.active={}
        self.index=0
    def __len__(self): return self.initial
    def __iter__(self): return self
    def __next__(self):
        if self.seeds:
            task=self.seeds.pop(0)
        elif not self.once:
            tasks=claim(self.db,self.root,self.producer,self.policy,1)
            if not tasks: raise StopIteration
            task=tasks[0]
        else: raise StopIteration
        self.active[self.index]=task
        self.index+=1
        return task


def report(db,root,producer):
    counts=dict(db.execute("SELECT state,count(*) FROM recovery WHERE producer=? GROUP BY state",(producer,)))
    status={"producer":producer,"resource_profile":PROFILE,"counts":counts,"updated_at":time.time()}
    set_state(db,"recovery",status)
    db.commit()
    atomic_json(root/"recovery-status.json",status)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=WORK/"metadata-v1")
    parser.add_argument("--work",type=Path,default=WORK)
    parser.add_argument("--policy",type=Path,default=DEFAULT_POLICY)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--task-timeout",type=float,default=1800)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args(argv)
    root=args.root.resolve()
    policy=validate_policy(read_json(args.policy))
    baseline=read_json(root/"identity.json")["measurement_producer"]
    producer=recovery_producer(baseline)
    with exclusive_lock(root/"recovery-lock"):
        atomic_bytes(root/"recovery-code"/(file_sha(__file__)+".py"),Path(__file__).read_bytes())
        db=connect(root)
        setup_table(db)
        # Only this service owns running_large; a stopped launcher leaves durable claims.
        db.execute("UPDATE jobs SET state='failed' WHERE state='running_large'")
        db.execute("DELETE FROM recovery WHERE state='running'")
        db.commit()
        ingest_previous_failures(db,root,args.work.resolve(),producer)
        while True:
            seeds=claim(db,root,producer,policy,args.workers)
            tasks=RecoveryTasks(db,root,producer,policy,seeds,args.once)
            report(db,root,producer)
            for index,result in bounded_map(recover_one,tasks,workers=args.workers,timeout=args.task_timeout) if tasks else []:
                task=tasks.active.pop(index)
                finish(db,task,result)
                print(json.dumps({"dataset":task["dataset"],"object_id":task["object_id"],"recovered":result["ok"],
                                  "error":result.get("error")}),flush=True)
                report(db,root,producer)
            report(db,root,producer)
            if args.once: return 0
            if not tasks: time.sleep(30)


if __name__=="__main__":
    raise SystemExit(main())
