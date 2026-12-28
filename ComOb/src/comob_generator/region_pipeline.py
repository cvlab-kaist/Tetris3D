"""Durable region-cache stage following all committed role measurements."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import time

from .common import ROOT,atomic_json,digest,exclusive_lock,file_sha,read_json
from .metadata_pipeline import DATASETS,jsonl_writer
from .metadata_role_pipeline import PINNED
from .metadata_role_gallery import BASKET_EXAMPLES
from .region_cache import NEW_FEEDBACK,SUPPORT_FEEDBACK,SQUARE_FEEDBACK,read_region,selection_identity,select_one,validate_policy
from .workers import bounded_map

WORK=ROOT.parent/'comob-final/preprocessed'


def connect(path):
    db=sqlite3.connect(path,timeout=60);db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS jobs(dataset TEXT,object_id TEXT,upstream_selection TEXT,previous_roles TEXT,state TEXT,selection TEXT,roles TEXT,counts TEXT,semantic_class TEXT,error TEXT,attempts INTEGER DEFAULT 0,PRIMARY KEY(dataset,object_id))')
    db.execute('CREATE INDEX IF NOT EXISTS region_jobs_state ON jobs(state)')
    return db


def discover(db,profile,limit=None):
    with sqlite3.connect(f'file:{profile}/queue.sqlite3?mode=ro',uri=True) as source:
        rows=source.execute("SELECT dataset,object_id,selection,roles FROM jobs WHERE state='done'").fetchall()
    pinned=(*SQUARE_FEEDBACK,*SUPPORT_FEEDBACK,*NEW_FEEDBACK,*PINNED,*BASKET_EXAMPLES)
    rows.sort(key=lambda r:(r[1] not in pinned,digest([r[0],r[1]])))
    if limit is not None:rows=rows[:limit]
    before=db.total_changes
    db.executemany("INSERT INTO jobs(dataset,object_id,upstream_selection,previous_roles,state) VALUES(?,?,?,?,'pending') ON CONFLICT(dataset,object_id) DO UPDATE SET upstream_selection=excluded.upstream_selection,previous_roles=excluded.previous_roles,state='pending',selection=NULL,roles=NULL,counts=NULL,error=NULL,attempts=0 WHERE jobs.upstream_selection!=excluded.upstream_selection",rows)
    db.commit();return db.total_changes-before


def status(db,identity,policy,phase,upstream_status):
    datasets={}
    for ds in DATASETS:
        states=dict(db.execute('SELECT state,count(*) FROM jobs WHERE dataset=? GROUP BY state',(ds,)))
        roles=Counter();regions={r:Counter() for r in ('stack_provider','can_contain')};changes=Counter();multiple=Counter()
        for tags,counts,previous in db.execute("SELECT roles,counts,previous_roles FROM jobs WHERE dataset=? AND state='done'",(ds,)):
            tags,counts,previous=map(json.loads,(tags,counts,previous))
            roles.update({k:int(v) for k,v in tags.items()})
            for role,c in counts.items():
                regions[role].update(c)
                if c['accepted']>1:multiple[role]+=1
                if tags[role]!=previous[role]:changes[role+('_added' if tags[role] else '_removed')]+=1
        datasets[ds]={'states':states,'requested':sum(states.values()),'roles':dict(roles),'regions':{r:dict(c) for r,c in regions.items()},
                      'objects_with_multiple_regions':dict(multiple),'changes':dict(changes),'invalid_sources':upstream_status['datasets'][ds]['invalid_sources']}
    return {'schema':'comob-region-stage-status-v1','selection_identity':identity,'datasets':datasets,'state':phase,'policy':policy,'updated_at':time.time(),
            'excluded_datasets':['toys4k'],'scope':'all source-region metadata and tags; placement physics is a later stage'}


def export_record(path):
    selected=read_region(path);row=selected['record']
    return row,{'dataset':row['source']['dataset'],'object_id':row['source']['object_id'],'source_sha256':row['source']['source_sha256'],
        'asset_id':row['asset_id'],'selection_identity':selected['selection_identity'],'region_cache':row['region_cache'],
        'selection_sha256':file_sha(path),'measurement':selected['measurement'],'upstream_selection':selected['upstream_selection'],
        'semantic_evidence':row['semantic_evidence'],'coverage':selected['coverage']}


def export_records(paths,workers):
    """Read large candidates in parallel, emitting compact records in source order.

    Batches bound the reorder buffer even if an early source takes much longer
    to decode. Worker exceptions and hard timeouts abort the uncommitted export.
    """
    if workers<1:raise ValueError('Export workers must be positive')
    if workers==1:
        for path in paths:yield export_record(path)
        return
    for start in range(0,len(paths),4096):
        ready={};next_index=0
        for i,result in bounded_map(export_record,paths[start:start+4096],workers=workers,timeout=600):
            if not result['ok']:raise RuntimeError({'source':paths[start+i],'error':result})
            ready[i]=result['value']
            while next_index in ready:
                yield ready.pop(next_index);next_index+=1
        if ready:raise RuntimeError('Incomplete ordered export batch')


def export_dataset(db,output,ds,identity,policy,source_failures,*,workers=8):
    pool=output/ds/'pool';count=0;roles=Counter()
    with exclusive_lock(pool):
        (pool/'export-fingerprint.json').unlink(missing_ok=True)
        with jsonl_writer(pool/'inventory.jsonl') as prepared,jsonl_writer(pool/'tagged-inventory.jsonl') as tagged,jsonl_writer(pool/'metadata.jsonl') as metadata:
            paths=[p for p, in db.execute("SELECT selection FROM jobs WHERE dataset=? AND state='done' ORDER BY object_id",(ds,))]
            for row,entry in export_records(paths,workers):
                if entry['selection_identity']!=identity or entry['dataset']!=ds:raise ValueError('Export selection binding mismatch')
                prepared({**row,'tag_stage':'general'});tagged(row)
                metadata(entry)
                count+=1;roles.update({r:int(row[r]['eligible']) for r in ('general_object','stable_standing','stack_provider','can_contain')})
        failures=db.execute("SELECT count(*) FROM jobs WHERE dataset=? AND state!='done'",(ds,)).fetchone()[0]
        prepared_sha=file_sha(pool/'inventory.jsonl')
        base={'schema':'comob-generator-stage-summary-v1','terminal':True,'complete':failures==0,'accepted':count,'requested':count+failures,
              'failed':failures,'roles':dict(roles),'selection_identity':identity,'policy_sha256':digest(policy),'invalid_sources':source_failures}
        atomic_json(pool/'prepare-summary.json',{**base,'stage':'prepare','inventory_sha256':prepared_sha})
        atomic_json(pool/'tag-summary.json',{**base,'stage':'tag','inventory_sha256':file_sha(pool/'tagged-inventory.jsonl'),'input_inventory_sha256':prepared_sha})
        atomic_json(pool/'policy.json',policy)
        atomic_json(pool/'export-fingerprint.json',{'selection_identity':identity,'count':count,'metadata_sha256':file_sha(pool/'metadata.jsonl')})
    return {'dataset':ds,'count':count,'pool':str(pool),'roles':dict(roles)}


def exports_current(db,output,current_path):
    """Recover a restart after completed jobs but before export publication."""
    try:
        exports=read_json(output/'exports.json')
        if read_json(current_path)!={'selection_identity':output.name,'profile':str(output),'exports':exports}:return False
        if len(exports)!=len(DATASETS) or {e['dataset'] for e in exports}!=set(DATASETS):return False
        for e in exports:
            ds=e['dataset'];pool=Path(e['pool']);marker=read_json(pool/'export-fingerprint.json');tag=read_json(pool/'tag-summary.json')
            expected=dict(db.execute("SELECT object_id,selection FROM jobs WHERE dataset=? AND state='done'",(ds,)))
            if e['count']!=len(expected) or marker['count']!=len(expected) or tag['accepted']!=len(expected):return False
            if marker['selection_identity']!=output.name or tag['roles']!=e['roles']:return False
            if file_sha(pool/'metadata.jsonl')!=marker['metadata_sha256']:return False
            actual={}
            with (pool/'metadata.jsonl').open() as stream:
                for line in stream:
                    row=json.loads(line);oid=row['object_id']
                    if row['dataset']!=ds or oid in actual:return False
                    actual[oid]=row['region_cache']['selection']
            if actual!=expected:return False
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


def run(args):
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    policy=validate_policy(read_json(args.policy))
    while True:
        upstream=read_json(args.upstream/'current.json')
        identity=selection_identity(policy,file_sha(args.reviews),upstream['selection_identity'])
        output=root/'profiles'/identity
        with exclusive_lock(output):
            atomic_json(output/'identity.json',{'selection_identity':identity,'policy':policy,'reviews_sha256':file_sha(args.reviews),'upstream':upstream})
            db=connect(output/'queue.sqlite3')
            dirty=not exports_current(db,output,root/'current.json')
            while True:
                dirty|=discover(db,upstream['profile'],args.limit)>0
                if args.retry_failed:
                    db.execute("UPDATE jobs SET state='pending' WHERE state='failed' AND attempts<3");db.commit()
                tasks_rows=db.execute("SELECT dataset,object_id,upstream_selection FROM jobs WHERE state='pending' ORDER BY rowid").fetchall()
                tasks=[{'upstream_selection':p,'policy':policy,'reviews':str(args.reviews.resolve()),'root':str((args.measurement_root or root).resolve()),'output':str(output),'identity':identity} for _,_,p in tasks_rows]
                last_report=0;last_commit=time.monotonic();uncommitted=0
                upstream_status=read_json(args.upstream/'status.json')
                for i,outcome in bounded_map(select_one,tasks,workers=args.workers,timeout=args.task_timeout) if tasks else []:
                    ds,oid,path=tasks_rows[i]
                    if outcome['ok']:
                        v=outcome['value']
                        db.execute("UPDATE jobs SET state='done',selection=?,roles=?,counts=?,semantic_class=?,error=NULL,attempts=attempts+1 WHERE dataset=? AND object_id=? AND upstream_selection=?",(v['selection'],json.dumps(v['roles']),json.dumps(v['counts']),v['semantic_class'],ds,oid,path))
                    else:
                        db.execute("UPDATE jobs SET state='failed',error=?,attempts=attempts+1 WHERE dataset=? AND object_id=? AND upstream_selection=?",(json.dumps(outcome),ds,oid,path))
                    dirty=True;uncommitted+=1
                    if uncommitted>=100 or time.monotonic()-last_commit>=1:
                        db.commit();last_commit=time.monotonic();uncommitted=0
                    if time.monotonic()-last_report>20:
                        current=status(db,identity,policy,'processing',upstream_status);atomic_json(root/'status.json',current)
                        if args.public:atomic_json(args.public/'status.json',current)
                        print(json.dumps({'states':dict(db.execute('SELECT state,count(*) FROM jobs GROUP BY state'))}),flush=True)
                        last_report=time.monotonic()
                db.commit()
                if dirty:
                    current=status(db,identity,policy,'exporting',upstream_status)
                    atomic_json(root/'status.json',current)
                    if args.public:atomic_json(args.public/'status.json',current)
                    exports=[]
                    for ds in DATASETS:
                        exports.append(export_dataset(db,output,ds,identity,policy,upstream_status['datasets'][ds]['invalid_sources']))
                        print(json.dumps({'exported':ds,'count':exports[-1]['count']}),flush=True)
                    atomic_json(output/'exports.json',exports)
                    atomic_json(root/'current.json',{'selection_identity':identity,'profile':str(output),'exports':exports})
                    dirty=False
                if args.public:
                    from .region_gallery import build,publication
                    marker,expected=publication(output,args.public)
                    if not marker.exists() or read_json(marker)!=expected:build(output,args.public,root/'status.json')
                current=status(db,identity,policy,'watching_measurements' if args.watch else 'complete',upstream_status)
                atomic_json(root/'status.json',current)
                if args.public:atomic_json(args.public/'status.json',current)
                if not args.watch:return int(any(d['states'].get('failed',0) for d in current['datasets'].values()))
                time.sleep(args.poll_seconds)
                if read_json(args.upstream/'current.json')['selection_identity']!=upstream['selection_identity']:
                    break
            db.close()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream',type=Path,default=WORK/'metadata-v2')
    p.add_argument('--root',type=Path,default=WORK/'regions-v1')
    p.add_argument('--measurement-root',type=Path,help='Reuse numeric region caches while keeping policy experiment outputs in a separate root')
    p.add_argument('--policy',type=Path,default=ROOT/'configs/region-policy-v1.json')
    p.add_argument('--reviews',type=Path,default=ROOT/'configs/region-semantic-reviews.json')
    p.add_argument('--public',type=Path)
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--task-timeout',type=float,default=600)
    p.add_argument('--poll-seconds',type=float,default=60)
    p.add_argument('--watch',action='store_true');p.add_argument('--retry-failed',action='store_true');p.add_argument('--limit',type=int)
    args=p.parse_args(argv)
    if args.workers<1 or args.task_timeout<=0 or args.poll_seconds<=0:p.error('Workers and durations must be positive')
    return run(args)
