"""Source-centred, resumable two-interaction scheduling with reusable providers."""
from __future__ import annotations
from collections import Counter
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import time

from .common import (ROOT, INTERACTIONS, Simulation, atomic_bytes, atomic_json, bind_identity,
    digest, exclusive_lock, file_sha, producer_hash, read_json, runtime_versions)
from .generate import run_cell, validate_scene
from .interaction_catalog import Catalog
from .anchored_workers import scheduled_map
from .anchored_devices import parse_devices
from comob_v2.pipeline.usage_balance import Ledger


def category_weights(name):
    if name=='feasibility':return {'stacking':.50,'containing':.20,'leaning':.10,'touching':.10,'piled':.10}
    if name=='throughput':return {'stacking':.60,'touching':.20,'containing':.10,'leaning':.05,'piled':.05}
    return {category:1/len(INTERACTIONS) for category in INTERACTIONS}


def algorithm_identity():
    files=[*Path(__file__).parent.glob('anchored*.py'),Path(__file__).parent/'interaction_catalog.py',
        ROOT/'scripts/prepare_catalog_sources.py',ROOT/'scripts/build_interaction_pool.py',
        Path(__file__).parent/'collision_bounds.py']
    return {'engine':producer_hash('generate'),'coordinator':{str(p.relative_to(ROOT)):file_sha(p) for p in files}}


def dispatch(task):
    before=resource.getrusage(resource.RUSAGE_SELF);started=time.monotonic()
    if task['job_kind']=='prepare':
        from scripts.prepare_catalog_sources import prepare
        previous=os.environ.get('COMOB_CUACD_BUILD')
        previous_backend=os.environ.get('COMOB_COLLISION_BACKEND')
        previous_device=os.environ.get('COMOB_CUACD_DEVICE')
        try:
            if task.get('gpu_preparation'):
                os.environ['COMOB_CUACD_BUILD']='1'
                os.environ['COMOB_COLLISION_BACKEND']='cuacd'
                if task.get('gpu_device') is not None:os.environ['COMOB_CUACD_DEVICE']=str(task['gpu_device'])
            if task.get('cpu_fallback') or task.get('cpu_preparation'):
                os.environ['COMOB_COLLISION_BACKEND']='coacd'
                os.environ.pop('COMOB_CUACD_BUILD',None)
            value=prepare({'catalog':task['catalog_path'],'source_key':task['anchor_source_key']})
        finally:
            if previous is None:os.environ.pop('COMOB_CUACD_BUILD',None)
            else:os.environ['COMOB_CUACD_BUILD']=previous
            if previous_backend is None:os.environ.pop('COMOB_COLLISION_BACKEND',None)
            else:os.environ['COMOB_COLLISION_BACKEND']=previous_backend
            if previous_device is None:os.environ.pop('COMOB_CUACD_DEVICE',None)
            else:os.environ['COMOB_CUACD_DEVICE']=previous_device
    else:value=run_cell(task)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    value.update(worker_cpu_seconds=usage.ru_utime+usage.ru_stime-before.ru_utime-before.ru_stime,
        dispatch_seconds=time.monotonic()-started,peak_rss_kib=usage.ru_maxrss)
    return value


class Coordinator:
    def __init__(self,args,root,catalog,identity,simulation):
        self.args=args;self.root=root;self.catalog=catalog;self.identity=identity;self.simulation=simulation
        self.identity_sha=digest(identity);self.ledger=Ledger(root/'appearance-ledger.sqlite3')
        self.started=time.monotonic();self.last_report=0.;self.peaks={'workers':0,'heavy_workers':0}
        self.db=sqlite3.connect(root/'jobs.sqlite3',timeout=60)
        self.db.executescript('''PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS anchors(source_key TEXT PRIMARY KEY,rank INTEGER,dataset TEXT,object_id TEXT,face_count INTEGER,category_order TEXT,state TEXT);
          CREATE TABLE IF NOT EXISTS jobs(cell_id TEXT PRIMARY KEY,source_key TEXT,slot INTEGER,category TEXT,state TEXT,receipt TEXT,round INTEGER NOT NULL DEFAULT 0,UNIQUE(source_key,slot,category,round));
          CREATE INDEX IF NOT EXISTS anchor_queue ON anchors(state,rank);
          CREATE INDEX IF NOT EXISTS job_queue ON jobs(state,source_key);
          CREATE INDEX IF NOT EXISTS job_categories ON jobs(category,state);
          CREATE TABLE IF NOT EXISTS preparation(source_key TEXT PRIMARY KEY,receipt TEXT);''')
        self.finished=Counter(dict(self.db.execute('SELECT state,count(*) FROM jobs GROUP BY state')))
        self.worker_seconds=Counter();self.cpu_seconds=Counter()
        self.prepare_limit=int(getattr(args,'prepare_workers',0))
        self.gpu_retry_limit=int(getattr(args,'gpu_fallback_workers',0))
        self.gpu_devices=parse_devices(getattr(args,'gpu_devices',None))
        self.gpu_device_cursor=0
        if self.gpu_devices:self.peaks['gpu_workers_per_device']={str(d):0 for d in self.gpu_devices}
        self.heavy_limit=int(getattr(args,'heavy_workers',4))
        self.heavy_face_budget=int(getattr(args,'heavy_face_budget',0))
        self.peaks.update(heavy_source_faces=0,heavy_workers_while_over_face_budget=0)
        self.gpu_preparation=os.environ.get('COMOB_COLLISION_BACKEND')=='cuacd'
        if self.prepare_limit:
            self.db.execute('CREATE TEMP TABLE ready_sources(source_key TEXT PRIMARY KEY)')
            self.db.executemany('INSERT INTO ready_sources VALUES(?)',
                self.catalog.db.execute("SELECT source_key FROM sources WHERE state='ready'"))
            self.db.commit()
        if self.prepare_limit or self.gpu_retry_limit:
            self.peaks['preparation_workers']=0
            self.peaks['cpu_fallback_workers']=0
            self.peaks['cpu_preparation_workers']=0

    def initialize(self,keys):
        for rank,key in enumerate(keys):
            source=self.catalog.db.execute('SELECT dataset,object_id,face_count FROM sources WHERE source_key=?',(key,)).fetchone()
            weights = category_weights(getattr(self.args,'category_order','uniform'))
            def priority(category):
                value=int(digest([self.args.seed,key,category,'anchor-interaction-order'])[:13],16)
                return -math.log((value+.5)/2**52)/weights[category]
            order=sorted(INTERACTIONS,key=priority) if getattr(self.args,'category_order','uniform')!='uniform' else sorted(INTERACTIONS,key=lambda category:digest([self.args.seed,key,category,'anchor-interaction-order']))
            self.db.execute('INSERT OR IGNORE INTO anchors VALUES(?,?,?,?,?,?,?)',(key,rank,*source,json.dumps(order),'pending'))
        self.db.commit()
        # Finish receipts are the commit point; recover interrupted coordinator writes.
        self.db.execute("UPDATE jobs SET state='pending' WHERE state='running'")
        self.db.execute("UPDATE anchors SET state='pending' WHERE state='preparing'")
        self.db.execute("UPDATE anchors SET state='cpu_pending' WHERE state='cpu_preparing'")
        self.db.execute("UPDATE anchors SET state='gpu_pending' WHERE state='gpu_retrying'")
        receipts=[]
        for cell,key,slot,category,state in self.db.execute('SELECT cell_id,source_key,slot,category,state FROM jobs').fetchall():
            path=self.root/'cells'/f'{cell}.json'
            if not path.exists():continue
            receipt=read_json(path)
            if receipt['identity_sha256']!=self.identity_sha:raise ValueError('Receipt belongs to another anchor plan')
            if receipt['status']=='accepted':
                if file_sha(self.root/receipt['scene'])!=receipt['scene_sha256']:raise ValueError('Committed scene changed')
                validate_scene(read_json(self.root/receipt['scene']),self.args.mode,self.simulation)
                if receipt.get('preview') and file_sha(self.root/receipt['preview'])!=receipt['preview_sha256']:raise ValueError('Committed preview changed')
            self.db.execute('UPDATE jobs SET state=?,receipt=? WHERE cell_id=?',(receipt['status'],json.dumps(receipt),cell));receipts.append(receipt)
        self.db.commit();self.ledger.reconcile(self.identity_sha,receipts)
        for key, in self.db.execute("SELECT source_key FROM anchors WHERE state='active'").fetchall():self.ensure_jobs(key)
        self.finished=Counter(dict(self.db.execute('SELECT state,count(*) FROM jobs GROUP BY state')))

    def ensure_jobs(self,key):
        if getattr(self.args,'probe_attempts',0):
            return self.ensure_progressive_jobs(key)
        order=json.loads(self.db.execute('SELECT category_order FROM anchors WHERE source_key=?',(key,)).fetchone()[0])
        jobs=self.db.execute('SELECT slot,category,state FROM jobs WHERE source_key=?',(key,)).fetchall()
        used={category for _,category,_ in jobs};open_slots=[]
        successes=[category for _,category,state in jobs if state=='accepted']
        distinct=getattr(self.args,'distinct_categories',False)
        limit=5+int(bool(successes) and not distinct)
        scheduled=len(jobs)
        for slot in range(2):
            if getattr(self.args,'sequential_slots',False) and (open_slots or any(state in ('pending','running') for _,_,state in jobs)):
                break
            if any(s==slot and state in ('accepted','pending','running') for s,_,state in jobs):continue
            if scheduled>=limit:continue
            tried={category for s,category,_ in jobs if s==slot}
            repeat=[category for category in successes if category not in tried] if not distinct else []
            remaining=repeat+[category for category in order if category not in used]
            if not remaining:continue
            category=remaining[0];used.add(category);cell=f'{category}-{key[:20]}-s{slot}'
            self.db.execute('INSERT INTO jobs(cell_id,source_key,slot,category,state,receipt) VALUES(?,?,?,?,?,NULL)',(cell,key,slot,category,'pending'));open_slots.append(slot)
            scheduled+=1
        final=self.db.execute('SELECT state FROM jobs WHERE source_key=?',(key,)).fetchall()
        active=any(state in ('pending','running') for state, in final)
        accepted=sum(state=='accepted' for state, in final)
        state='active' if active else 'complete' if accepted==2 else 'shortfall'
        self.db.execute('UPDATE anchors SET state=? WHERE source_key=?',(state,key));self.db.commit()

    def ensure_progressive_jobs(self,key):
        """Probe every available type cheaply before spending its remaining budget."""
        order=json.loads(self.db.execute('SELECT category_order FROM anchors WHERE source_key=?',(key,)).fetchone()[0])
        jobs=self.db.execute('SELECT slot,category,state,round FROM jobs WHERE source_key=?',(key,)).fetchall()
        distinct=getattr(self.args,'distinct_categories',False)
        successes=[category for _,category,state,_ in jobs if state=='accepted']
        rounds=2*(1+getattr(self.args,'recovery_passes',0))
        used={phase:{category for _,category,_,r in jobs if r==phase} for phase in range(rounds)}
        for slot in range(2):
            if getattr(self.args,'sequential_slots',False) and any(state in ('pending','running') for _,_,state,_ in jobs):
                break
            if any(s==slot and state in ('accepted','pending','running') for s,_,state,_ in jobs):continue
            available=[]
            for epoch in range(rounds//2):
                probe,remainder=2*epoch,2*epoch+1
                if any(r<probe and state in ('pending','running') for _,_,state,r in jobs):break
                if not distinct:
                    for category in successes:
                        for phase in (probe,remainder):
                            if not any(s==slot and cat==category and r==phase for s,cat,_,r in jobs):
                                available.append((category,phase));break
                if not available:
                    available=[(category,probe) for category in order if category not in used[probe]
                               and (not distinct or category not in successes)]
                if not available and not any(r==probe and state in ('pending','running') for _,_,state,r in jobs):
                    available=[(category,remainder) for category in order if category not in used[remainder]
                               and (not distinct or category not in successes)]
                if available:break
            if not available:continue
            category,phase=available[0]
            cell=f'{category}-{key[:20]}-s{slot}-r{phase}'
            self.db.execute('INSERT INTO jobs(cell_id,source_key,slot,category,state,receipt,round) VALUES(?,?,?,?,?,NULL,?)',
                            (cell,key,slot,category,'pending',phase))
            jobs.append((slot,category,'pending',phase));used[phase].add(category)
        active=any(state in ('pending','running') for _,_,state,_ in jobs)
        accepted=sum(state=='accepted' for _,_,state,_ in jobs)
        state='active' if active else 'complete' if accepted==2 else 'shortfall'
        self.db.execute('UPDATE anchors SET state=? WHERE source_key=?',(state,key));self.db.commit()

    def prefetch(self,active,face_condition):
        preparing=sum(t['job_kind']=='prepare' and not (t.get('cpu_fallback') or t.get('cpu_preparation')) for t in active)
        self.peaks['preparation_workers']=max(self.peaks['preparation_workers'],preparing)
        if preparing>=self.prepare_limit:return None
        while True:
            row=self.db.execute("SELECT a.source_key,a.face_count,a.state FROM anchors a LEFT JOIN ready_sources r USING(source_key) WHERE a.state IN ('pending','gpu_pending') AND r.source_key IS NULL"+face_condition+' ORDER BY a.rank LIMIT 1').fetchone()
            if row is None:return None
            key,faces,previous_state=row
            state=self.catalog.db.execute('SELECT state FROM sources WHERE source_key=?',(key,)).fetchone()[0]
            if state=='ready':
                self.db.execute('INSERT OR IGNORE INTO ready_sources VALUES(?)',(key,));self.db.commit();continue
            if state=='failed' and not self.args.retry_preparation:
                self.db.execute("UPDATE anchors SET state='prepare_failed' WHERE source_key=?",(key,));self.db.commit();continue
            self.db.execute('UPDATE anchors SET state=? WHERE source_key=?',('gpu_retrying' if previous_state=='gpu_pending' else 'preparing',key));self.db.commit()
            return {'job_kind':'prepare','anchor_source_key':key,'source_face_count':faces,
                'catalog_path':str(self.catalog.path.resolve()),'timeout_seconds':self.args.prepare_timeout,
                'gpu_preparation':self.gpu_preparation,
                'after_cpu_failure':previous_state=='gpu_pending',
                '_active_preparation_workers_at_dispatch':preparing+1}

    def pick(self,active):
        self.peaks['workers']=max(self.peaks['workers'],len(active))
        heavy=sum(t['source_face_count']>1_000_000 for t in active)
        self.peaks['heavy_workers']=max(self.peaks['heavy_workers'],heavy)
        heavy_faces=sum(t['source_face_count'] for t in active if t['source_face_count']>1_000_000)
        self.peaks['heavy_source_faces']=max(self.peaks['heavy_source_faces'],heavy_faces)
        if self.heavy_face_budget and heavy_faces>self.heavy_face_budget:
            self.peaks['heavy_workers_while_over_face_budget']=max(self.peaks['heavy_workers_while_over_face_budget'],heavy)
        if self.args.target_accepted and self.finished['accepted']>=self.args.target_accepted:return None
        face_limit=1_000_000 if heavy>=self.heavy_limit else None
        if face_limit is None and self.heavy_face_budget and heavy:
            face_limit=max(1_000_000,self.heavy_face_budget-heavy_faces)
        # A source larger than the face budget may run alone among heavy tasks.
        # It is never removed from the source plan.
        face_condition=f' AND a.face_count<={face_limit}' if face_limit is not None else ''
        if self.gpu_retry_limit:
            preparing=sum(bool(t.get('gpu_preparation')) for t in active)
            cpu_preparing=sum(bool(t.get('cpu_preparation')) for t in active)
            self.peaks['preparation_workers']=max(self.peaks['preparation_workers'],preparing)
            self.peaks['cpu_preparation_workers']=max(self.peaks['cpu_preparation_workers'],cpu_preparing)
            busy={t.get('gpu_device') for t in active if t.get('gpu_preparation')}
            ordered=self.gpu_devices[self.gpu_device_cursor:]+self.gpu_devices[:self.gpu_device_cursor]
            available=[d for d in ordered if d not in busy] if self.gpu_devices else [None]
            if preparing<self.gpu_retry_limit and available:
                row=self.db.execute("SELECT source_key,face_count FROM anchors a WHERE state='gpu_pending'"+face_condition+' ORDER BY rank LIMIT 1').fetchone()
                if row is not None:
                    key,faces=row
                    self.db.execute("UPDATE anchors SET state='gpu_retrying' WHERE source_key=?",(key,));self.db.commit()
                    device=available[0]
                    if device is not None:
                        self.gpu_device_cursor=(self.gpu_devices.index(device)+1)%len(self.gpu_devices)
                        self.peaks['gpu_workers_per_device'][str(device)]=1
                    return {'job_kind':'prepare','anchor_source_key':key,'source_face_count':faces,
                        'catalog_path':str(self.catalog.path.resolve()),'timeout_seconds':self.args.prepare_timeout,
                        'gpu_preparation':True,'after_cpu_failure':True,'gpu_device':device,
                        '_active_preparation_workers_at_dispatch':preparing+1}
        if self.prepare_limit:
            task=self.prefetch(active,face_condition)
            if task is not None:return task
            fallbacks=sum(bool(t.get('cpu_fallback')) for t in active)
            self.peaks['cpu_fallback_workers']=max(self.peaks['cpu_fallback_workers'],fallbacks)
            cpu_preparing=sum(bool(t.get('cpu_fallback') or t.get('cpu_preparation')) for t in active)
            self.peaks['cpu_preparation_workers']=max(self.peaks['cpu_preparation_workers'],cpu_preparing)
            cpu_limit=getattr(self.args,'cpu_prepare_workers',0)
            if fallbacks<getattr(self.args,'cpu_fallback_workers',4) and (not cpu_limit or cpu_preparing<cpu_limit):
                row=self.db.execute("SELECT source_key,face_count FROM anchors a WHERE state='cpu_pending'"+face_condition+' ORDER BY rank LIMIT 1').fetchone()
                if row is not None:
                    key,faces=row
                    self.db.execute("UPDATE anchors SET state='cpu_preparing' WHERE source_key=?",(key,));self.db.commit()
                    return {'job_kind':'prepare','anchor_source_key':key,'source_face_count':faces,
                        'catalog_path':str(self.catalog.path.resolve()),'timeout_seconds':self.args.prepare_timeout,
                        'cpu_fallback':True,'_active_cpu_fallbacks_at_dispatch':fallbacks+1,
                        '_active_cpu_preparation_workers_at_dispatch':cpu_preparing+1}
        row=self.db.execute("SELECT j.cell_id,j.source_key,j.slot,j.category,a.rank,a.face_count,j.round FROM jobs j JOIN anchors a USING(source_key) WHERE j.state='pending'"+face_condition+' ORDER BY a.rank,j.slot LIMIT 1').fetchone()
        if row:
            cell,key,slot,category,rank,faces,proposal_round=row
            self.db.execute("UPDATE jobs SET state='running' WHERE cell_id=?",(cell,));self.db.commit()
            sample=rank*2+slot
            return {'job_kind':'generate','mode':self.args.mode,'interaction':category,'sample_index':sample,
                'anchor_slot':slot,'anchor_source_key':key,'source_face_count':faces,'cell_id':cell,
                'catalog_path':str(self.catalog.path.resolve()),'placement_policy':'regions-v4',
                'optimize_proposals':self.args.mode=='object-only','object_size':.4,'size_jitter':.1,'max_size_ratio':1.5,
                'balance_db':self.ledger.path,'run_identity_sha':self.identity_sha,'simulation':self.simulation.record(),
                'seed':self.args.seed,'max_attempts':(self.args.probe_attempts if proposal_round%2==0 else self.args.max_attempts-self.args.probe_attempts) if getattr(self.args,'probe_attempts',0) else self.args.max_attempts,
                'candidate_round':proposal_round,'attempt_offset':(proposal_round//2)*self.args.max_attempts+(proposal_round%2)*getattr(self.args,'probe_attempts',0),
                'preview_count':sample+1 if self.args.previews else 0,
                'candidate_count':64,'companion_face_budget':self.args.companion_face_budget,
                'settled_poses':self.args.settled_poses,
                'timeout_seconds':self.args.cell_timeout}
        # Preparation and simulation draw from the same 48-worker allowance.
        while True:
            join=' JOIN ready_sources r USING(source_key)' if self.prepare_limit else ''
            row=self.db.execute("SELECT a.source_key,a.face_count FROM anchors a"+join+" WHERE a.state='pending'"+face_condition+' ORDER BY a.rank LIMIT 1').fetchone()
            if row is None:
                # Generation has priority. Use otherwise idle CPU slots to
                # prepare sources rather than wait for the single GPU.
                limit=getattr(self.args,'cpu_prepare_workers',0)
                preparing=sum(bool(t.get('cpu_fallback') or t.get('cpu_preparation')) for t in active)
                if not limit or preparing>=limit:return None
                row=self.db.execute("SELECT a.source_key,a.face_count FROM anchors a WHERE a.state='pending'"+face_condition+' ORDER BY a.rank LIMIT 1').fetchone()
                if row is None:return None
                key,faces=row
                state=self.catalog.db.execute('SELECT state FROM sources WHERE source_key=?',(key,)).fetchone()[0]
                if state=='failed' and not self.args.retry_preparation:
                    self.db.execute("UPDATE anchors SET state='prepare_failed' WHERE source_key=?",(key,));self.db.commit();continue
                self.db.execute("UPDATE anchors SET state='preparing' WHERE source_key=?",(key,));self.db.commit()
                return {'job_kind':'prepare','anchor_source_key':key,'source_face_count':faces,
                    'catalog_path':str(self.catalog.path.resolve()),'timeout_seconds':self.args.prepare_timeout,
                    'cpu_preparation':True,'_active_cpu_preparation_workers_at_dispatch':preparing+1}
            key,faces=row;state=self.catalog.db.execute('SELECT state FROM sources WHERE source_key=?',(key,)).fetchone()[0]
            if state=='ready':
                self.db.execute("UPDATE anchors SET state='active' WHERE source_key=?",(key,));self.db.commit();self.ensure_jobs(key)
                return self.pick(active)
            if state=='failed' and not self.args.retry_preparation:
                self.db.execute("UPDATE anchors SET state='prepare_failed' WHERE source_key=?",(key,));self.db.commit();continue
            self.db.execute("UPDATE anchors SET state='preparing' WHERE source_key=?",(key,));self.db.commit()
            return {'job_kind':'prepare','anchor_source_key':key,'source_face_count':faces,
                'catalog_path':str(self.catalog.path.resolve()),'timeout_seconds':self.args.prepare_timeout,
                'cpu_preparation':bool(self.gpu_retry_limit),
                '_active_cpu_preparation_workers_at_dispatch':1+sum(bool(t.get('cpu_preparation')) for t in active)}

    def commit(self,task,outcome):
        self.peaks['workers']=max(self.peaks['workers'],task.get('_active_workers_at_dispatch',0))
        heavy=task.get('_active_heavy_workers_at_dispatch',0)
        faces=task.get('_active_heavy_source_faces_at_dispatch',0)
        self.peaks['heavy_workers']=max(self.peaks['heavy_workers'],heavy)
        self.peaks['heavy_source_faces']=max(self.peaks['heavy_source_faces'],faces)
        if self.heavy_face_budget and faces>self.heavy_face_budget:
            self.peaks['heavy_workers_while_over_face_budget']=max(self.peaks['heavy_workers_while_over_face_budget'],heavy)
        key=task['anchor_source_key'];kind=task['job_kind'];seconds=outcome['worker_wall_seconds']
        self.worker_seconds[kind]+=seconds
        if outcome['ok']:self.cpu_seconds[kind]+=outcome['value'].get('worker_cpu_seconds',0.)
        if kind=='prepare':
            if self.prepare_limit or self.gpu_retry_limit:
                self.peaks['preparation_workers']=max(self.peaks['preparation_workers'],task.get('_active_preparation_workers_at_dispatch',0))
                self.peaks['cpu_fallback_workers']=max(self.peaks['cpu_fallback_workers'],task.get('_active_cpu_fallbacks_at_dispatch',0))
                self.peaks['cpu_preparation_workers']=max(self.peaks['cpu_preparation_workers'],task.get('_active_cpu_preparation_workers_at_dispatch',0))
            receipt={'source_key':key,'worker_wall_seconds':seconds,'face_count':task['source_face_count']}
            if task.get('cpu_preparation'):
                receipt['cpu_direct_attempt']={'worker_wall_seconds':seconds,'ok':outcome['ok'],
                    'elapsed_seconds_at_commit':time.monotonic()-self.started}
                if not outcome['ok']:receipt['cpu_direct_attempt']['error']=outcome['error']
            if task.get('gpu_preparation'):
                receipt['gpu_attempt']={'worker_wall_seconds':seconds,'ok':outcome['ok'],
                    'device':task.get('gpu_device') if task.get('gpu_device') is not None else int(os.environ.get('COMOB_CUACD_DEVICE','1')),
                    'elapsed_seconds_at_commit':time.monotonic()-self.started}
                if not outcome['ok']:receipt['gpu_attempt']['error']=outcome['error']
                if task.get('after_cpu_failure'):
                    old=json.loads(self.db.execute('SELECT receipt FROM preparation WHERE source_key=?',(key,)).fetchone()[0])
                    receipt['cpu_direct_attempt']=old['cpu_direct_attempt']
                    receipt['worker_wall_seconds']+=old['cpu_direct_attempt']['worker_wall_seconds']
            if task.get('cpu_fallback'):
                old=json.loads(self.db.execute('SELECT receipt FROM preparation WHERE source_key=?',(key,)).fetchone()[0])
                receipt['gpu_attempt']=old['gpu_attempt']
                receipt['cpu_fallback_attempt']={'worker_wall_seconds':seconds,'ok':outcome['ok'],
                    'elapsed_seconds_at_commit':time.monotonic()-self.started}
                if not outcome['ok']:receipt['cpu_fallback_attempt']['error']=outcome['error']
                receipt['worker_wall_seconds']+=old['gpu_attempt']['worker_wall_seconds']
            if outcome['ok']:
                value=outcome['value'];record=value.pop('record');self.catalog.save_prepared(key,record,value['seconds'])
                if self.prepare_limit:self.db.execute('INSERT OR IGNORE INTO ready_sources VALUES(?)',(key,))
                receipt.update(status='ready',**value,collision_parts=record['interaction_collision']['parts'],
                    collision_method=record['interaction_collision']['method'],
                    collision_cache_key=record['interaction_collision']['cache_key'])
                self.db.execute("UPDATE anchors SET state='active' WHERE source_key=?",(key,));self.db.commit();self.ensure_jobs(key)
            elif task.get('cpu_preparation') and (self.gpu_preparation or self.gpu_retry_limit):
                receipt.update(status='gpu_pending',error=outcome['error'])
                self.db.execute("UPDATE anchors SET state='gpu_pending' WHERE source_key=?",(key,))
            elif task.get('gpu_preparation') and not task.get('after_cpu_failure'):
                receipt.update(status='cpu_pending',error=outcome['error'])
                self.db.execute("UPDATE anchors SET state='cpu_pending' WHERE source_key=?",(key,))
            else:
                self.catalog.save_failure(key,outcome['error'],seconds);receipt.update(status='failed',error=outcome['error'])
                self.db.execute("UPDATE anchors SET state='prepare_failed' WHERE source_key=?",(key,))
            receipt['elapsed_seconds_at_commit']=time.monotonic()-self.started
            self.db.execute('INSERT OR REPLACE INTO preparation VALUES(?,?)',(key,json.dumps(receipt)));self.db.commit()
            atomic_json(self.root/'preparation'/f'{key}.json',receipt)
        else:
            receipt={'cell_id':task['cell_id'],'interaction':task['interaction'],'identity_sha256':self.identity_sha,
                'anchor_source_key':key,'anchor_slot':task['anchor_slot'],'worker_wall_seconds':seconds,
                'cell_timeout':task['timeout_seconds'],'proposal_round':task.get('candidate_round',0),
                'attempt_offset':task.get('attempt_offset',0),'proposal_budget':task['max_attempts']}
            if not outcome['ok']:
                self.ledger.cancel_cell(self.identity_sha,task['cell_id'])
                receipt.update(status='failed',failures={outcome['error'].split(':',1)[0]:1},failure_examples=[outcome['error']],traceback=outcome.get('traceback'))
            else:
                value=outcome['value'];record=value.pop('record',None);preview=value.pop('preview',None);receipt.update(value)
                if record is not None:
                    validate_scene(record,self.args.mode,self.simulation)
                    path=Path('scenes')/f"{task['cell_id']}.json";atomic_json(self.root/path,record)
                    receipt.update(scene=str(path),scene_sha256=file_sha(self.root/path),accepted_scene_id=record['scene_id'],
                        real_object_item_ids=[o['item_id'] for o in record['objects'] if o['kind']=='real_object'],
                        real_object_surface_ids=[o['surface_id'] for o in record['objects'] if o['kind']=='real_object'])
                    if preview is not None:
                        path=Path('previews')/f"{task['cell_id']}.glb";atomic_bytes(self.root/path,preview)
                        receipt.update(preview=str(path),preview_sha256=file_sha(self.root/path))
            atomic_json(self.root/'cells'/f"{task['cell_id']}.json",receipt)
            if receipt['status']=='accepted':self.ledger.publish(receipt['usage_token'],receipt['accepted_scene_id'])
            self.db.execute('UPDATE jobs SET state=?,receipt=? WHERE cell_id=?',(receipt['status'],json.dumps(receipt),task['cell_id']));self.db.commit()
            self.finished[receipt['status']]+=1;self.ensure_jobs(key)
        if time.monotonic()-self.last_report>=5:self.report()

    def report(self,terminal=False):
        anchors=dict(self.db.execute('SELECT state,count(*) FROM anchors GROUP BY state'))
        jobs=dict(self.db.execute('SELECT state,count(*) FROM jobs GROUP BY state'))
        categories={category:dict(self.db.execute('SELECT state,count(*) FROM jobs WHERE category=? GROUP BY state',(category,))) for category in INTERACTIONS}
        summary={'schema':'comob-anchored-run-summary-v1','mode':self.args.mode,'terminal':terminal,
            'requested_sources':sum(anchors.values()),'target_per_source':2,'target_scenes':2*sum(anchors.values()),
            'accepted':jobs.get('accepted',0),'job_states':jobs,'anchor_states':anchors,'per_interaction':categories,
            'preview_target':self.args.target_accepted,'preview_target_reached':bool(self.args.target_accepted and jobs.get('accepted',0)>=self.args.target_accepted),
            'invocation_elapsed_seconds':time.monotonic()-self.started,'invocation_worker_seconds':dict(self.worker_seconds),
            'invocation_cpu_seconds':dict(self.cpu_seconds),'worker_budget':self.args.workers,'observed_peaks':self.peaks,
            'scope_complete':not any(anchors.get(s,0) for s in ('pending','preparing','cpu_pending','cpu_preparing','gpu_pending','gpu_retrying','active')),
            'all_sources_have_two':anchors.get('complete',0)==sum(anchors.values())}
        atomic_json(self.root/'summary.json',summary);self.last_report=time.monotonic()
        print({k:v for k,v in summary.items() if k not in ('per_interaction',)},flush=True);return summary


def execute(args):
    if getattr(args,'max_collision_parts',None) is not None:
        if args.max_collision_parts<1:raise ValueError('Collision part limit must be positive')
        os.environ['COMOB_MAX_COLLISION_PARTS']=str(args.max_collision_parts)
    if getattr(args,'collision_envelope',None) is not None:
        os.environ['COMOB_COLLISION_ENVELOPE']=args.collision_envelope
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    if not 1<=args.workers<=48:raise ValueError('Worker budget must be at most 48')
    if not 1<=getattr(args,'heavy_workers',4)<=48:raise ValueError('Heavy worker limit must be 1..48; total workers still bounds it')
    if getattr(args,'heavy_face_budget',0)<0:raise ValueError('Heavy face budget must be nonnegative')
    if not 0<=getattr(args,'prepare_workers',0)<=args.workers:raise ValueError('Preparation limit must fit the combined worker budget')
    if not 0<=getattr(args,'gpu_fallback_workers',0)<args.workers:raise ValueError('GPU fallback workers must leave at least one CPU worker')
    gpu_devices=parse_devices(getattr(args,'gpu_devices',None))
    if gpu_devices and not 0<getattr(args,'gpu_fallback_workers',0)<=len(gpu_devices):
        raise ValueError('Explicit GPU routing permits at most one fallback worker per selected device')
    if getattr(args,'gpu_fallback_workers',0) and (getattr(args,'prepare_workers',0) or os.environ.get('COMOB_COLLISION_BACKEND','coacd')!='coacd'):
        raise ValueError('GPU fallback requires CPU-first preparation without --prepare-workers')
    if not 0<=getattr(args,'cpu_prepare_workers',0)<=args.workers:raise ValueError('CPU preparation limit must fit the combined worker budget')
    if getattr(args,'cpu_prepare_workers',0) and not getattr(args,'prepare_workers',0):raise ValueError('CPU backfill requires explicit bounded primary preparation')
    if getattr(args,'cpu_fallback_workers',4)<1:raise ValueError('CPU fallback limit must be positive; the shared worker pool enforces the total limit')
    if os.environ.get('COMOB_COLLISION_BACKEND')=='cuacd' and not getattr(args,'prepare_workers',0):
        raise ValueError('GPU preparation requires an explicit --prepare-workers limit')
    if args.companion_face_budget<0:raise ValueError('Companion face budget must be nonnegative')
    if not 0<=getattr(args,'probe_attempts',0)<args.max_attempts:raise ValueError('Probe attempts must be nonnegative and below the total attempt budget')
    if getattr(args,'recovery_passes',0)<0 or (getattr(args,'recovery_passes',0) and not getattr(args,'probe_attempts',0)):
        raise ValueError('Recovery passes must be nonnegative and require --probe-attempts')
    os.environ.setdefault('COMOB_COLLISION_CACHE_ROOT',str(Path(args.catalog).resolve().parent/'collision-cache'))
    catalog=Catalog(args.catalog);simulation=Simulation(args.sim_seconds,args.timestep,args.quiet_seconds)
    if args.source_plan:keys=read_json(args.source_plan)['source_keys']
    elif args.all:keys=[r[0] for r in catalog.db.execute('SELECT source_key FROM sources ORDER BY rank')]
    else:keys=catalog.stratified(args.count,args.seed)
    metadata=dict(catalog.db.execute('SELECT key,value FROM metadata'))
    identity={'schema':'comob-anchored-run-identity-v1','mode':args.mode,'placement_policy':'regions-v4',
        'algorithm':algorithm_identity(),'catalog':str(catalog.path.resolve()),'selection_identity':metadata['selection_identity'],
        'source_pools':json.loads(metadata['source_pools']),'source_plan_sha256':digest(keys),'sources':len(keys),
        'simulation':simulation.record(),'seed':args.seed,'max_attempts':args.max_attempts,'runtime':runtime_versions(),
        'object_size':.4,'size_jitter':.1,'max_size_ratio':1.5,'containment_max_objects':2,
        'previews':args.previews,'target_per_source':2,'target_accepted':args.target_accepted,
        'distinct_categories':getattr(args,'distinct_categories',False),
        'category_order':getattr(args,'category_order','uniform'),
        'category_weights':category_weights(getattr(args,'category_order','uniform')),
        'companion_face_budget':args.companion_face_budget,
        'probe_attempts':getattr(args,'probe_attempts',0),
        'recovery_passes':getattr(args,'recovery_passes',0),
        'collision_backend':os.environ.get('COMOB_COLLISION_BACKEND','coacd'),
        'collision_envelope':os.environ.get('COMOB_COLLISION_ENVELOPE','aabb'),
        'max_collision_parts':int(os.environ.get('COMOB_MAX_COLLISION_PARTS','1024')),
        'heavy_workers':getattr(args,'heavy_workers',4),
        'heavy_face_budget':getattr(args,'heavy_face_budget',0),
        'prepare_workers':getattr(args,'prepare_workers',0),
        'gpu_fallback_workers':getattr(args,'gpu_fallback_workers',0),
        'gpu_devices':list(gpu_devices),
        'cpu_fallback_workers':getattr(args,'cpu_fallback_workers',4),
        'cpu_prepare_workers':getattr(args,'cpu_prepare_workers',0),
        'sequential_slots':getattr(args,'sequential_slots',False),
        'settled_poses':args.settled_poses,
        'collision_cache_root':os.environ['COMOB_COLLISION_CACHE_ROOT']}
    with exclusive_lock(root):
        bind_identity(root,identity);atomic_json(root/'source-plan.json',{'source_keys':keys})
        atomic_json(root/'run-operational.json',{'workers':args.workers,'cell_timeout':args.cell_timeout,'prepare_timeout':args.prepare_timeout})
        coordinator=Coordinator(args,root,catalog,identity,simulation);coordinator.initialize(keys);coordinator.report()
        try:
            for task,outcome in scheduled_map(dispatch,coordinator.pick,workers=args.workers):coordinator.commit(task,outcome)
        except KeyboardInterrupt:
            coordinator.report();raise
        summary=coordinator.report(terminal=True)
        atomic_json(root/'appearance-balance.json',coordinator.ledger.summary())
        coordinator.db.close()
    catalog.close();return summary
