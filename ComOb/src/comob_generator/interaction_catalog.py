"""Frozen, indexed source records for bounded-memory interaction generation."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import zlib

from .common import atomic_json, digest, read_json, read_jsonl


class Catalog:
    def __init__(self,path,*,readonly=False):
        self.path=Path(path)
        self.db=sqlite3.connect(f'file:{self.path}?mode=ro',uri=True,timeout=60) if readonly else sqlite3.connect(self.path,timeout=60)
        self.db.execute('PRAGMA busy_timeout=60000')
        if not readonly:
            self.db.execute('CREATE TABLE IF NOT EXISTS companions(surface_id TEXT,role TEXT,source_key TEXT,rank TEXT,PRIMARY KEY(surface_id,role))')
            self.db.execute('CREATE INDEX IF NOT EXISTS companion_candidates ON companions(role,rank)')
            if not self.db.execute("SELECT 1 FROM metadata WHERE key='companion_index_v2'").fetchone():
                self.db.execute('DELETE FROM companions')
                for role,field in self._role_fields().items():
                    rows=self.db.execute(f"SELECT surface_id,min(source_key) FROM sources WHERE state='ready' AND {field}=1 GROUP BY surface_id").fetchall()
                    self.db.executemany('INSERT INTO companions VALUES(?,?,?,?)',
                        ((surface,role,key,digest([20261201,surface])) for surface,key in rows))
                self.db.execute("INSERT INTO metadata VALUES('companion_index_v2','true')")
            self.db.commit()

    def close(self):self.db.close()

    def record(self,source_key,*,prepared=True):
        field='prepared_record' if prepared else 'source_record'
        row=self.db.execute(f'SELECT {field} FROM sources WHERE source_key=?',(source_key,)).fetchone()
        if row is None or row[0] is None:raise ValueError(f'Source is not prepared: {source_key}')
        return json.loads(zlib.decompress(row[0]))

    def candidates(self,kind,seed,count=64,*,dataset=None,ready=True,max_faces=None):
        field=self._role_fields()[kind]
        if ready:
            pivot=digest([seed,'catalog-rank']);args=[kind]
            condition=f"c.role=? AND s.state='ready' AND s.{field}=1"
            if dataset:condition+=' AND s.dataset=?';args.append(dataset)
            if max_faces:condition+=' AND s.face_count<=?';args.append(max_faces)
            rows=self.db.execute(f'SELECT c.source_key FROM companions c JOIN sources s ON s.source_key=c.source_key WHERE {condition} AND c.rank>=? ORDER BY c.rank LIMIT ?',(*args,pivot,count)).fetchall()
            if len(rows)<count:
                rows+=self.db.execute(f'SELECT c.source_key FROM companions c JOIN sources s ON s.source_key=c.source_key WHERE {condition} AND c.rank<? ORDER BY c.rank LIMIT ?',(*args,pivot,count-len(rows))).fetchall()
            return [r[0] for r in rows]
        conditions=[f'{field}=1'];args=[]
        if ready:conditions.append("state='ready'")
        if dataset:conditions.append('dataset=?');args.append(dataset)
        if max_faces:conditions.append('face_count<=?');args.append(max_faces)
        pivot=digest([seed,'catalog-rank'])
        where=' AND '.join(conditions)
        rows=self.db.execute(f'SELECT source_key FROM sources WHERE {where} AND rank>=? ORDER BY rank LIMIT ?',(*args,pivot,count)).fetchall()
        if len(rows)<count:
            rows+=self.db.execute(f'SELECT source_key FROM sources WHERE {where} AND rank<? ORDER BY rank LIMIT ?',(*args,pivot,count-len(rows))).fetchall()
        return [r[0] for r in rows]

    def stratified(self,count,seed=20261201,*,ready=False):
        """Round-robin datasets and face-count bands; no high-poly cutoff."""
        where="WHERE state='ready'" if ready else ''
        groups=self.db.execute(f'SELECT dataset,face_band,count(*) FROM sources {where} GROUP BY dataset,face_band ORDER BY dataset,face_band').fetchall()
        buckets={}
        for dataset,band,n in groups:
            condition=" AND state='ready'" if ready else ''
            # The stored rank is already a deterministic independent hash.
            buckets[(dataset,band)]=[r[0] for r in self.db.execute(f'SELECT source_key FROM sources WHERE dataset=? AND face_band=? {condition} ORDER BY rank LIMIT ?',(dataset,band,count))]
        datasets=sorted({g[0] for g in groups});selected=[];rounds=Counter()
        while buckets and len(selected)<count:
            for ds in datasets:
                groups=sorted((key for key in buckets if key[0]==ds),key=lambda key:digest([seed,key,'complexity-band-order']))
                if not groups:continue
                key=groups[rounds[ds]%len(groups)];rounds[ds]+=1
                selected.append(buckets[key].pop(0))
                if not buckets[key]:del buckets[key]
                if len(selected)>=count:break
        return selected

    @staticmethod
    def _role_fields():
        return {'general':'general','provider':'provider','container':'container','reference':'stable'}

    def _refresh_companion(self,surface):
        # Remove revoked/failed mappings and select another ready alias of the
        # same geometry when available. Primary source quotas are unaffected.
        self.db.execute('DELETE FROM companions WHERE surface_id=?',(surface,))
        for role,field in self._role_fields().items():
            row=self.db.execute(f"SELECT min(source_key) FROM sources WHERE surface_id=? AND state='ready' AND {field}=1",(surface,)).fetchone()
            if row[0] is not None:
                self.db.execute('INSERT INTO companions VALUES(?,?,?,?)',(surface,role,row[0],digest([20261201,surface])))

    def save_prepared(self,source_key,record,seconds):
        from comob_v2.pipeline.composition import InventoryRow, _role_eligible
        row=InventoryRow(record['item_id'],record['asset_id'],record['general_object']['surface_equivalence_id'],record)
        raw=zlib.compress(json.dumps(record,separators=(',',':')).encode(),1)
        self.db.execute("UPDATE sources SET state='ready',prepared_record=?,prepare_seconds=?,provider=?,container=?,stable=?,error=NULL WHERE source_key=?",
            (raw,seconds,int(record['stack_provider']['eligible']),int(_role_eligible(row,'container')),int(_role_eligible(row,'reference')),source_key))
        self._refresh_companion(row.surface_id)
        self.db.commit()

    def save_failure(self,source_key,error,seconds):
        self.db.execute("UPDATE sources SET state='failed',error=?,prepare_seconds=? WHERE source_key=?",(error,seconds,source_key))
        row=self.db.execute('SELECT surface_id FROM sources WHERE source_key=?',(source_key,)).fetchone()
        if row is not None:self._refresh_companion(row[0])
        self.db.commit()

    def summary(self):
        return {'states':dict(self.db.execute('SELECT state,count(*) FROM sources GROUP BY state')),
            'datasets':dict(self.db.execute('SELECT dataset,count(*) FROM sources GROUP BY dataset')),
            'ready_roles':{name:self.db.execute(f"SELECT count(*) FROM sources WHERE state='ready' AND {name}=1").fetchone()[0]
                for name in ('general','provider','container','stable')}}


def build_catalog(current,output,*,reuse_pilot=None):
    current=Path(current);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    manifest=read_json(current);identity=manifest['selection_identity']
    if output.exists():
        catalog=Catalog(output)
        old=dict(catalog.db.execute('SELECT key,value FROM metadata'))
        if old.get('selection_identity')!=identity or old.get('complete')!='true':
            catalog.close();raise ValueError('Catalog identity mismatch or incomplete build; use another path')
        result=catalog.summary();catalog.close();return result
    temporary=output.with_suffix('.building.sqlite3')
    if temporary.exists():raise ValueError(f'Unfinished catalog build: {temporary}')
    db=sqlite3.connect(temporary)
    db.executescript('''PRAGMA journal_mode=WAL;
      CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
      CREATE TABLE sources(source_key TEXT PRIMARY KEY,item_id TEXT,dataset TEXT,object_id TEXT,surface_id TEXT,
        face_count INTEGER,face_band INTEGER,rank TEXT,general INTEGER,provider INTEGER,container INTEGER,stable INTEGER,
        state TEXT,source_record BLOB,prepared_record BLOB,prepare_seconds REAL,error TEXT,
        UNIQUE(dataset,object_id));
      CREATE INDEX source_sample ON sources(dataset,face_band,rank);
      CREATE INDEX source_geometry ON sources(surface_id);
      CREATE INDEX general_candidates ON sources(state,general,rank);
      CREATE INDEX provider_candidates ON sources(state,provider,rank);
      CREATE INDEX container_candidates ON sources(state,container,rank);
      CREATE INDEX stable_candidates ON sources(state,stable,rank);''')
    db.execute('INSERT INTO metadata VALUES(?,?)',('selection_identity',identity))
    count=0;bindings=[];started=time.perf_counter()
    for export in manifest['exports']:
        inventory=(Path(export['pool'])/'tagged-inventory.jsonl').resolve()
        sha=hashlib.sha256();dataset_count=0
        with inventory.open('rb') as stream:
            for raw in stream:
                sha.update(raw)
                if not raw.strip():continue
                r=json.loads(raw);faces=int(r['general_record']['retained_face_count']);source=r['source']
                r['region_selection_identity']=identity
                packed=zlib.compress(json.dumps(r,separators=(',',':')).encode(),1)
                source_key=digest([source['dataset'],str(source['object_id'])])
                db.execute('INSERT INTO sources VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (source_key,r['item_id'],source['dataset'],str(source['object_id']),r['general_object']['surface_equivalence_id'],
                     faces,max(0,faces.bit_length()-1),digest([20261201,source_key]),1,
                     int(r['stack_provider']['eligible']),int(r['can_contain']['eligible']),int(r['stable_standing']['eligible']),
                     'pending',packed,None,None,None))
                count+=1;dataset_count+=1
                if count%2000==0:db.commit()
        assert dataset_count==export['count'],(inventory,dataset_count,export['count'])
        bindings.append({'path':str(inventory),'sha256':sha.hexdigest(),'count':dataset_count})
        db.commit();print({'catalog_dataset':export['dataset'],'objects':dataset_count,'elapsed_seconds':time.perf_counter()-started},flush=True)
    db.executemany('INSERT INTO metadata VALUES(?,?)', [('source_pools',json.dumps(bindings)),('complete','true')]);db.commit()
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close();temporary.rename(output)
    catalog=Catalog(output);reused=0
    if reuse_pilot:
        for path in sorted(Path(reuse_pilot).glob('*/pool/tagged-inventory.jsonl')):
            for record in read_jsonl(path):
                if record.get('region_selection_identity')!=identity:continue
                source_key=digest([record['source']['dataset'],str(record['source']['object_id'])])
                if catalog.db.execute('SELECT 1 FROM sources WHERE source_key=?',(source_key,)).fetchone():
                    catalog.save_prepared(source_key,record,0.);reused+=1
    result={**catalog.summary(),'objects':count,'reused':reused,'selection_identity':identity,
        'elapsed_seconds':time.perf_counter()-started,'source_pools':bindings,'source_face_limit':None}
    atomic_json(output.with_suffix('.json'),result);catalog.close();return result
