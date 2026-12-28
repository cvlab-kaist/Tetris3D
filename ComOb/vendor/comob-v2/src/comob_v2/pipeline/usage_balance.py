"""Transactional appearances with indexed, incremental counters.

The append-only attempt/member history is retained for audits. Selection reads
only the counters it asks for, so its cost does not grow with failed history.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3


class Counts:
    def __init__(self, rows=()):
        self.total=Counter();self.role=Counter();self.regions=Counter();self.attempts=Counter();self.pairs=Counter()
        by_token={}
        for token,state,mode,category,surface,role,region in rows:
            self.attempts[(surface,category,role)]+=1
            if state not in ('reserved','accepted'):continue
            self.total[surface]+=1;self.role[(surface,category,role)]+=1
            if region:self.regions[(surface,region)]+=1
            by_token.setdefault(token,[]).append(surface)
        for surfaces in by_token.values():
            for i,a in enumerate(surfaces):
                for b in surfaces[i+1:]:self.pairs[tuple(sorted((a,b)))]+=1

    def score(self, surface, category, role, partners=()):
        return (self.total[surface],self.role[(surface,category,role)],
                sum(self.pairs[tuple(sorted((surface,p)))] for p in partners),
                self.attempts[(surface,category,role)])


class _IndexedCounter(dict):
    def __init__(self, db, query):
        super().__init__();self.db=db;self.query=query

    def __missing__(self, key):
        row=self.db.execute(self.query,key if isinstance(key,tuple) else (key,)).fetchone()
        value=0 if row is None else int(row[0]);self[key]=value
        return value


class Ledger:
    def __init__(self,path):
        self.path=str(path);Path(path).parent.mkdir(parents=True,exist_ok=True)
        with self.connection() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''CREATE TABLE IF NOT EXISTS attempts(
              token TEXT PRIMARY KEY,run_id TEXT,cell_id TEXT,attempt INTEGER,mode TEXT,category TEXT,
              state TEXT,scene_id TEXT,reason TEXT,selection TEXT);
              CREATE TABLE IF NOT EXISTS members(token TEXT,surface TEXT,role TEXT,region TEXT,
                PRIMARY KEY(token,surface));
              CREATE INDEX IF NOT EXISTS run_cells ON attempts(run_id,cell_id);
              CREATE INDEX IF NOT EXISTS state_index ON attempts(state);
              CREATE TABLE IF NOT EXISTS ledger_meta(key TEXT PRIMARY KEY,value TEXT);''')
            db.execute('BEGIN IMMEDIATE')
            if not db.execute("SELECT 1 FROM ledger_meta WHERE key='incremental_counters_v1'").fetchone():
                self._initialize_counters(db)

    @contextmanager
    def connection(self):
        db=sqlite3.connect(self.path,timeout=60)
        try:
            db.execute('PRAGMA busy_timeout=60000')
            yield db
            db.commit()
        except BaseException:
            db.rollback();raise
        finally:db.close()

    @staticmethod
    def _initialize_counters(db):
        for statement in (
            'CREATE TABLE usage_total(surface TEXT PRIMARY KEY,active INTEGER NOT NULL CHECK(active>=0),published INTEGER NOT NULL CHECK(published>=0),attempted INTEGER NOT NULL CHECK(attempted>=0))',
            'CREATE TABLE usage_role(surface TEXT,category TEXT,role TEXT,active INTEGER NOT NULL CHECK(active>=0),attempted INTEGER NOT NULL CHECK(attempted>=0),PRIMARY KEY(surface,category,role))',
            'CREATE TABLE usage_region(surface TEXT,region TEXT,active INTEGER NOT NULL CHECK(active>=0),PRIMARY KEY(surface,region))',
            'CREATE TABLE usage_pair(left_surface TEXT,right_surface TEXT,active INTEGER NOT NULL CHECK(active>=0),PRIMARY KEY(left_surface,right_surface))',
        ):db.execute(statement)
        # One-time migration of the original ledger, under the same write lock.
        db.execute("INSERT INTO usage_total SELECT m.surface,sum(a.state IN ('reserved','accepted')),sum(a.state='accepted'),count(*) FROM members m JOIN attempts a USING(token) GROUP BY m.surface")
        db.execute("INSERT INTO usage_role SELECT m.surface,a.category,m.role,sum(a.state IN ('reserved','accepted')),count(*) FROM members m JOIN attempts a USING(token) GROUP BY m.surface,a.category,m.role")
        db.execute("INSERT INTO usage_region SELECT m.surface,m.region,sum(a.state IN ('reserved','accepted')) FROM members m JOIN attempts a USING(token) WHERE m.region<>'' GROUP BY m.surface,m.region")
        db.execute("INSERT INTO usage_pair SELECT x.surface,y.surface,count(*) FROM members x JOIN members y ON x.token=y.token AND x.surface<y.surface JOIN attempts a ON a.token=x.token WHERE a.state IN ('reserved','accepted') GROUP BY x.surface,y.surface")
        db.execute("INSERT INTO ledger_meta VALUES('incremental_counters_v1','1')")

    @staticmethod
    def counts(db):
        result=Counts()
        result.total=_IndexedCounter(db,'SELECT active FROM usage_total WHERE surface=?')
        result.role=_IndexedCounter(db,'SELECT active FROM usage_role WHERE surface=? AND category=? AND role=?')
        result.attempts=_IndexedCounter(db,'SELECT attempted FROM usage_role WHERE surface=? AND category=? AND role=?')
        result.regions=_IndexedCounter(db,'SELECT active FROM usage_region WHERE surface=? AND region=?')
        result.pairs=_IndexedCounter(db,'SELECT active FROM usage_pair WHERE left_surface=? AND right_surface=?')
        return result

    @staticmethod
    def _adjust(db, token, *, active=0, published=0, attempted=0):
        category=db.execute('SELECT category FROM attempts WHERE token=?',(token,)).fetchone()[0]
        members=db.execute('SELECT surface,role,region FROM members WHERE token=? ORDER BY surface',(token,)).fetchall()
        for surface,role,region in members:
            db.execute('INSERT OR IGNORE INTO usage_total VALUES(?,0,0,0)',(surface,))
            db.execute('UPDATE usage_total SET active=active+?,published=published+?,attempted=attempted+? WHERE surface=?',(active,published,attempted,surface))
            db.execute('INSERT OR IGNORE INTO usage_role VALUES(?,?,?,0,0)',(surface,category,role))
            db.execute('UPDATE usage_role SET active=active+?,attempted=attempted+? WHERE surface=? AND category=? AND role=?',(active,attempted,surface,category,role))
            if region and active:
                db.execute('INSERT OR IGNORE INTO usage_region VALUES(?,?,0)',(surface,region))
                db.execute('UPDATE usage_region SET active=active+? WHERE surface=? AND region=?',(active,surface,region))
        if not active:return
        for i,(a,_,_) in enumerate(members):
            for b,_,_ in members[i+1:]:
                db.execute('INSERT OR IGNORE INTO usage_pair VALUES(?,?,0)',(a,b))
                db.execute('UPDATE usage_pair SET active=active+? WHERE left_surface=? AND right_surface=?',(active,a,b))
                db.execute('DELETE FROM usage_pair WHERE left_surface=? AND right_surface=? AND active=0',(a,b))

    @classmethod
    def _transition(cls,db,token,state,*,scene_id=None,reason=None):
        row=db.execute('SELECT state,scene_id FROM attempts WHERE token=?',(token,)).fetchone()
        if row is None:raise ValueError('Missing appearance reservation')
        old=row[0]
        if old=='withdrawn' and state=='accepted':raise ValueError('Cannot republish a withdrawn scene')
        active=int(state in ('reserved','accepted'))-int(old in ('reserved','accepted'))
        published=int(state=='accepted')-int(old=='accepted')
        if active or published:cls._adjust(db,token,active=active,published=published)
        db.execute('UPDATE attempts SET state=?,scene_id=coalesce(?,scene_id),reason=? WHERE token=?',(state,scene_id,reason,token))

    def reserve(self,run_id,cell_id,attempt,mode,category,picker):
        token=hashlib.sha256(json.dumps([run_id,cell_id,attempt]).encode()).hexdigest()
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            previous=db.execute('SELECT state FROM attempts WHERE token=?',(token,)).fetchone()
            if previous:
                if previous[0] in ('accepted','withdrawn'):raise ValueError('Cannot reserve a published attempt again')
                self._adjust(db,token,active=-int(previous[0]=='reserved'),attempted=-1)
                db.execute('DELETE FROM members WHERE token=?',(token,))
            counts=self.counts(db);selected=picker(counts)
            evidence=[];members=[]
            for row,role,scale in selected:
                witness=(row.record['stack_provider']['witnesses'][0] if role=='provider' else
                         row.record['can_contain']['witnesses'][0] if role=='container' else {})
                region=witness.get('physical_group_id',witness.get('region_id',''))
                members.append((token,row.surface_id,role,region))
                evidence.append({'surface_id':row.surface_id,'item_id':row.item_id,'role':role,
                    'scale_bin':scale,'region_id':region,'accepted_plus_reserved_before':counts.total[row.surface_id],
                    'role_accepted_plus_reserved_before':counts.role[(row.surface_id,category,role)]})
            db.execute('INSERT OR REPLACE INTO attempts VALUES(?,?,?,?,?,?,?,NULL,NULL,?)',
                (token,run_id,cell_id,attempt,mode,category,'reserved',json.dumps(evidence)))
            db.executemany('INSERT INTO members VALUES(?,?,?,?)',members)
            self._adjust(db,token,active=1,attempted=1)
        return selected,token,evidence

    def reject(self,token,reason):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT state FROM attempts WHERE token=?',(token,)).fetchone()
            if row and row[0]=='reserved':self._transition(db,token,'rejected',reason=reason)

    def cancel_cell(self,run_id,cell_id,reason='worker_timeout_or_exit'):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            tokens=db.execute("SELECT token FROM attempts WHERE run_id=? AND cell_id=? AND state='reserved'",(run_id,cell_id)).fetchall()
            for token, in tokens:self._transition(db,token,'cancelled',reason=reason)

    def publish(self,token,scene_id):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT state,scene_id FROM attempts WHERE token=?',(token,)).fetchone()
            if row is None:raise ValueError('Missing appearance reservation')
            if row[0]=='accepted' and row[1] not in (None,scene_id):raise ValueError('Appearance already belongs to another scene')
            if row[0] not in ('reserved','accepted'):raise ValueError('Only a live reservation can be published')
            self._transition(db,token,'accepted',scene_id=scene_id)

    def withdraw(self,token,reason):
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            self._transition(db,token,'withdrawn',reason=reason)

    def reconcile(self,run_id,receipts):
        """Resume receipts commit appearances, while unpublished reservations clear."""
        with self.connection() as db:
            db.execute('BEGIN IMMEDIATE')
            tokens=db.execute("SELECT token FROM attempts WHERE run_id=? AND state='reserved'",(run_id,)).fetchall()
            for token, in tokens:self._transition(db,token,'cancelled',reason='resume_reconciliation')
            for receipt in receipts:
                if receipt.get('status')=='accepted' and receipt.get('usage_token'):
                    row=db.execute('SELECT state FROM attempts WHERE token=?',(receipt['usage_token'],)).fetchone()
                    if row is None:raise ValueError('Receipt has no appearance reservation')
                    if row[0]!='withdrawn':
                        self._transition(db,receipt['usage_token'],'accepted',scene_id=receipt.get('accepted_scene_id'))

    def summary(self, surfaces=()):
        with self.connection() as db:
            active=dict(db.execute('SELECT state,count(*) FROM attempts GROUP BY state'))
            counts=Counter(dict(db.execute('SELECT surface,published FROM usage_total WHERE published>0')))
            attempted=dict(db.execute('SELECT surface,attempted FROM usage_total WHERE attempted>0'))
        universe=set(surfaces)|set(counts)
        return {'states':active,'appearance_counts':dict(counts),'attempt_counts':attempted,
            'unique_appearing':len(counts),'appearances':sum(counts.values()),'eligible_surfaces':len(universe),
            'zero_appearance':sum(counts[s]==0 for s in universe),
            'maximum_appearance':max(counts.values(),default=0),
            'histogram':dict(sorted(Counter(counts[s] for s in universe).items())),
            'definition':'Published real-object appearances; surface aliases are counted together. Failures do not consume appearance quota.'}
