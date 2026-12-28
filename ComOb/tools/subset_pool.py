#!/usr/bin/env python3
"""Select a bounded validation subset, retaining original prepared/tagged rows."""
import argparse
import hashlib
import json
import math
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--per-role',type=int,default=4);p.add_argument('--max-faces',type=int,default=6000)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Use a new subset output')
    if args.per_role<1 or args.max_faces<1:raise ValueError('Limits must be positive')
    buckets={'can_contain':[],'stack_provider':[],'stable_standing':[],'general_object':[]};digest=hashlib.sha256()
    tagged={}
    with (args.pool/'tagged-inventory.jsonl').open('rb') as f:
        for raw in f:
            digest.update(raw);row=json.loads(raw)
            faces=row['general_record']['decoded_face_count']
            if faces>args.max_faces or not Path(row['source']['mesh']).is_file():continue
            for role in buckets:
                if not row[role].get('eligible',False):continue
                # Stack base providers must match an actually settled stable pose.
                # The role tag alone does not establish this additional condition.
                if role=='stack_provider':
                    stable=row['stable_standing']['witnesses'];providers=row[role]['witnesses']
                    dots=[abs(sum(a*b for a,b in zip(s['final_quaternion_wxyz'],p['orientation_quaternion_wxyz'])))
                          for s in stable for p in providers]
                    if not dots or 2*math.degrees(math.acos(min(1,max(dots))))>5:continue
                buckets[role].append((faces,row['item_id'],raw))
                buckets[role].sort(key=lambda x:(x[0],x[1]));del buckets[role][args.per_role:]
    parent_tag=json.loads((args.pool/'tag-summary.json').read_text())
    if digest.hexdigest()!=parent_tag['inventory_sha256']:raise ValueError('Parent tagged inventory changed')
    for rows in buckets.values():
        for _,key,raw in rows:tagged[key]=raw
    if not tagged:raise ValueError('No eligible source assets')
    prepared={};original_hash=hashlib.sha256()
    with (args.pool/'inventory.jsonl').open('rb') as f:
        for raw in f:
            original_hash.update(raw);row=json.loads(raw)
            if row['item_id'] in tagged:prepared[row['item_id']]=raw
    if original_hash.hexdigest()!=parent_tag['input_inventory_sha256']:raise ValueError('Parent prepare/tag identity mismatch')
    if set(prepared)!=set(tagged):raise ValueError('Missing prepared source rows')
    args.output.mkdir(parents=True);(args.output/'.lock').touch()
    summaries={}
    for stage,rows,name in [('prepare',prepared,'inventory.jsonl'),('tag',tagged,'tagged-inventory.jsonl')]:
        raw=b''.join(rows[k] for k in sorted(rows));(args.output/name).write_bytes(raw)
        summary=dict(schema='comob-qualified-pool-subset-v1',stage=stage,terminal=True,complete=True,
            requested=len(rows),accepted=len(rows),failed=0,inventory_sha256=hashlib.sha256(raw).hexdigest(),
            provenance='Exact unchanged rows selected from the verified parent pool',parent_pool=str(args.pool.resolve()))
        if stage=='tag':summary['input_inventory_sha256']=summaries['prepare']['inventory_sha256']
        summaries[stage]=summary;(args.output/(stage+'-summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'subset.json').write_text(json.dumps(dict(parent_inventory_sha256=original_hash.hexdigest(),
        parent_tagged_inventory_sha256=digest.hexdigest(),item_ids=sorted(tagged),
        roles={k:len(v) for k,v in buckets.items()},source_rows_modified=False),indent=2)+'\n')
    print(json.dumps(dict(objects=len(tagged),roles={k:len(v) for k,v in buckets.items()})))

if __name__=='__main__':main()
