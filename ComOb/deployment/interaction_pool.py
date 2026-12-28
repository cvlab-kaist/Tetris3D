"""Freeze a private, collision-ready snapshot without changing input pools."""
import gzip
import json
from pathlib import Path
import time
import numpy as np
from comob_generator.common import atomic_json, atomic_jsonl, digest, exclusive_lock, file_sha
from comob_generator.generate import CachedMaterializer, inventory_rows, load_pools
from comob_generator.region_support import sample_arrays
from comob_generator.workers import bounded_map

def prepare_one(record, *, strict_cavity=False):
    asset = CachedMaterializer(physics=True,strict_cavity=strict_cavity).get(inventory_rows([record])[0])
    record = dict(record)
    from comob_v2.pipeline.collision_compile import validate as validate_collision
    record['interaction_collision'] = {**asset.collision_metadata,'compile_validation':validate_collision(asset)}
    if not strict_cavity and record['can_contain']['eligible']:
        valid={v['region_id'] for v in asset.collision_metadata.get('cavity_validations',[]) if v['valid']}
        witnesses=[w for w in record['can_contain']['witnesses'] if w.get('region_id',w['candidate_id']) in valid]
        record['source_can_contain']=record['can_contain']
        record['can_contain']={**record['can_contain'],'eligible':bool(witnesses),'witnesses':witnesses}
    if not record.get('region_cache'):
        if any('sample_frame' not in w for w in record['stack_provider']['witnesses']):
            raise ValueError('Source tags lack measured support samples; rerun tag with this release')
        return record
    cache = record['region_cache']
    if file_sha(cache['geometry_manifest']) != cache['geometry_manifest_sha256']:
        raise ValueError('Region geometry manifest changed')
    with gzip.open(cache['selection'], 'rt') as stream:
        selected = json.load(stream)
    if selected['selection_identity'] != record['region_selection_identity']:
        raise ValueError('Region selection identity changed')
    with gzip.open(cache['geometry_manifest'], 'rt') as stream:
        geometry = json.load(stream)
    if file_sha(cache['arrays']) != cache['arrays_sha256']:
        raise ValueError('Region samples changed')
    with np.load(cache['arrays'], allow_pickle=False) as arrays:
        enriched = []
        for region in selected['regions']['stack_provider']:
            if not region['accepted']:
                continue
            witness = dict(region['witness'])
            values = sample_arrays(arrays, region)
            usable = values['usable'].astype(bool)
            cells = values['cells'][usable].astype(int)
            frame = geometry['frames'][region['frame_index']]
            witness['sample_frame'] = frame
            witness['usable_sample_cells'] = cells.tolist()
            witness['usable_sample_heights'] = values['heights'][usable].tolist()
            witness['usable_sample_headroom'] = values['headroom'][usable].tolist()
            enriched.append(witness)
    record['stack_provider'] = {**record['stack_provider'], 'witnesses': enriched}
    return record


def build(config):
    work=Path(config['work_dir']);output=work/'interaction-pool'
    pools=config['inputs']['pools'] or [str(work/'pool')]
    rows,bindings=load_pools(pools,'object-only')
    identity=dict(source_pools=bindings,producer_sha256=file_sha(__file__))
    if (output/'identity.json').exists():
        old=json.loads((output/'identity.json').read_text())
        if old!=identity:raise ValueError('Interaction pool identity changed; use a new work directory')
        if (output/'tag-summary.json').exists():
            load_pools([output],'object-only');print('Verified existing interaction pool');return
    failures=[];accepted=[];started=time.monotonic()
    with exclusive_lock(output):
        atomic_json(output/'identity.json',identity)
        for i,result in bounded_map(prepare_one,rows,workers=config['prepare']['workers'],timeout=config['prepare']['task_timeout']):
            if result['ok']:accepted.append(result['value'])
            else:failures.append(dict(item_id=rows[i]['item_id'],result=result))
            print(f"interaction-pool: {len(accepted)+len(failures)}/{len(rows)}; accepted={len(accepted)}",flush=True)
        accepted.sort(key=lambda r:r['item_id'])
        atomic_json(output/'failures.json',failures)
        if not accepted:raise ValueError('No collision-ready objects; inspect interaction-pool/failures.json')
        atomic_jsonl(output/'inventory.jsonl',[{**r,'tag_stage':'general'} for r in accepted])
        atomic_jsonl(output/'tagged-inventory.jsonl',accepted)
        base=dict(requested=len(rows),accepted=len(accepted),failed=len(failures),terminal=True,complete=not failures,
                  elapsed_seconds=time.monotonic()-started,source_pools=bindings)
        for stage,name in [('prepare','inventory.jsonl'),('tag','tagged-inventory.jsonl')]:
            atomic_json(output/(stage+'-summary.json'),dict(base,inventory_sha256=file_sha(output/name),
                input_inventory_sha256=file_sha(output/'inventory.jsonl')))
    print(json.dumps(base))
