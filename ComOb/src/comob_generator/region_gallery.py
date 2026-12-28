"""Publish exact localized region evidence and source meshes for review."""
from __future__ import annotations
import base64
from collections import defaultdict
import json
from pathlib import Path
import fcntl

import numpy as np
import trimesh

from .common import ROOT,atomic_bytes,atomic_json,digest,file_sha,read_json
from .metadata_roles import geometry
from .metadata_role_pipeline import PINNED
from .metadata_role_gallery import BASKET_EXAMPLES
from .region_cache import NEW_FEEDBACK,SUPPORT_FEEDBACK,SQUARE_FEEDBACK,read_region,region_arrays
from .source_tags import bits

FEEDBACK=(*NEW_FEEDBACK,*PINNED,*SUPPORT_FEEDBACK,*SQUARE_FEEDBACK)
SUPPORT_REVIEW=(*SUPPORT_FEEDBACK,'B07G34HDQL','Bed_0c669d87-9e77-41ff-81c4-d7abcb4207e7',
                'fcb2d13a1d0e84a2ec046dad8317166fe84ecc89')


def publication(profile,output):
    profile,output=Path(profile),Path(output)
    files=[Path(__file__),Path(__file__).with_name('region_stats.py'),Path(__file__).with_name('metadata_role_stats.py'),
           *(ROOT/'gallery'/name for name in ('regions.html','regions.js','regions.css'))]
    marker=profile/'publications'/f'{digest(str(output.resolve()))}.json'
    identity={'exports_sha256':file_sha(profile/'exports.json'),
        'pool_fingerprints':{e['dataset']:file_sha(Path(e['pool'])/'export-fingerprint.json') for e in read_json(profile/'exports.json')},
        'gallery_code':digest({str(p):file_sha(p) for p in files})}
    return marker,identity


def encoded(values,dtype):
    return base64.b64encode(np.asarray(values,dtype=dtype).tobytes()).decode('ascii')


def preview(selected,raw,arrays):
    frames=[{'quaternion':f['quaternion'],'normal':f['normal'],'minimum':f['minimum'],'extent':f['extent'],
             'frame_id':f['frame_id'],'orientation_source':f['orientation_source']} for f in raw['frames']]
    result={'schema':'comob-region-preview-v1','selection_identity':selected['selection_identity'],'frames':frames,
        'geometry':raw['geometry'],'coverage':raw['coverage'],
        'cavity_frame':{'minimum':[bits(v) for v in raw['cavity_frame']['minimum_f64_be_bits']],
                        'extent':bits(raw['cavity_frame']['extent_f64_be_bits'])},
        'array_encoding':'base64 little-endian uint16 cells, float32 preview positions, uint8 flags; full precision in source NPZ',
        'regions':[]}
    result['physical_support_groups']=selected.get('physical_support_groups',[])
    result['support_refinement']=selected.get('support_refinement')
    for role,regions in selected['regions'].items():
        for r in regions:
            a=region_arrays(arrays,r);w=r['witness']
            out={k:r[k] for k in ('region_id','role','metrics','accepted','review_required','failed_thresholds','array_prefix')}
            out.update(cells=encoded(a['cells'],'<u2'),heights=encoded(a['heights'],'<f4'))
            if role=='stack_provider':
                out.update(frame_index=r['frame_index'],usable=encoded(a['usable'],'u1'),
                    quaternion=w['orientation_quaternion_wxyz'],normal=w['normal_object'],polygon=w['support_polygon_normalized'],
                    square_polygon=w.get('support_square_polygon_normalized',[]),
                    approach=w['approach'],physical_group_id=r.get('physical_group_id'),
                    member_region_ids=r.get('member_region_ids',[]),merged_into=r.get('merged_into'),
                    transition_cells=len(r.get('transition_cells',[])),polygon_kind=w.get('support_polygon_kind','fully_supported_rectangle'))
            else:
                out.update(spill=bits(w['spill_f64_be_bits']),floor=bits(w['floor_f64_be_bits']),center=w['center_cell_xy'],
                    purpose=r['semantic_purpose'],quaternion=[1,0,0,0])
                if r['metrics']['resolved']:
                    out.update(wall_points=encoded(a['wall_points'],'<f4'),wall_hits=encoded(a['wall_faces']>=0,'u1'))
            result['regions'].append(out)
    return result


def export_snapshot(exports):
    entries=[]
    for export in exports:
        pool=Path(export['pool'])
        with (pool/'.lock').open() as lock:
            fcntl.flock(lock,fcntl.LOCK_SH)
            payload=(pool/'metadata.jsonl').read_bytes();marker=read_json(pool/'export-fingerprint.json')
            if __import__('hashlib').sha256(payload).hexdigest()!=marker['metadata_sha256']:raise ValueError('Region metadata export changed')
        rows=[json.loads(line) for line in payload.splitlines() if line]
        if len(rows)!=export['count']:raise ValueError('Region export counts changed during gallery build')
        entries.extend(rows)
    return entries


def build(profile,output,status_path,samples=16):
    profile,output=Path(profile),Path(output);output.mkdir(parents=True,exist_ok=True)
    marker,expected=publication(profile,output);exports=read_json(profile/'exports.json')
    entries=export_snapshot(exports)
    priority={oid:i for i,oid in enumerate((*FEEDBACK,*BASKET_EXAMPLES))}
    entries.sort(key=lambda r:(priority.get(r['object_id'],len(priority)),digest([r['dataset'],r['object_id']])))
    counts=defaultdict(int);cards=[]
    for entry in entries:
        ds,oid=entry['dataset'],entry['object_id'];counts_by_role=entry['region_cache']['counts']
        categories=[role for role,c in counts_by_role.items() if c['accepted']]
        if counts_by_role['stack_provider']['hidden']:categories.append('hidden_support')
        if any(c.get('physical_regions',c['accepted'])>1 for c in counts_by_role.values()):categories.append('multiple_regions')
        if any(c['review'] for c in counts_by_role.values()):categories.append('review_required')
        if not categories:categories=['general_object']
        if oid in BASKET_EXAMPLES:categories.append('basket_examples')
        if oid in SUPPORT_REVIEW:categories.append('support_revision')
        if oid in SQUARE_FEEDBACK:categories.append('square_revision')
        keys=[(ds,c) for c in categories]
        if oid not in priority and all(counts[k]>=samples for k in keys):continue
        path=entry['region_cache']['selection'];selected=read_region(path);row=selected['record']
        raw=read_region(row['region_cache']['geometry_manifest'])
        if oid not in priority and raw['geometry']['faces']>800000:continue
        for key in keys:counts[key]+=1
        key=file_sha(path);model_key=digest(['source-region-preview-mesh-v1',row['asset_id'],row['item_id'],row['general_object']['surface_equivalence_id']])
        glb=Path('assets')/f'{model_key}.glb';data=Path('assets')/f'{key}-regions.json';evidence=Path('evidence')/f'{key}.json'
        raster=Path('evidence')/f"{raw['array_sha256']}.npz"
        backing=row['region_cache'].get('support_backing');backing_raster=None
        if backing:
            backing_raster=Path('evidence')/f"{backing['arrays_sha256']}-lower.npz"
            if not (output/backing_raster).exists():atomic_bytes(output/backing_raster,Path(backing['arrays']).read_bytes())
        if not (output/glb).exists():
            vertices,faces=geometry(row);mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
            mesh.visual.vertex_colors=[148,174,193,255]
            scene=trimesh.Scene();scene.add_geometry(mesh,node_name='original_surface')
            atomic_bytes(output/glb,scene.export(file_type='glb'))
        if not (output/data).exists():
            with np.load(row['region_cache']['arrays'],allow_pickle=False) as stored:arrays={k:stored[k] for k in stored.files}
            atomic_json(output/data,preview(selected,raw,arrays))
        if not (output/raster).exists():atomic_bytes(output/raster,Path(row['region_cache']['arrays']).read_bytes())
        if not (output/evidence).exists():atomic_json(output/evidence,{'selection':selected,'geometry_measurement':raw,'arrays_download':raster.as_posix(),
            'lower_surface_arrays_download':backing_raster.as_posix() if backing_raster else None})
        upstream=read_json(selected['upstream_selection'])['record']
        cards.append({'dataset':ds,'id':oid,'glb':glb.as_posix(),'data':data.as_posix(),'evidence':evidence.as_posix(),'arrays':raster.as_posix(),
            'roles':{role:row[role]['eligible'] for role in ('stack_provider','can_contain')},
            'previous':{role:upstream[role]['eligible'] for role in ('stack_provider','can_contain')},
            'categories':categories,'feedback':oid in FEEDBACK,'support_feedback':oid in (*SUPPORT_FEEDBACK,*SQUARE_FEEDBACK),'pinned':oid in priority,'counts':counts_by_role,
            'semantic':row['semantic_evidence'],'review_required':any(c['review'] for c in counts_by_role.values())})
    from .region_stats import build as statistics
    policy=read_json(profile/'identity.json')['policy'];stats=statistics(profile,exports,policy)
    downloads=[]
    for export in exports:
        source=Path(export['pool'])/'metadata.jsonl';sha=file_sha(source);target=Path('data')/f"{export['dataset']}-{sha}.jsonl"
        if not (output/target).exists():atomic_bytes(output/target,source.read_bytes())
        downloads.append({'dataset':export['dataset'],'count':export['count'],'url':target.as_posix(),'sha256':sha})
    failures=ROOT.parent/'comob-final/preprocessed/metadata-v1/failures.jsonl'
    rejection_download=None
    if failures.exists():
        payload=failures.read_bytes();sha=file_sha(failures);target=Path('data')/f'source-rejections-{sha}.jsonl'
        if not (output/target).exists():atomic_bytes(output/target,payload)
        rejection_download={'count':len(payload.splitlines()),'url':target.as_posix(),'sha256':sha}
    if publication(profile,output)[1]!=expected:raise ValueError('Exports changed before gallery publication')
    for source,target in (('regions.html','index.html'),('regions.js','regions.js'),('regions.css','regions.css')):
        atomic_bytes(output/target,(ROOT/'gallery'/source).read_bytes())
    atomic_json(output/'status.json',read_json(status_path));atomic_json(output/'distributions.json',stats)
    stats_path=Path('data')/f'distributions-{digest(stats)}.json'
    if not (output/stats_path).exists():atomic_json(output/stats_path,stats)
    atomic_json(output/'manifest.json',{'selection_identity':profile.name,'publication_id':digest(expected),'distributions':stats_path.as_posix(),'cards':cards,'policy':policy,'sample_only':True,
        'sample_count':len(cards),'published_objects':sum(e['count'] for e in exports),'exports':downloads,'source_rejections':rejection_download,
        'sample_method':f'All {len(FEEDBACK)} feedback and {len(BASKET_EXAMPLES)} basket cases plus deterministic samples by dataset and role; non-pinned previews limited to 800k source faces.',
        'coverage':{'grid_size':64,'support':'canonical and recorded support poses, including sampled hidden shelves',
                    'containment':'upright basins with localized entry columns and internal sections','candidate_limit':None,'witness_limit':None}})
    atomic_json(marker,expected)
    return {'cards':len(cards),'objects':sum(e['count'] for e in exports),'output':str(output)}
