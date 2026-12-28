from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from .config import ROOT,effective_render
from .cli import write
from .relations import evidence,relations

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def component(value):
    if not isinstance(value,str) or not value or value in ('.','..') or '..' in value or any(c in value for c in ('/','\\','\0')):
        raise ValueError('Scene and object IDs must be safe path components')
    return value

def put(source,dest,expected=None):
    digest=sha(source)
    if expected and digest!=expected:raise ValueError(f'Input hash mismatch: {source}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha(dest)!=digest:raise ValueError(f'Existing payload differs: {dest}')
    else:
        temp=dest.with_name(dest.name+'.partial');shutil.copyfile(source,temp);temp.replace(dest)
    return digest

def prepare(config):
    from comob_rendering.scene_prep import prepare_scene_contract
    work=Path(config['work_dir']);raw=work/'raw';source=Path(config['inputs']['scenes'] or work/'generation/scenes')
    render=effective_render(config);sources=sorted(source.glob('*.json'))
    if not sources:raise ValueError(f'No accepted generator scenes in {source}')
    for path in sources:
        record=read(path)
        if record.get('mode')!=config['mode']:raise ValueError(f'Mode differs for {path}')
    render['scene_count']=len(sources)
    identity=dict(mode=config['mode'],render=render,source_hashes={p.name:sha(p) for p in sources},
        target_selection=config['render']['target_selection'],include_source_assets=config['render']['include_source_assets'],
        producer_sha256=sha(Path(__file__)))
    if (raw/'preparation_identity.json').exists() and read(raw/'preparation_identity.json')!=identity:
        raise ValueError('Preparation identity changed; use a new work_dir')
    if (raw/'manifest.json').exists():raise ValueError('Raw corpus already sealed; use verify or a new work_dir')
    write(raw/'preparation_identity.json',identity);write(raw/'render_config.json',render)
    receipts=[];mesh_copies={};appearance_copies={};seen=set();external=[]
    for path in sources:
        record=read(path);sid=component(record['scene_id']);evidence(record)
        for entity in record['objects']:component(entity['object_id'])
        if sid in seen:raise ValueError('Duplicate scene identity')
        seen.add(sid)
        original=raw/'provenance'/sid/'original_simulation.json';put(path,original)
        simulation=raw/'simulation'/sid/'scene.json'
        record['evidence']['schema']='comob-v3-scene-evidence-v1'
        write(simulation,record)
        appearance={}
        for entity in record['objects']:
            if entity['kind']!='real_object':continue
            src=entity['source'];source_mesh=Path(src['path'])
            if not source_mesh.is_file():raise ValueError(f'Render appearance unavailable: {source_mesh}')
            checksum=src['source_sha256']
            location=str(source_mesh)
            if config['render']['include_source_assets']:
                relative=Path('source_assets')/(checksum+source_mesh.suffix)
                if checksum not in appearance_copies:put(source_mesh,raw/relative,checksum);appearance_copies[checksum]=relative
                location=relative.as_posix()
            else:
                external.append(dict(scene_id=sid,object_id=entity['object_id'],path=location,
                    purpose='rerender appearance only; not required for saved RGB/mesh/evidence training'))
            appearance[entity['item_id']]=dict(schema='comob-appearance-source-v1',kind='trellis',
                container_path=location,member_path=src.get('archive_member'),declared_payload_size=source_mesh.stat().st_size,
                declared_payload_sha256=checksum,source_dataset=src['dataset'],source_object_id=src['source_object_id'])
        receipt=prepare_scene_contract(simulation,run_root=raw,cache_root=raw,corpus_root=raw,
            dataset_name='comob_render_v1',camera_policy=render['camera_policy'],run_seed=render['run_seed'],
            appearance_sources=appearance,preparation_identity_sha256=sha(raw/'preparation_identity.json'))
        directory=raw/'rendering/comob_render_v1'/sid;contract=read(directory/'mesh_instances.json')
        contract['source_json']=simulation.relative_to(raw).as_posix()
        contract['source_json_relative_to_run']=contract['source_json']
        contract['geometry_resolver_contract'].update(policy_version='content-hash-corpus-root-v1',
            real_object_root_key='corpus_root',self_contained=True)
        for obj in contract['objects']:
            geometry=obj['geometry']
            if geometry['kind']=='comob-v2-composition-cache':
                digest=geometry['sha256'];relative=Path('mesh_store/composition')/(digest+'.npz')
                if digest not in mesh_copies:put(Path(geometry['path']),raw/relative,digest);mesh_copies[digest]=relative
                geometry.update(path=relative.as_posix(),resolver_root_key='corpus_root',resolver_relative_path=relative.as_posix())
            else:
                geometry.update(vertices_key='vertices',faces_key='faces',vertices_grid_denominator=1,
                    sha256=sha(raw/geometry['path']))
        if config['render']['target_selection']=='relation-active':
            active={b for a,b,k in relations(record)}
            active.update(a for a,b,k in relations(record) if k in ('contact','lean'))
            contract['target_object_ids']=[x for x in contract['target_object_ids'] if x in active]
            receipt['targets']=[r for r in receipt['targets'] if r['target_object_id'] in active]
            receipt['target_count']=len(receipt['targets'])
            for obj in contract['objects']:
                obj['role']='target' if obj['object_id'] in contract['target_object_ids'] else 'context-only'
        write(directory/'mesh_instances.json',contract);write(directory/'prepare_receipt.json',receipt)
        receipts.append(receipt)
    write(raw/'run_config.json',dict(schema='comob-deployment-render-preparation-v1',complete=True,
        preparation_complete=True,selected_scene_count=len(receipts),selected_target_count=sum(r['target_count'] for r in receipts),
        pending_scene_count=0,receipts=receipts,source_cache_root='.',config_sha256=sha(raw/'render_config.json')))
    write(raw/'smoke_scene_ids.json',dict(selected_count=len(receipts),scene_ids=sorted(seen)))
    write(raw/'external_dependencies.json',external)
    print(json.dumps(dict(prepared_scenes=len(receipts),targets=sum(r['target_count'] for r in receipts),
        unique_copied_meshes=len(mesh_copies),latent_precaching=False)))

def seal(config):
    from PIL import Image
    work=Path(config['work_dir']);raw=work/'raw'
    if (raw/'manifest.json').exists():raise ValueError('Raw corpus already sealed; use verify')
    # Make the final stored scene images RGB before computing the published inventory.
    conversions=[]
    for path in sorted((raw/'rendering/comob_render_v1').glob('*/targets/*/scene/rgb_*.webp')):
        with Image.open(path) as image:
            if image.mode=='RGB':continue
            if image.mode!='RGBA':raise ValueError(f'Unexpected scene image mode: {image.mode}')
            before=sha(path);background=Image.new('RGB',image.size,tuple(config['render']['scene_background']))
            background.paste(image,mask=image.getchannel('A'))
            temp=path.with_suffix('.rgb.partial');background.save(temp,format='WEBP',lossless=True);temp.replace(path)
            conversions.append(dict(path=path.relative_to(raw).as_posix(),before_sha256=before,after_sha256=sha(path)))
    write(raw/'rgb_export.json',dict(schema='comob-rgba-to-rgb-export-v1',background=config['render']['scene_background'],
        conversions=conversions,depth_or_geometry_modified=False))
    subprocess.run([sys.executable,str(ROOT/'rendering/tools/seal_render_corpus.py'),'--corpus-root',str(raw),
        '--config',str(raw/'render_config.json'),'--workers',str(config['render']['workers']),'--verify-external-geometry'],check=True)

def verify(config):
    import numpy as np
    from comob_rendering.scene_prep import _canonical_array_hash
    from tools.verify_raw_contract import verify_target
    raw=Path(config['work_dir'])/'raw';manifest=read(raw/'manifest.json');render=read(raw/'render_config.json')
    if not manifest['complete'] or not manifest['sealed']:raise ValueError('Raw corpus is incomplete')
    failures=[];targets=0;meshes=set()
    for line in (raw/'target_inventory.jsonl').read_text().splitlines():
        row=json.loads(line);scene=read(raw/row['scene_contract']['path'])
        for obj in scene['objects']:
            g=obj['geometry'];path=raw/g['path']
            if path in meshes:continue
            if sha(path)!=g['sha256']:raise ValueError(f'Mesh hash mismatch: {path}')
            with np.load(path,allow_pickle=False) as arrays:
                vertices=arrays[g['vertices_key']].astype(np.float64)/g['vertices_grid_denominator']
                faces=arrays[g['faces_key']].astype(np.int64)
            if _canonical_array_hash(vertices,faces)!=obj['mesh_array_sha256']:raise ValueError('Mesh array identity mismatch')
            meshes.add(path)
        source=raw/scene['source_json']
        if sha(source)!=scene['source_json_sha256']:raise ValueError('Simulation evidence file hash mismatch')
        evidence(read(source))
        if row['status']!='accepted':continue
        directory=raw/'rendering/comob_render_v1'/row['scene_id']/'targets'/row['target_id']
        result=verify_target(directory,scene,render);targets+=1
        if result.get('problems'):failures.append(result)
    if not targets:raise ValueError('No accepted rendered targets to verify')
    report=dict(accepted_targets_checked=targets,unique_meshes_checked=len(meshes),failures=failures,
        portable_geometry=True,training_ready=False,latent_precaching=False)
    write(Path(config['work_dir'])/'validation/raw.json',report)
    if failures:raise ValueError(f'{len(failures)} raw targets failed verification')
    print(json.dumps(report))
