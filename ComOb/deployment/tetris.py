from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .cli import write
from .raw import read,sha
from .relations import plan

def metric_camera(cam2world, source_to_render_world):
    cam=np.asarray(cam2world,dtype=np.float64);transform=np.asarray(source_to_render_world,dtype=np.float64)
    if cam.shape!=(4,4) or transform.shape!=(4,4) or not np.isfinite(cam).all() or not np.isfinite(transform).all():
        raise ValueError('Expected finite 4x4 camera and normalization matrices')
    scale=float(transform[0,0])
    if scale<=0 or not np.allclose(transform[:3,:3],np.eye(3)*scale,atol=1e-10) or not np.allclose(transform[3],[0,0,0,1]):
        raise ValueError('Normalization must be positive uniform scale plus translation')
    result=cam.copy();result[:3,3]=(np.linalg.inv(transform)@np.r_[cam[:3,3],1])[:3]
    if not np.allclose(result[:3,:3].T@result[:3,:3],np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(result[:3,:3]),1):
        raise ValueError('Camera rotation is not rigid')
    return result,scale

def scene_rows(raw):
    grouped={}
    for line in (raw/'target_inventory.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['status']!='accepted':continue
        sid=row['scene_id'];scene=raw/'rendering/comob_render_v1'/sid
        meta=read(scene/'mesh_instances.json')
        result=grouped.setdefault(sid,dict(scene_id=sid,kind=meta['interaction'],scene_dir=str(scene),accepted_targets=[]))
        result['accepted_targets'].append(dict(target=row['target_id'],views=row['selected_view_count']))
    return [grouped[k] for k in sorted(grouped)]

def training_view(config):
    """Create a machine-local metadata view without mutating the sealed raw corpus."""
    work=Path(config['work_dir']);raw=work/'raw';output=work/'training-view'
    if output.exists():raise ValueError('training-view already exists; choose a new work_dir or remove only that derived view')
    output.mkdir();rows=scene_rows(raw)
    for row in rows:
        source=Path(row['scene_dir']);target=output/'scenes'/row['scene_id'];target.mkdir(parents=True)
        meta=read(source/'mesh_instances.json');meta['source_json']=str((raw/meta['source_json']).resolve(strict=True))
        for obj in meta['objects']:
            obj['geometry']['path']=str((raw/obj['geometry']['path']).resolve(strict=True))
        write(target/'mesh_instances.json',meta)
        for name in ['targets','virtual_floor.json']:(target/name).symlink_to(source/name,target_is_directory=name=='targets')
        row['scene_dir']=str(target.resolve())
        row['floor_m']=read(source/'virtual_floor.json')['floor_value_source']
    (output/'comob-scenes.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
    write(output/'identity.json',dict(schema='comob-tetris3d-local-training-view-v1',raw_root=str(raw.resolve()),
        raw_manifest_sha256=sha(raw/'manifest.json'),scenes=len(rows),portable=False,
        relocation='Recreate this view and training indices after moving raw; sealed raw is never rewritten.'))
    print(json.dumps(dict(manifest=str(output/'comob-scenes.jsonl'),scenes=len(rows))))

def inference_input(config):
    """Convert a single SAME-camera frame from normalized render units to metres."""
    import cv2
    from PIL import Image
    work=Path(config['work_dir']);raw=work/'raw';options=config['tetris3d'];rows=scene_rows(raw)
    if options['scene_id']:rows=[r for r in rows if r['scene_id']==options['scene_id']]
    if not rows:raise ValueError('No accepted scene matches tetris3d.scene_id')
    row=rows[0];scene=Path(row['scene_dir']);meta=read(scene/'mesh_instances.json')
    tid=options['target_id'] or row['accepted_targets'][0]['target']
    if tid not in [t['target'] for t in row['accepted_targets']]:raise ValueError('Requested target is not accepted')
    target=scene/'targets'/tid;camera=read(target/'cameras.json');index=options['view_index']
    view=next((v for v in camera['views'] if v['view_index']==index),None)
    if view is None:raise ValueError('Requested target view does not exist')
    depth=cv2.imread(str(target/'scene'/f'depth_{index:04d}.exr'),cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim!=3 or not np.array_equal(depth[...,0],depth[...,1]) or not np.array_equal(depth[...,0],depth[...,2]):
        raise ValueError('Expected identical float32 depth channels')
    depth=depth[...,0];scale=float(meta['normalization']['uniform_scale'])
    valid=np.isfinite(depth)&(depth>0)&(depth<65504.)
    metric=np.where(valid,depth/scale,0).astype(np.float32)
    if (metric>=10000).any():raise ValueError('Metric depth exceeds inference valid range')
    labels=np.asarray(Image.open(target/'scene'/f'instance_{index:04d}.png'))
    objects=[dict(id=o['object_id'],instance_id=o['instance_label']) for o in meta['objects']]
    invisible=[o['id'] for o in objects if np.count_nonzero(valid & (labels==o['instance_id']))<64]
    if invisible:raise ValueError(f'View has insufficient depth for objects {invisible}; choose another target/view explicitly')
    transform=np.asarray(meta['normalization']['source_to_render_world'],dtype=np.float64)
    cam=np.asarray(view['cam2world'],dtype=np.float64);metric_cam,camera_scale=metric_camera(cam,transform)
    if not np.isclose(camera_scale,scale):raise ValueError('Normalization scale fields disagree')
    bounds=np.asarray([o['source_world_bounds'] for o in meta['objects']]);low=bounds[:,0].min(0);high=bounds[:,1].max(0)
    padding=options['floor_padding'];x0,y0=low[:2]-padding;x1,y1=high[:2]+padding
    floor=read(scene/'virtual_floor.json');z=floor['floor_value_source']
    output=work/'inference-input'
    if output.exists():raise ValueError('inference-input already exists; use a new output')
    output.mkdir();np.save(output/'depth.npy',metric,allow_pickle=False)
    with Image.open(target/'scene'/f'rgb_{index:04d}.webp') as image:image.convert('RGB').save(output/'rgb.png')
    Image.fromarray(labels).save(output/'labels.png')
    write(output/'scene.json',dict(scene=meta['scene_id'],frame=index,rgb='rgb.png',depth='depth.npy',labels='labels.png',
        K=view['intrinsics_K'],objects=objects,floor=dict(cam2world_opengl=metric_cam.tolist(),
        vertices_world=[[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]])))
    source_record=read(raw/meta['source_json']);write(output/'plan.json',plan(source_record,[o['id'] for o in objects]))
    # Verify normalized and metric depth produce the same source-world points.
    rr,cc=np.nonzero(valid);take=np.arange(0,len(rr),max(1,len(rr)//10000));rr,cc=rr[take],cc[take]
    k=np.asarray(view['intrinsics_K']);d=depth[rr,cc].astype(np.float64)
    pixels=np.stack([(cc+.5-k[0,2])/k[0,0],-(rr+.5-k[1,2])/k[1,1],-np.ones(len(rr))],axis=1)
    render_world=(pixels*d[:,None])@cam[:3,:3].T+cam[:3,3]
    inv=np.linalg.inv(transform);source_world=render_world@inv[:3,:3].T+inv[:3,3]
    metric_world=(pixels*metric[rr,cc,None])@metric_cam[:3,:3].T+metric_cam[:3,3]
    error=float(np.max(np.abs(source_world-metric_world)))
    if error>1.e-5:raise ValueError(f'Depth scale conversion error: {error}')
    write(output/'conversion.json',dict(schema='comob-tetris3d-metric-input-v1',source_scene=meta['scene_id'],
        source_target=tid,source_view=index,render_to_metric_scale=1/scale,world_point_error_max_m=error,
        floor_estimation=False,depth_augmentation_applied=False,primitive_objects_generated_in_inference=True))
    print(json.dumps(dict(scene=str(output/'scene.json'),objects=len(objects),world_point_error_max_m=error)))
