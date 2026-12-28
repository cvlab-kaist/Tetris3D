"""Source-bound lower-surface measurements for possible scan/background floors.

The vertical depth below a support sample is geometric evidence, not a claim of
watertight solid material. Thin, low sheets remain conservative review exclusions.
"""
from __future__ import annotations

import fcntl
import gzip
import io
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

from comob_v2.tags.essential import _rotation_matrix
from .common import atomic_bytes,digest,file_sha,json_bytes
from .measurement_raster import raster_top_surface
from .region_support import sample_arrays


@lru_cache(maxsize=1)
def backing_code():
    return digest([file_sha(__file__),file_sha(Path(__file__).with_name('measurement_raster.py'))])


def height_fraction(region,frame):
    return 1-region['metrics']['distance_from_top_normalized']/max(1e-30,frame['top']*frame['extent'])


def needed_frames(data,config):
    return sorted({r['frame_index'] for r in data['regions']['stack_provider'] if r['metrics']['usable_cells'] and
                   height_fraction(r,data['frames'][r['frame_index']])<=config['measure_height_fraction_max']})


def backing_key(data,config,frames=None):
    return digest(['source-lower-surface-v1',data['key'],data['array_sha256'],backing_code(),config,
                   needed_frames(data,config) if frames is None else frames])


def measure_backing(data,load_geometry,config,root):
    key=backing_key(data,config);folder=Path(root)/'support-backing'/key[:2];folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{key}.json.gz';raster=folder/f'{key}.npz'
    with (folder/f'{key}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists() and raster.exists():
            receipt=json.loads(gzip.decompress(path.read_bytes()))
            if receipt['key']!=key or file_sha(raster)!=receipt['arrays_sha256']:raise ValueError('Lower-surface cache binding changed')
            with np.load(raster,allow_pickle=False) as payload:arrays={k:payload[k] for k in payload.files}
            return receipt,arrays
        frames=needed_frames(data,config)
        arrays={}
        if frames:vertices,faces=load_geometry()
        for fi in frames:
            f=data['frames'][fi];rot=_rotation_matrix(tuple(f['quaternion']))
            xyz=(vertices@rot.T-f['minimum'])/f['extent'];xyz[:,2]*=-1
            top,owners=raster_top_surface(xyz,faces)
            arrays[f'b{fi}_height']=np.where(owners>=0,-top,0.)
            arrays[f'b{fi}_owner']=owners.astype(np.int32)
        stream=io.BytesIO();np.savez_compressed(stream,**arrays);atomic_bytes(raster,stream.getvalue())
        receipt={'schema':'source-lower-surface-v1','key':key,'source_geometry_key':data['key'],'source_arrays_sha256':data['array_sha256'],
            'measurement_config':config,'frames':frames,'arrays':str(raster),'arrays_sha256':file_sha(raster),
            'manifest':str(path),'method':'minimum_original_triangle_height_on_each_source_frame_ray',
            'limitation':'Vertical depth is not proof of watertight material; shallow single sheets near the base are excluded conservatively.'}
        atomic_bytes(path,gzip.compress(json_bytes(receipt),compresslevel=4,mtime=0))
        return receipt,arrays


def annotate_backing(refined,region_arrays,backing_arrays,policy):
    for r in refined['regions']['stack_provider']:
        m=r['metrics'];fi=r['frame_index'];f=refined['frames'][fi];m['support_height_fraction']=height_fraction(r,f)
        key=f'b{fi}_height'
        if key not in backing_arrays:
            if m['usable_cells'] and m['support_height_fraction']<policy['support_quality']['background_height_fraction_max']:
                raise ValueError('A low support region lacks lower-surface evidence')
            m['backing_depth_normalized_median']=None
        else:
            a=sample_arrays(region_arrays,r);use=a['usable'].astype(bool);cells=a['cells'][use]
            owners=backing_arrays[f'b{fi}_owner'].ravel()[cells]
            if np.any(owners<0):raise ValueError('A support sample has no original triangle on its lower-surface ray')
            depth=np.maximum(0,(a['heights'][use]-backing_arrays[key].ravel()[cells])*f['extent'])
            m['backing_depth_normalized_median']=float(np.median(depth)) if len(depth) else None
            m['backing_depth_normalized_quantiles']={k:float(np.quantile(depth,q)) if len(depth) else None for k,q in [('p10',.1),('p50',.5),('p90',.9)]}
        r['witness']['measurements']=m
