#!/usr/bin/env python3
"""Independently compare stored planar depth/cameras with delivered triangle meshes."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2
import numpy as np
from PIL import Image
import trimesh


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pixels-per-object',type=int,default=32)
    a=p.parse_args()
    if a.output.exists() or a.pixels_per_object<1: raise ValueError('Use a new output and positive sample count')
    rows=[json.loads(x) for x in (a.raw/'pair_inventory.jsonl').read_text().splitlines()]
    checks=[];cache={}
    for row in rows:
        if row['status']!='accepted':continue
        scene=a.raw/'rendering/comob_render_v1'/row['scene_id']
        meta=json.loads((scene/'mesh_instances.json').read_text())
        cameras=json.loads((scene/'targets'/row['target_id']/'cameras.json').read_text())
        view=cameras['views'][row['view_index']]
        k=np.asarray(view['intrinsics_K']);cam=np.asarray(view['cam2world']);inv=np.linalg.inv(cam)
        artifacts=row['artifacts']
        # Blender stores the same planar depth in B, G and R. Some builds of
        # OpenCV have no OpenEXR codec even when the environment flag is set.
        import OpenEXR
        path = a.raw / artifacts['scene_depth']['path']
        with OpenEXR.File(str(path), separate_channels=True) as exr:
            depth = exr.channels()['B'].pixels.copy()
        seg=np.asarray(Image.open(a.raw/artifacts['scene_instance']['path']))
        rgba=np.asarray(Image.open(a.raw/artifacts['target_rgba']['path']))
        label=cameras['instance_labels'][row['target_id']];visible=seg==label;amodal=rgba[...,3]>127
        measured={'visible_pixels':int(visible.sum()),'amodal_pixels':int(amodal.sum()),
                  'visible_outside_amodal_pixels':int((visible & ~amodal).sum())}
        for key,value in measured.items():
            if value!=row[key]:raise ValueError(f'Final inventory count mismatch: {row["pair_key"]} {key}')
        for obj in meta['objects']:
            key=(row['scene_id'],obj['object_id'])
            if key not in cache:
                g=obj['geometry']
                with np.load(a.raw/g['path'],allow_pickle=False) as data:
                    vertices=data[g['vertices_key']].astype(np.float64)/g['vertices_grid_denominator']
                    faces=data[g['faces_key']].astype(np.int64)
                matrix=np.asarray(obj['source_local_to_render_world'])
                source=np.asarray(obj['source_local_to_source_world'])
                norm=np.asarray(meta['normalization']['source_to_render_world'])
                if not np.allclose(norm@source,matrix,atol=2e-10,rtol=0):raise ValueError('Affine composition differs')
                world=vertices@matrix[:3,:3].T+matrix[:3,3]
                cache[key]=trimesh.Trimesh(vertices=world,faces=faces,process=False)
            mesh=cache[key];points=mesh.vertices@inv[:3,:3].T+inv[:3,3]
            z=-points[:,2];u=k[0,0]*points[:,0]/z+k[0,2];v=k[1,2]-k[1,1]*points[:,1]/z
            h,w=depth.shape
            if (z<=0).any() or min(u.min(),v.min())<0 or u.max()>w or v.max()>h:
                raise ValueError(f'Mesh clipped by camera: {row["pair_key"]} {obj["object_id"]}')
            mask=cv2.erode((seg==obj['instance_label']).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            rr,cc=np.nonzero(mask & np.isfinite(depth) & (depth>0) & (depth<65504))
            if len(rr)==0:continue
            take=np.linspace(0,len(rr)-1,min(a.pixels_per_object,len(rr)),dtype=int);rr,cc=rr[take],cc[take]
            d=depth[rr,cc].astype(np.float64)
            xyz=np.c_[(cc+.5-k[0,2])*d/k[0,0],-(rr+.5-k[1,2])*d/k[1,1],-d]
            xyz=xyz@cam[:3,:3].T+cam[:3,3]
            # Exact closest point on original delivered triangles; no collider substitution.
            distances=[]
            for point in xyz:
                closest=trimesh.triangles.closest_point(mesh.triangles,np.broadcast_to(point,mesh.triangles.shape[:1]+(3,)))
                distances.append(float(np.linalg.norm(closest-point,axis=1).min()))
            error=max(distances)
            if error>5e-5:raise ValueError(f'Depth/mesh mismatch {error}: {row["pair_key"]} {obj["object_id"]}')
            checks.append(dict(pair_key=row['pair_key'],object_id=obj['object_id'],pixels=len(rr),
                               maximum_surface_distance=error))
    if not checks:raise ValueError('No geometry samples')
    report=dict(pairs=sum(r['status']=='accepted' for r in rows),checks=checks,
        pixels=sum(r['pixels'] for r in checks),maximum_surface_distance=max(r['maximum_surface_distance'] for r in checks),
        unit='normalized render-world',all_meshes_inside_frustum=True,inventory_counts_match=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}))

if __name__=='__main__':main()
