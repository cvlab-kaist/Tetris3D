"""Keep discrete support heights as separate regions within a broader plane band.

Close horizontal levels may join around an obstruction when a tolerance band is
applied. Keeping the band's disconnected height strata prevents that union from
erasing a broad, hole-free component at either real surface height.
"""
import copy
import numpy as np
from scipy import ndimage
from comob_v2.tags.essential import _rotation_matrix
from .common import digest
from .source_tags import _rectangle

STRATUM_GAP_TO_PLANE_BAND=.25
SUPPORT_FIELDS=('cells','heights','faces','usable','headroom','ceiling_faces','outside_ray_parity','exposed')


def refine_support_strata(meta,regions,frames,packed,config,geometry_loader):
    seen={r['region_id'] for r in regions};source_geometry=None;added=0
    for parent in list(regions):
        prefix=parent['array_prefix'];fields={k:packed[prefix+'_'+k] for k in SUPPORT_FIELDS}
        height=fields['heights'];cells=fields['cells'];frame=frames[parent['frame_index']]
        extent=frame['extent'];gap=config['plane_band_fraction']/extent*STRATUM_GAP_TO_PLANE_BAND
        if len(height)<2 or np.ptp(height)<=gap:continue
        ordered=np.sort(height);cuts=np.flatnonzero(np.diff(ordered)>gap)
        if not len(cuts):continue
        boundaries=(ordered[cuts]+ordered[cuts+1])/2;strata=np.searchsorted(boundaries,height)
        footprint=round(len(cells)/parent['metrics']['geometric_area_footprint_fraction'])
        for stratum in np.unique(strata):
            lookup=np.full(4096,-1,np.int32);group=np.flatnonzero(strata==stratum);lookup[cells[group]]=group
            labels,n=ndimage.label((lookup>=0).reshape(64,64))
            for component in range(1,n+1):
                indices=np.flatnonzero(labels==component);positions=lookup[indices];a={k:v[positions] for k,v in fields.items()}
                usable=a['usable'].astype(bool);selected=usable if usable.any() else np.ones(len(indices),bool)
                local_plane=float(np.median(a['heights'][selected]));owners=a['faces']
                region_id='sr_'+digest([meta['asset_id'],meta['surface_equivalence_id'],frame['frame_id'],local_plane,indices.tolist(),owners.tolist()])
                if region_id in seen:continue
                seen.add(region_id);safe=np.zeros((64,64),bool);safe.ravel()[indices[usable]]=True
                rectangle=_rectangle(safe) if usable.any() else None;width=depth=area=0.;polygon=[]
                if rectangle:
                    x0,y0,x1,y1=rectangle;x0,y0,x1,y1=x0+.5,y0+.5,x1-.5,y1-.5
                    width,depth=(x1-x0)/64*extent,(y1-y0)/64*extent;area=width*depth
                    xy=np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])/64
                    polygon=((np.c_[xy,np.full(4,local_plane)]*extent+frame['minimum'])@_rotation_matrix(tuple(frame['quaternion']))).tolist()
                filled=ndimage.binary_fill_holes(safe);hole=float((filled.sum()-safe.sum())/max(1,filled.sum()))
                clearance=a['headroom'][usable];clearance=clearance[clearance>=0]
                if source_geometry is None:source_geometry=geometry_loader()
                vertices,faces=source_geometry;tri=vertices[faces[owners[selected]]]
                normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-30)
                cosine=float(np.abs(normals@np.array(frame['normal'])).min())
                metrics={'area_footprint_fraction':float(usable.sum()/footprint),'geometric_area_footprint_fraction':len(indices)/footprint,
                    'usable_width_fraction':min(width,depth),'usable_area_normalized':area,'usable_area_footprint_fraction':area/max(footprint/4096*extent**2,1e-12),
                    'hole_fraction':hole,'normal_deviation_degrees_max':float(np.degrees(np.arccos(np.clip(cosine,0,1)))),
                    'plane_deviation_normalized_max':float(np.abs(a['heights'][selected]-local_plane).max()*extent),
                    'distance_from_top_normalized':float((frame['top']-local_plane)*extent),
                    'vertical_access_fraction':float(a['exposed'][usable].mean()) if usable.any() else 0.,
                    'minimum_headroom_normalized':float(clearance.min()) if len(clearance) else None,
                    'usable_cells':int(usable.sum()),'geometric_cells':len(indices)}
                failures=[k for k,passed in {'area_footprint_fraction_min':metrics['area_footprint_fraction']>=config['area_footprint_fraction_min'],
                    'usable_width_fraction_min':min(width,depth)>=config['usable_width_fraction_min'],'usable_area_min':area>=config['usable_area_min'],
                    'hole_fraction_max':hole<=config['hole_fraction_max'],'accessible_clearance':bool(usable.any())}.items() if not passed]
                r=copy.deepcopy(parent);w=r['witness'];new_prefix=f's{len(regions)}'
                r.update(region_id=region_id,array_prefix=new_prefix,metrics=metrics,failed_thresholds=failures,geometry_passes=not failures,height_stratum_of=parent['region_id'])
                w.update(region_id=region_id,support_polygon_normalized=polygon,contact_origin_normalized=np.mean(polygon,axis=0).tolist() if polygon else None,
                    local_extent_normalized=min(width,depth),area_score_normalized=area,region_area_normalized=float(usable.sum()/4096*extent**2),
                    region_face_count=len(np.unique(owners[usable])),region_normal_cosine_min=cosine,hole_fraction=hole,source_support_cells=int(usable.sum()),measurements=metrics,
                    approach='vertical' if metrics['vertical_access_fraction']==1. else 'lateral_clearance_required')
                for field,values in a.items():packed[new_prefix+'_'+field]=values
                regions.append(r);added+=1
    return added
