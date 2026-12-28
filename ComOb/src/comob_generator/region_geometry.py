"""Localized source regions, including support layers hidden below other surfaces.

All searched poses and all detected components are retained. A 64-cell sampling
grid is a measurement resolution, not a claim of exhaustive continuous geometry.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import ndimage

from comob_v2.tags.essential import _rotation_matrix
from .common import digest
from .source_tags import _rectangle, bits
from .metadata_policy import cavity_candidates
from .metadata_lattice import longest_gap

GRID = 64


def ray_hits(points, faces, normal_z, epsilon=1e-9):
    """Every original-triangle intersection at each vertical sample ray."""
    tris = points[faces]
    xy = tris[:, :, :2]
    den = ((xy[:, 1, 1]-xy[:, 2, 1])*(xy[:, 0, 0]-xy[:, 2, 0])
           +(xy[:, 2, 0]-xy[:, 1, 0])*(xy[:, 0, 1]-xy[:, 2, 1]))
    low = np.maximum(0, np.ceil(xy.min(1)*GRID-.5).astype(np.int64))
    high = np.minimum(GRID-1, np.floor(xy.max(1)*GRID-.5).astype(np.int64))
    valid = np.flatnonzero((np.abs(den)>1e-12)&np.all(high>=low, axis=1))
    width = high[valid, 0]-low[valid, 0]+1
    counts = width*(high[valid, 1]-low[valid, 1]+1)
    cumulative = np.cumsum(counts)
    chunks = []
    start = 0
    while start < len(valid):
        before = int(cumulative[start-1]) if start else 0
        stop = min(len(valid), int(np.searchsorted(cumulative, before+(1<<20)))+1)
        c = counts[start:stop]
        ids = np.repeat(valid[start:stop], c)
        offset = np.arange(len(ids))-np.repeat(np.r_[0, np.cumsum(c[:-1])], c)
        w = np.repeat(width[start:stop], c)
        cells = (low[ids, 1]+offset//w)*GRID+low[ids, 0]+offset%w
        x, y = (cells%GRID+.5)/GRID, (cells//GRID+.5)/GRID
        t = xy[ids]
        a = ((t[:, 1, 1]-t[:, 2, 1])*(x-t[:, 2, 0])+(t[:, 2, 0]-t[:, 1, 0])*(y-t[:, 2, 1]))/den[ids]
        b = ((t[:, 2, 1]-t[:, 0, 1])*(x-t[:, 2, 0])+(t[:, 0, 0]-t[:, 2, 0])*(y-t[:, 2, 1]))/den[ids]
        c = 1-a-b
        keep = (a>=-1e-12)&(b>=-1e-12)&(c>=-1e-12)
        ids, cells = ids[keep], cells[keep]
        z = a[keep]*tris[ids, 0, 2]+b[keep]*tris[ids, 1, 2]+c[keep]*tris[ids, 2, 2]
        chunks.append((cells, ids, z))
        start = stop
    if not chunks:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0), np.empty(0)
    cells, owners, z = (np.concatenate([c[i] for c in chunks]) for i in range(3))
    # A triangle's bounding box can cover grid points while the thin triangle
    # itself covers none. Such a pose has no resolved vertical intersections.
    if not len(cells):
        return np.empty(0,np.int32),np.empty(0,np.int32),np.empty(0),np.empty(0)
    order = np.lexsort((owners, -normal_z[owners], z, cells))
    cells, owners, z = cells[order], owners[order], z[order]
    # Merge coincident triangles without creating zero-clearance fake layers.
    starts = np.flatnonzero(np.r_[True, (cells[1:]!=cells[:-1])|(np.diff(z)>epsilon)])
    groups = np.cumsum(np.r_[True, (cells[1:]!=cells[:-1])|(np.diff(z)>epsilon)])-1
    nz = normal_z[owners]
    best_nz = np.maximum.reduceat(nz, starts)
    chosen = np.full(len(starts), len(z), np.int64)
    matches = np.flatnonzero(nz==best_nz[groups])
    np.minimum.at(chosen, groups[matches], matches)
    return cells[starts].astype(np.int32), owners[chosen].astype(np.int32), np.maximum.reduceat(z, starts), nz[chosen]


def frames(meta):
    result = []
    canonical = {"quaternion": [1., 0., 0., 0.], "normal": [0., 0., 1.],
                 "minimum": [bits(v) for v in meta["cavity_frame"]["minimum_f64_be_bits"]],
                 "extent": bits(meta["cavity_frame"]["extent_f64_be_bits"]), "top": meta["cavity_z_span"],
                 "orientation_source": "canonical_source_pose"}
    for frame in [canonical, *meta["stack_frames"]]:
        if any(np.dot(frame["normal"], f["normal"])>1-1e-10 for f in result):
            continue
        result.append({**frame, "orientation_source": frame.get("orientation_source", "near_recorded_stable_pose"),
                       "frame_id": "rf_"+digest([meta["asset_id"], meta["surface_equivalence_id"], frame])})
    return result


def support_regions(meta, vertices, faces, config, extraction, packed):
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-30)
    threshold = math.cos(math.radians(config["normal_degrees_max"]))
    regions = []
    all_frames = frames(meta)
    for fi, frame in enumerate(all_frames):
        rotation = _rotation_matrix(tuple(frame["quaternion"]))
        minimum, extent = np.array(frame["minimum"]), frame["extent"]
        points = (vertices@rotation.T-minimum)/extent
        cell, owner, height, nz = ray_hits(points, faces, normals@np.array(frame["normal"]), extraction["coincident_epsilon"])
        if not len(cell):
            continue
        exposed = np.r_[cell[:-1]!=cell[1:], True]
        ceiling = np.r_[owner[1:], -1]
        ceiling[exposed] = -1
        headroom = np.r_[np.diff(height), np.inf]*extent
        headroom[exposed] = np.inf
        ceiling_nz = np.r_[nz[1:], 0.]
        ends = np.flatnonzero(exposed)
        above = ends[np.searchsorted(ends,np.arange(len(cell)))]-np.arange(len(cell))
        outside = above%2==0
        # Hidden surfaces need an upward floor and an opposing ceiling. This
        # prevents a solid object's underside from masquerading as a free shelf.
        clearance_known = exposed | ((nz>0)&(ceiling_nz<-.1)&outside)
        planar = (np.abs(nz)>=threshold)&((nz>0)|exposed)
        eligible_hits = np.flatnonzero(planar)
        if not len(eligible_hits):
            continue
        band = config["plane_band_fraction"]/extent
        footprint = len(np.unique(cell))
        seen = set()
        seeds=[]
        for scan in (eligible_hits[exposed[eligible_hits]],eligible_hits):
            bins=np.round(height[scan]/(2*band)).astype(np.int64)
            for level in np.unique(bins):
                seeds.append((scan,float(np.median(height[scan[bins==level]]))))
        for scan,plane in seeds:
            # Membership determines the median. No empty median at floating
            # point half-bin boundaries, unlike comparing to a rounded center.
            ids = scan[np.abs(height[scan]-plane)<=band+1e-12]
            # If two nearby layers occupy one pixel, use its upper surface.
            order = np.lexsort((height[ids], cell[ids])); ids = ids[order]
            ids = ids[np.r_[cell[ids][:-1]!=cell[ids][1:], True]]
            lookup = np.full(GRID*GRID, -1, np.int32); lookup[cell[ids]] = ids
            labels, n = ndimage.label((lookup>=0).reshape(GRID, GRID))
            for component in range(1, n+1):
                mask = labels==component
                indices = np.flatnonzero(mask)
                hit = lookup[indices]
                usable = clearance_known[hit]&(headroom[hit]>=extraction["minimum_headroom_normalized"])
                safe = np.zeros(GRID*GRID, bool); safe[indices[usable]] = True
                safe = safe.reshape(GRID, GRID)
                signature = (np.packbits(mask).tobytes(), np.packbits(safe).tobytes(), round(float(np.median(height[hit]))/band, 7))
                if signature in seen:
                    continue
                seen.add(signature)
                rectangle = _rectangle(safe) if safe.any() else None
                width = depth = area = 0.
                polygon = []
                local_plane = float(np.median(height[hit[usable]])) if usable.any() else plane
                if rectangle:
                    x0, y0, x1, y1 = rectangle
                    x0, y0, x1, y1 = x0+.5, y0+.5, x1-.5, y1-.5
                    width, depth = (x1-x0)/GRID*extent, (y1-y0)/GRID*extent
                    area = width*depth
                    xy = np.array([[x0,y0], [x1,y0], [x1,y1], [x0,y1]])/GRID
                    polygon = ((np.c_[xy, np.full(4, local_plane)]*extent+minimum)@rotation).tolist()
                filled = ndimage.binary_fill_holes(safe)
                hole = float((filled.sum()-safe.sum())/max(1, filled.sum()))
                selected = hit[usable] if usable.any() else hit
                finite_clearance = headroom[hit[usable]]
                finite_clearance = finite_clearance[np.isfinite(finite_clearance)]
                metrics = {"area_footprint_fraction": float(safe.sum()/footprint),
                           "geometric_area_footprint_fraction": float(mask.sum()/footprint),
                           "usable_width_fraction": min(width, depth), "usable_area_normalized": area,
                           "usable_area_footprint_fraction": area/max(footprint/GRID**2*extent**2,1e-12),
                           "hole_fraction": hole,
                           "normal_deviation_degrees_max": float(np.degrees(np.arccos(np.clip(np.abs(nz[selected]).min(),0,1)))),
                           "plane_deviation_normalized_max": float(np.max(np.abs(height[selected]-local_plane))*extent),
                           "distance_from_top_normalized": float((frame["top"]-local_plane)*extent),
                           "vertical_access_fraction": float(exposed[hit[usable]].mean()) if usable.any() else 0.,
                           "minimum_headroom_normalized": float(finite_clearance.min()) if len(finite_clearance) else None,
                           "usable_cells": int(usable.sum()), "geometric_cells": len(indices)}
                failed = [key for key, passed in {
                    "area_footprint_fraction_min": metrics["area_footprint_fraction"]>=config["area_footprint_fraction_min"],
                    "usable_width_fraction_min": min(width,depth)>=config["usable_width_fraction_min"],
                    "usable_area_min": area>=config["usable_area_min"],
                    "hole_fraction_max": hole<=config["hole_fraction_max"],
                    "accessible_clearance": bool(usable.any()),
                }.items() if not passed]
                region_id = "sr_"+digest([meta["asset_id"], meta["surface_equivalence_id"], frame["frame_id"],
                                         local_plane, indices.tolist(), owner[hit].tolist()])
                prefix = f"s{len(regions)}"
                packed[prefix+"_cells"] = indices.astype(np.uint16)
                packed[prefix+"_heights"] = height[hit]
                packed[prefix+"_faces"] = owner[hit]
                packed[prefix+"_usable"] = usable.astype(np.uint8)
                packed[prefix+"_headroom"] = np.where(np.isfinite(headroom[hit]), headroom[hit], -1.)
                packed[prefix+"_ceiling_faces"] = ceiling[hit]
                packed[prefix+"_outside_ray_parity"] = outside[hit].astype(np.uint8)
                packed[prefix+"_exposed"] = exposed[hit].astype(np.uint8)
                witness = {"region_id": region_id, "orientation_quaternion_wxyz": frame["quaternion"],
                    "normal_object": frame["normal"], "support_polygon_normalized": polygon,
                    "contact_origin_normalized": np.mean(polygon,axis=0).tolist() if polygon else None,
                    "local_extent_normalized": min(width,depth), "area_score_normalized": area,
                    "region_area_normalized": float(safe.sum()/GRID**2*extent**2),
                    "region_face_count": len(np.unique(owner[hit[usable]])), "region_normal_cosine_min": float(np.abs(nz[selected]).min()),
                    "region_plane_band_fraction": config["plane_band_fraction"], "hole_fraction": hole,
                    "source_support_cells": int(usable.sum()), "geometry": "original_surface",
                    "orientation_source": frame["orientation_source"], "measurements": metrics,
                    "approach": "vertical" if metrics["vertical_access_fraction"]==1. else "lateral_clearance_required",
                    "physics_validation": "placement_and_stability_still_required"}
                regions.append({"region_id": region_id, "role": "stack_provider", "frame_index": fi,
                                "array_prefix": prefix, "metrics": metrics, "witness": witness,
                                "geometry_passes": not failed, "failed_thresholds": failed})
    return regions, all_frames


def section_segments(vertices, faces, z, spans=None):
    if spans is None:
        heights = vertices[:, 2][faces]
        spans = heights.min(1),heights.max(1)
    ids = np.flatnonzero((spans[0]<z)&(spans[1]>z))
    tri = vertices[faces[ids]]
    points = np.full((len(tri),3,2), np.nan)
    for i,j in ((0,1),(1,2),(2,0)):
        a,b = tri[:,i],tri[:,j]
        hit = ((a[:,2]<=z)&(b[:,2]>z))|((b[:,2]<=z)&(a[:,2]>z))
        t = (z-a[hit,2])/(b[hit,2]-a[hit,2])
        points[hit,i] = a[hit,:2]+t[:,None]*(b[hit,:2]-a[hit,:2])
    valid = np.isfinite(points[:,:,0]);good = valid.sum(1)==2
    return points[good][valid[good]].reshape(-1,2,2),ids[good]


def wall_opening_grid(vertices,faces,center,z0,z1,diameter):
    """Two-dimensional side openings; horizontal slats have limited gap height."""
    levels=32;directions=np.c_[np.cos(np.arange(64)*2*np.pi/64),np.sin(np.arange(64)*2*np.pi/64)]
    heights=vertices[:,2][faces];spans=heights.min(1),heights.max(1)
    corners=np.array([[x,y] for x in (vertices[:,0].min(),vertices[:,0].max()) for y in (vertices[:,1].min(),vertices[:,1].max())])
    radius_bound=float(np.linalg.norm(corners-center,axis=1).max())
    wall=np.zeros((levels,64),bool);owners=np.full((levels,64),-1,np.int32)
    points=np.zeros((levels,64,3))
    for i in range(levels):
        z=z0+(i+.5)/levels*(z1-z0)
        segments,original=section_segments(vertices,faces,z,spans)
        a=segments[:,0]-center;edge=segments[:,1]-segments[:,0]
        for j,d in enumerate(directions):
            den=d[0]*edge[:,1]-d[1]*edge[:,0];ok=np.abs(den)>1e-12
            t,u=np.full(len(a),np.inf),np.full(len(a),np.inf)
            t[ok]=(a[ok,0]*edge[ok,1]-a[ok,1]*edge[ok,0])/den[ok]
            u[ok]=(a[ok,0]*d[1]-a[ok,1]*d[0])/den[ok]
            good=(t>1e-8)&(t<=radius_bound+1e-8)&(u>=-1e-9)&(u<=1+1e-9)
            if good.any():
                ix=np.flatnonzero(good)[np.argmin(t[good])]
                wall[i,j]=True;owners[i,j]=original[ix]
                points[i,j]=[*list(center+t[ix]*d),z]
    dz=(z1-z0)/levels;ds=radius_bound*2*np.pi/64
    # Periodic azimuth, floor/rim as the vertical extent of the tested sidewall.
    # Bounding radius and one-cell margin make the hole estimate conservative
    # at this sampling resolution. It is not an exact geometric guarantee.
    holes=np.pad(np.tile(~wall,(1,3)),((1,1),(0,0)),constant_values=False)
    distance=ndimage.distance_transform_edt(holes,sampling=(dz,ds))[1:-1,64:128]
    hole_diameter=0. if wall.all() else float(2*distance.max()+2*max(dz,ds))
    return {"side_opening_diameter_normalized":hole_diameter,
            "side_opening_to_aperture":hole_diameter/max(diameter,1e-12),
            "side_opening_method":"periodic_32_by_64_wall_void_distance_with_cell_margin",
            "side_opening_grid_shape":[32,64]},points,owners


def cavity_sections(meta, arrays, witness, vertices, faces):
    extent = bits(meta["cavity_frame"]["extent_f64_be_bits"])
    minimum = vertices.min(0)
    floor, spill = bits(witness["floor_f64_be_bits"]), bits(witness["spill_f64_be_bits"])
    depth = spill-floor
    col,row = witness["center_cell_xy"]
    center = (np.array([col,row])+.5)/GRID*extent+minimum[:2]
    diameter = 2*bits(witness["aperture_inradius_f64_be_bits"])*extent
    directions = np.c_[np.cos(np.arange(64)*2*np.pi/64),np.sin(np.arange(64)*2*np.pi/64)]
    corners = np.array([[x,y] for x in (vertices[:,0].min(),vertices[:,0].max()) for y in (vertices[:,1].min(),vertices[:,1].max())])
    max_distance = np.linalg.norm(corners-center,axis=1).max()+1e-8
    coverages,areas,gaps,angles,hit_points,hit_faces = [],[],[],[],[],[]
    for fraction in (.2,.5,.8):
        z = minimum[2]+(floor+fraction*depth)*extent
        segments, original = section_segments(vertices,faces,z)
        a = segments[:,0]-center;edge=segments[:,1]-segments[:,0]
        distances,owners = [],[]
        for d in directions:
            denominator=d[0]*edge[:,1]-d[1]*edge[:,0];ok=np.abs(denominator)>1e-12
            t,u=np.full(len(a),np.inf),np.full(len(a),np.inf)
            t[ok]=(a[ok,0]*edge[ok,1]-a[ok,1]*edge[ok,0])/denominator[ok]
            u[ok]=(a[ok,0]*d[1]-a[ok,1]*d[0])/denominator[ok]
            valid=(t>1e-8)&(t<=max_distance)&(u>=-1e-9)&(u<=1+1e-9)
            if valid.any():
                ix=np.flatnonzero(valid)[np.argmin(t[valid])];distances.append(t[ix]);owners.append(original[ix])
            else:
                distances.append(np.inf);owners.append(-1)
        distances=np.array(distances);hits=np.isfinite(distances)
        coverages.append(float(hits.mean()))
        areas.append(float(.5*np.sin(2*np.pi/64)*np.sum(distances*np.roll(distances,1))) if hits.all() else 0.)
        run=longest_gap(hits);angle=min(np.pi,(run+1)*2*np.pi/64) if run else 0.
        radius=float(np.median(distances[hits])) if hits.any() else float(np.ptp(vertices,axis=0)[:2].max())
        gaps.append(float(2*radius*np.sin(angle/2)));angles.append(float(np.degrees(angle)))
        hit_points.append(np.c_[center+np.where(hits,distances,0)[:,None]*directions,np.full(64,z)])
        hit_faces.append(owners)
    region=np.unpackbits(np.frombuffer(bytes.fromhex(witness["opening_mask_hex"]),np.uint8),bitorder="little").reshape(GRID,GRID).astype(bool)
    height=arrays["cavity_height"]
    visible=float(np.maximum(0,spill-height[region]).sum()/GRID**2*extent**3)
    center_free=bool(height[row,col]<floor+.2*depth)
    section=float(np.dot(areas,[.35,.3,.35])*depth*extent) if center_free and min(coverages)==1 else 0.
    capacity=max(visible,section)
    metrics={"resolved":True,"wall_coverage_by_height":coverages,"wall_coverage_min":min(coverages),
        "wall_ray_count":64,"wall_height_fractions":[.2,.5,.8],"free_floor_fraction":float(np.mean(height[region]<floor+.2*depth)),
        "visible_capacity_normalized":visible,"section_capacity_estimate_normalized":section,
        "section_areas_normalized":areas,"ray_origin_above_floor":center_free,"capacity_normalized":capacity,
        "capacity_bbox_fraction":capacity/max(float(np.prod(meta["geometry"]["extent_xyz_normalized"])),1e-12),
        "method":"original_triangle_horizontal_sections","side_gap_width_by_height_normalized":gaps,
        "side_gap_angle_by_height_degrees":angles,"side_gap_width_normalized_max":max(gaps),
        "side_gap_to_aperture_max":max(gaps)/max(diameter,1e-12),
        "gap_measurement_method":"64_direction_section_gaps_with_one_ray_margin"}
    return metrics,np.array(hit_points),np.array(hit_faces,dtype=np.int32)


def containing_regions(meta, arrays, vertices, faces, config, packed):
    regions=[]
    for c in cavity_candidates(meta,arrays,config):
        w=c["witness"];mask=np.unpackbits(np.frombuffer(bytes.fromhex(w["opening_mask_hex"]),np.uint8),bitorder="little").reshape(GRID,GRID).astype(bool)
        prefix=f"c{len(regions)}";cells=np.flatnonzero(mask)
        packed[prefix+"_cells"]=cells.astype(np.uint16)
        packed[prefix+"_heights"]=arrays["cavity_height"].ravel()[cells]
        packed[prefix+"_faces"]=arrays["cavity_owner"].ravel()[cells]
        rim=ndimage.binary_dilation(mask)&np.isfinite(arrays["cavity_height"])&~mask
        packed[prefix+"_rim_faces"]=np.unique(arrays["cavity_owner"][rim]).astype(np.int32)
        if len(cells)<4:
            quality={"resolved":False,"reason":"subgrid_opening"}
        else:
            quality,points,wall_faces=cavity_sections(meta,arrays,w,vertices,faces)
            packed[prefix+"_wall_points"]=points
            packed[prefix+"_wall_faces"]=wall_faces
            # Resolve side-hole shape for substantial perforated interiors.
            # This is a fixed measurement-resolution gate, not semantic filtering.
            if .15<=quality["wall_coverage_min"]<.85 and w["aperture_area_cells"]>=16:
                extent=bits(meta["cavity_frame"]["extent_f64_be_bits"]);minimum=vertices.min(0)
                col,row=w["center_cell_xy"];center=(np.array([col,row])+.5)/GRID*extent+minimum[:2]
                floor=bits(w["floor_f64_be_bits"])*extent+minimum[2]
                spill=bits(w["spill_f64_be_bits"])*extent+minimum[2]
                extra,points,wall_faces=wall_opening_grid(vertices,faces,center,floor,spill,2*bits(w["aperture_inradius_f64_be_bits"])*extent)
                quality.update(extra);packed[prefix+"_wall_grid_points"]=points;packed[prefix+"_wall_grid_faces"]=wall_faces
        metrics={**c["metrics"],**quality}
        regions.append({"region_id":w["candidate_id"],"role":"can_contain","array_prefix":prefix,
                        "metrics":metrics,"witness":w,"failed_thresholds":c["failed_thresholds"],
                        "volume_representation":"entry_columns_plus_sampled_internal_sections"})
    return regions
