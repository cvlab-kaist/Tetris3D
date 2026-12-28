"""Source-bound region measurements and independently selectable region tags."""
from __future__ import annotations

import copy
import gzip
import io
import math
import fcntl
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from .common import ROOT, atomic_bytes, digest, file_sha, json_bytes, read_json
from .measurements import load_measurement
from .metadata_roles import geometry
from .metadata_semantics import semantic_class,PERFORATED_TYPES
from .region_geometry import support_regions, containing_regions
from .region_strata import refine_support_strata,STRATUM_GAP_TO_PLANE_BAND
from .region_support import refine_supports,sample_arrays,physical_groups
from .region_backing import backing_code,measure_backing,annotate_backing

SCHEMA = "comob-source-regions-v1"
ARRAY_SCHEMA = "ragged-role-fields-v1"
NEW_FEEDBACK = ("f43199f19c3142c68cc672db55d9a40d", "fd9fd67d24af48bcacd19c5cdce697ae",
                "Others_9c7e4654-1a6b-4c58-8be0-b0b8e5cc01e2", "483f877d49f742be8c04c37a2bcc8d18")
SUPPORT_FEEDBACK = ("9e2d3bd39bca4068b90abe3c8e84d5d2", "0a20c632474e43649ae12f1c0284689b",
                    "Pier_Stool_7fe102e7-1b44-401c-a3fa-4362b5e2d77d", "xxxx354d66d6x42e6x420fx8c38x7f2c17de5c94")
SQUARE_FEEDBACK = ("3d6a8f153f0b48aca726d62ed2474a2d", "3ea18e66ec074de5ae18a30ca27ef495")
BOX = re.compile(r"\b(box(?:es)?|hampers?)\b", re.I)
FOOTWEAR = re.compile(r"\b(shoes?|sneakers?|boots?|footwear)\b", re.I)
CARGO = re.compile(r"\b(trucks?|pickups?|pickup trucks?|cargo beds?|cargo holds?|load beds?|trailers?)\b", re.I)


def read_region(path):
    return __import__("json").loads(gzip.decompress(Path(path).read_bytes()))


def write_region(path, data):
    atomic_bytes(path, gzip.compress(json_bytes(data), compresslevel=4, mtime=0))


def compact_arrays(regions, packed):
    """Fixed-size NPZ directory, even for thousands of small source regions."""
    result={}
    for role,letter in (("stack_provider","s"),("can_contain","c")):
        fields=sorted({key.split('_',1)[1] for key in packed if key.startswith(letter)})
        for field in fields:
            exemplar=next(value for key,value in packed.items() if key.startswith(letter) and key.split('_',1)[1]==field)
            points=field.endswith('points')
            shape=(0,3) if points else (0,)
            parts=[];offsets=[0]
            for i in range(len(regions[role])):
                value=packed.get(f'{letter}{i}_{field}',np.empty(shape,dtype=exemplar.dtype))
                value=value.reshape(-1,3) if points else value.reshape(-1)
                parts.append(value);offsets.append(offsets[-1]+len(value))
            result[letter+'_'+field]=np.concatenate(parts,axis=0) if parts else np.empty(shape,dtype=exemplar.dtype)
            result[letter+'_'+field+'_offsets']=np.asarray(offsets,np.int64)
    return result


def region_arrays(payload,region):
    return sample_arrays(payload,region)


@lru_cache(maxsize=1)
def base_geometry_code():
    return digest({name: file_sha(Path(__file__).with_name(name)) for name in
                   ("region_geometry.py", "metadata_policy.py", "metadata_lattice.py", "source_tags.py")})


@lru_cache(maxsize=1)
def geometry_code():
    return digest({'base':base_geometry_code(),'height_strata':file_sha(Path(__file__).with_name('region_strata.py'))})


def selection_identity(policy, reviews_sha, upstream):
    return digest({"schema": SCHEMA, "policy": policy, "geometry_code": geometry_code(),
                   "support_code":file_sha(Path(__file__).with_name('region_support.py')),
                   "backing_code":backing_code(),
                   "selection_code": file_sha(__file__), "semantic_code":file_sha(Path(__file__).with_name('metadata_semantics.py')),
                   "reviews_sha256": reviews_sha, "upstream": upstream})


def validate_policy(policy):
    from .metadata_roles import validate_policy as validate_tags,SCHEMA as TAG_SCHEMA
    if policy.get('schema')!='comob-region-policy-v1':raise ValueError('Wrong region policy schema')
    validate_tags({**policy,'schema':TAG_SCHEMA})
    extraction=policy.get('region_extraction',{})
    if set(extraction)!={'minimum_headroom_normalized','coincident_epsilon'}:raise ValueError('Invalid region extraction settings')
    for value in extraction.values():
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:raise ValueError('Invalid region extraction value')
    if extraction['coincident_epsilon']>1e-5:raise ValueError('Coincidence tolerance would merge physical layers')
    for group,keys in (('support_merging',{'height_step_normalized_max','planar_gap_normalized_max','pose_normal_degrees_max','pose_overlap_fraction_min','proposal_gap_radius_normalized_max'}),
                       ('support_quality',{'contact_density_min','unsupported_radius_normalized_max','stable_pose_deviation_degrees_max','usable_area_footprint_fraction_min','background_height_fraction_max','backing_depth_normalized_min','usable_square_area_normalized_min'}),
                       ('support_backing',{'measure_height_fraction_max'})):
        if set(policy.get(group,{}))!=keys:raise ValueError('Invalid '+group+' settings')
        for value in policy[group].values():
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:raise ValueError('Invalid '+group+' value')
    if policy['support_quality']['contact_density_min']>1:raise ValueError('Invalid contact density')
    if policy['support_merging']['pose_overlap_fraction_min']>1:raise ValueError('Invalid pose overlap')
    if not policy['support_quality']['background_height_fraction_max']<=policy['support_backing']['measure_height_fraction_max']<=1:raise ValueError('Background threshold exceeds measured height range')
    if policy['support_merging']['pose_normal_degrees_max']>180 or policy['support_quality']['stable_pose_deviation_degrees_max']>180:raise ValueError('Invalid pose angle')
    if policy.get('role_priority')!='can_contain_over_stack_provider':raise ValueError('Invalid role priority')
    return policy


def measurement_identity(receipt,policy):
    extraction={**policy['region_extraction'],
        'normal_degrees_max':policy['stack_provider']['normal_degrees_max'],
        'plane_band_fraction':policy['stack_provider']['plane_band_fraction'],
        'basin_depth_height_fraction_min':policy['can_contain']['basin_depth_height_fraction_min']}
    binding=digest(receipt['measurements'])
    return digest([SCHEMA,ARRAY_SCHEMA,binding,receipt['raster_sha256'],geometry_code(),extraction]),binding,extraction


def semantic_evidence(row, reviews):
    source = row["source"]
    key = source["dataset"]+"/"+source["object_id"]
    original = row["semantic_evidence"]
    evidence = copy.deepcopy(original)
    evidence["upstream_class"] = original["class"]
    if key in reviews and reviews[key]["source_sha256"]==source["source_sha256"]:
        # A reviewed description repairs missing source annotations. It cannot
        # force a role, a semantic class or a numeric threshold for an asset ID.
        review=reviews[key];labels=[review['label']]
        cls,matched=semantic_class(labels)
        evidence={k:v for k,v in review.items() if k not in ('class','allows_perforated_walls','region_purpose')}
        evidence.update(labels=labels,reviewed=True,upstream_class=original['class'],matched_term=matched,
            allows_perforated_walls=bool(PERFORATED_TYPES.search(review['label'])))
        evidence['class']=cls
    text = " ".join(evidence.get("labels", [])).replace("_", " ")
    if evidence["class"]=="occupied_container":
        return evidence
    for expression, purpose, perforated in ((FOOTWEAR,"footwear_interior",False),
                                            (CARGO,"cargo_compartment",True),
                                            (BOX,"box_or_hamper_interior",False)):
        matched = expression.search(text)
        if matched:
            evidence.update({"class":"container", "region_purpose":purpose,
                "matched_term":matched.group(), "allows_perforated_walls":perforated or bool(re.search(r"hamper",text,re.I)),
                "method":"functional_region_source_description",
                "reason":"Only individually validated interior regions qualify; the whole object category is not a veto."})
            break
    return evidence


def measure_regions(receipt, arrays, policy, root):
    key,binding,extraction=measurement_identity(receipt,policy)
    folder = Path(root)/"measurements"/key[:2]
    folder.mkdir(parents=True,exist_ok=True)
    # Identical source geometry can arrive under several dataset IDs at once.
    # Publish its numeric receipt and arrays under one lock, never interleaved.
    with (folder/f'{key}.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _measure_regions_locked(receipt,arrays,policy,folder,key,binding,extraction)


def _measure_regions_locked(receipt,arrays,policy,folder,key,binding,extraction):
    meta=receipt['measurements']
    manifest, raster = folder/f"{key}.json.gz", folder/f"{key}.npz"
    if manifest.exists() and raster.exists():
        data = read_region(manifest)
        if data["measurement_binding_sha256"]!=binding or data["key"]!=key:
            raise ValueError("Region geometry source binding mismatch")
        if file_sha(raster)!=data["array_sha256"]:
            raise ValueError("Region geometry array checksum mismatch")
        return data, str(manifest), str(raster)
    if file_sha(receipt["raster_path"])!=receipt["raster_sha256"]:
        raise ValueError("Source measurement raster changed")
    # The base extractor is unchanged. Older complete source-bound measurements
    # can supply its exact output while the new height-stratum pass is applied.
    base_key=digest([SCHEMA,ARRAY_SCHEMA,binding,receipt['raster_sha256'],base_geometry_code(),extraction])
    base_manifest=folder.parent/base_key[:2]/f'{base_key}.json.gz'
    base=read_region(base_manifest) if base_manifest.exists() else None
    source_geometry=None
    def load_geometry():
        nonlocal source_geometry
        if source_geometry is None:source_geometry=geometry(receipt['record'])
        return source_geometry
    packed={}
    if base is not None:
        if base['key']!=base_key or base['measurement_binding_sha256']!=binding or base['array_schema']!=ARRAY_SCHEMA:
            raise ValueError('Base region cache source binding differs')
        if file_sha(base['array_path'])!=base['array_sha256']:raise ValueError('Base region arrays changed')
        with np.load(base['array_path'],allow_pickle=False) as stored:payload={k:stored[k] for k in stored.files}
        supports,frames,cavities=base['regions']['stack_provider'],base['frames'],base['regions']['can_contain']
        for r in (*supports,*cavities):
            for field,values in region_arrays(payload,r).items():packed[r['array_prefix']+'_'+field]=values
    else:
        vertices,faces=load_geometry()
        supports,frames=support_regions(meta,vertices,faces,policy['stack_provider'],policy['region_extraction'],packed)
        cavities=containing_regions(meta,arrays,vertices,faces,policy['can_contain'],packed)
    refine_support_strata(meta,supports,frames,packed,policy['stack_provider'],load_geometry)
    packed=compact_arrays({"stack_provider":supports,"can_contain":cavities},packed)
    stream=io.BytesIO();np.savez_compressed(stream,**packed)
    atomic_bytes(raster,stream.getvalue())
    data={"schema":SCHEMA,"key":key,"measurement_binding_sha256":binding,"source_raster_sha256":receipt["raster_sha256"],
          "asset_id":meta["asset_id"],"surface_equivalence_id":meta["surface_equivalence_id"],
          "geometry":meta["geometry"],"extraction":extraction,"frames":frames,
          "cavity_frame":meta["cavity_frame"],"regions":{"stack_provider":supports,"can_contain":cavities},
          "array_sha256":file_sha(raster),"array_path":str(raster),"array_schema":ARRAY_SCHEMA,
          "base_geometry_code":base_geometry_code(),
          "coverage":{"support":"all sampled planar components in canonical and recorded support poses, including opposing-ceiling layers and separate discrete height strata",
                      "height_stratum_gap_to_plane_band":STRATUM_GAP_TO_PLANE_BAND,
                      "containment":"all resolved upright height-field basins; entry columns and 3 internal cross-sections",
                      "grid_size":64,"candidate_limit":None,"witness_limit":None,
                      "limitations":["finite spatial and orientation sampling", "hidden surfaces with ambiguous winding remain unverified", "placement collision and stability need scene simulation"]}}
    write_region(manifest,data)
    return data,str(manifest),str(raster)


def classify_regions(data, policy, semantic):
    selected=copy.deepcopy(data["regions"])
    cfg=policy["stack_provider"]
    for r in selected["stack_provider"]:
        m=r["metrics"]
        checks={
            "area_footprint_fraction_min":m["area_footprint_fraction"]>=cfg["area_footprint_fraction_min"],
            "usable_width_fraction_min":m["usable_width_fraction"]>=cfg["usable_width_fraction_min"],
            "usable_area_min":m["usable_area_normalized"]>=cfg["usable_area_min"],
            "accessible_clearance":m["usable_cells"]>0,
        }
        if 'contact_density' in m:
            checks.update(contact_density_min=m['contact_density']>=policy['support_quality']['contact_density_min'],
                usable_square_area_normalized_min=m['usable_square_area_normalized']>=policy['support_quality']['usable_square_area_normalized_min'],
                unsupported_radius_normalized_max=m['unsupported_radius_normalized']<=policy['support_quality']['unsupported_radius_normalized_max'],
                usable_area_footprint_fraction_min=m['usable_area_footprint_fraction']>=policy['support_quality']['usable_area_footprint_fraction_min'])
        if 'stable_pose_deviation_degrees' in m:
            checks['stable_pose_deviation_degrees_max']=m['stable_pose_deviation_degrees']<=policy['support_quality']['stable_pose_deviation_degrees_max']
        if 'support_height_fraction' in m:
            checks['low_unbacked_surface']=m['support_height_fraction']>=policy['support_quality']['background_height_fraction_max'] or (m['backing_depth_normalized_median'] or 0)>=policy['support_quality']['backing_depth_normalized_min']
        else:checks['hole_fraction_max']=m['hole_fraction']<=cfg['hole_fraction_max']
        failures=[key for key,passed in checks.items() if not passed]
        r.update(accepted=not failures,review_required=False,failed_thresholds=failures)
        r["witness"]["policy"]=SCHEMA
    cfg,quality=policy["can_contain"],policy["container_quality"]
    for r in selected["can_contain"]:
        m=r["metrics"]
        metric_names={"opening_footprint_fraction_min":"opening_footprint_fraction","opening_inradius_cells_min":"opening_inradius_cells",
            "aperture_diameter_horizontal_fraction_min":"aperture_diameter_horizontal_fraction","rim_height_fraction_min":"rim_height_fraction",
            "depth_normalized_min":"depth_normalized","depth_object_height_fraction_min":"depth_to_object_height","depth_aperture_fraction_min":"depth_to_aperture_diameter"}
        failures=[k for k,v in metric_names.items() if m[v]<cfg[k]]
        if not m["resolved"]:
            failures.append("unresolved_interior")
        else:
            # Sidewall geometry is independent of object vocabulary. A
            # ventilated bin/box need not be named basket to use this test.
            perforated=m["wall_coverage_min"]<quality["wall_coverage_min"]
            m["wall_validation"]="perforated" if perforated else "continuous"
            if perforated:
                if m["wall_coverage_min"]<policy["perforated_container"]["wall_coverage_min"]:failures.append("perforated_wall_coverage_min")
                effective=m.get("side_opening_to_aperture",m["side_gap_to_aperture_max"])
                m["required_content_thickness_normalized"]=m.get("side_opening_diameter_normalized",m["side_gap_width_normalized_max"])
                m["effective_side_opening_to_aperture"]=effective
                if effective>policy["perforated_container"]["gap_aperture_fraction_max"]:failures.append("perforated_gap_aperture_fraction_max")
            elif m["wall_coverage_min"]<quality["wall_coverage_min"]:
                failures.append("wall_coverage_min")
            for threshold,metric in (("free_floor_fraction_min","free_floor_fraction"),("capacity_bbox_fraction_min","capacity_bbox_fraction")):
                if m[metric]<quality[threshold]:failures.append(threshold)
        if semantic["class"] in ("non_container","occupied_container"):
            failures.append("semantic_"+semantic["class"])
        review=False
        if semantic["class"]=="unknown":
            for threshold,metric in (("unknown_opening_footprint_fraction_min","opening_footprint_fraction"),("unknown_capacity_bbox_fraction_min","capacity_bbox_fraction")):
                if m.get(metric,0)<quality[threshold]:failures.append(threshold)
            review=not failures
            if policy["semantic_policy"]["unknown_action"]=="review":failures.append("semantic_review_required")
        r.update(accepted=not failures,review_required=review,failed_thresholds=failures,
                 semantic_purpose=semantic.get("region_purpose","receptacle_interior"))
        r["witness"].update(region_id=r["region_id"],source_quality={"policy":SCHEMA,**m,"semantic_class":semantic["class"]})
    # A containing interior is not an independent stacking surface. Preserve
    # every numeric support candidate, but apply the requested object role priority.
    if any(r['accepted'] for r in selected['can_contain']):
        for r in selected['stack_provider']:
            r['accepted']=False;r['failed_thresholds'].append('container_role_priority')
    else:
        absorbed={rid:r['region_id'] for r in selected['stack_provider'] if r['accepted']
                  for rid in r.get('member_region_ids',[])}
        for r in selected['stack_provider']:
            if r['region_id'] in absorbed:
                r['accepted']=False;r['merged_into']=absorbed[r['region_id']]
                r['failed_thresholds'].append('merged_into_region')
    return selected


def select_one(task):
    upstream=read_json(task["upstream_selection"])
    row=upstream["record"]
    receipt,arrays=load_measurement(upstream["measurement"])
    if row["source"]!=receipt["record"]["source"] or row["asset_id"]!=receipt["measurements"]["asset_id"]:
        raise ValueError("Upstream region/source mismatch")
    reviews=read_json(task["reviews"])["reviews"]
    semantic=semantic_evidence(row,reviews)
    measured,manifest,raster=measure_regions(receipt,arrays,task["policy"],task["root"])
    with np.load(raster,allow_pickle=False) as stored:region_payload={k:stored[k] for k in stored.files}
    refined=refine_supports(measured,region_payload,task['policy'],receipt['measurements'],arrays)
    backing,backing_arrays=measure_backing(refined,lambda:geometry(receipt['record']),task['policy']['support_backing'],task['root'])
    annotate_backing(refined,region_payload,backing_arrays,task['policy'])
    regions=classify_regions(refined,task["policy"],semantic)
    groups=physical_groups(regions['stack_provider'],measured['frames'],region_payload,task['policy'])
    key=digest([row["source"]["dataset"],row["source"]["object_id"],task["upstream_selection"],measured["key"]])
    path=Path(task["output"])/"records"/row["source"]["dataset"]/key[:2]/f"{key}.json.gz"
    row=copy.deepcopy(row)
    counts={}
    for role,items in regions.items():
        accepted=[r for r in items if r["accepted"]]
        accepted.sort(key=lambda r:-r["metrics"].get("usable_area_normalized",r["metrics"].get("opening_footprint_fraction",0)))
        row[role]={"eligible":bool(accepted),"witnesses":[r["witness"] for r in accepted],"candidate_count":len(items),
                   "region_count":len(accepted),"reason":None if accepted else "no_region_passes_policy", "policy":SCHEMA,
                   "thresholds":task["policy"][role],"review_required":any(r["review_required"] for r in items)}
        counts[role]={"candidates":len(items),"accepted":len(accepted),"review":sum(r["review_required"] for r in items),
                      "hidden":sum(r["witness"].get("approach")=="lateral_clearance_required" for r in accepted)}
    row['stack_provider']['physical_regions']=groups
    counts['stack_provider']['physical_regions']=len(groups)
    row["upstream_role_selection_identity"]=row["role_selection_identity"]
    row.update(semantic_evidence=semantic,region_selection_identity=task["identity"],role_selection_identity=task["identity"],metadata_policy=task["policy"]["name"],
               tag_producer=digest([row["tag_producer"],task["identity"],measured["key"]]),tag_config_sha256=digest(task["policy"]),
               container_quality_thresholds=task["policy"]["container_quality"],perforated_container_thresholds=task["policy"]["perforated_container"],
               region_cache={"schema":SCHEMA,"selection":str(path),"geometry_manifest":manifest,"geometry_manifest_sha256":file_sha(manifest),
                             "arrays":raster,"arrays_sha256":measured["array_sha256"],"measurement_key":measured["key"],"counts":counts})
    row['region_cache']['support_backing']={**backing,'manifest_sha256':file_sha(backing['manifest'])}
    write_region(path,{"schema":SCHEMA,"selection_identity":task["identity"],"policy_sha256":digest(task["policy"]),
        "record":row,"measurement":upstream["measurement"],"upstream_selection":task["upstream_selection"],
        "upstream_selection_sha256":file_sha(task["upstream_selection"]),"regions":regions,
        "support_refinement":refined['support_refinement'],"physical_support_groups":groups,"coverage":measured["coverage"]})
    return {"selection":str(path),"roles":{r:row[r]["eligible"] for r in ("general_object","stable_standing","stack_provider","can_contain")},
            "counts":counts,"semantic_class":semantic["class"]}
