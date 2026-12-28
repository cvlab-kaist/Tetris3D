"""Threshold sensitivity of complete cached-region selections."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

from .common import atomic_json,read_json,file_sha,digest
from .metadata_role_stats import SWEEPS as BASE_SWEEPS,object_sweep
from .region_cache import read_region
from .workers import bounded_map

SWEEPS={role:dict(rules) for role,rules in BASE_SWEEPS.items()}
SWEEPS['stack_provider'].pop('hole_fraction_max')
SWEEPS['stack_provider'].update(
    area_footprint_fraction_min=('area_footprint_fraction',[0,.04,.08,.10,.15,.20,.25,.5]),
    usable_width_fraction_min=('usable_width_fraction',[.08,.12,.15,.16,.20,.24,.32,.4]),
    usable_square_area_normalized_min=('usable_square_area_normalized',[0,.005,.01,.015,.02,.025,.03,.04,.06,.1]),
    contact_density_min=('contact_density',[.25,.35,.45,.55,.7,.85]),
    usable_area_footprint_fraction_min=('usable_area_footprint_fraction',[.025,.05,.075,.1,.15,.2,.3]),
    unsupported_radius_normalized_max=('unsupported_radius_normalized',[0,.02,.04,.06,.08,.12,.2]),
    stable_pose_deviation_degrees_max=('stable_pose_deviation_degrees',[0,1,2,3,5,10,15]))
SWEEPS['can_contain']['gap_aperture_fraction_max']=('effective_side_opening_to_aperture',[.1,.2,.3,.4,.6,.8,1.])


def baseline(policy,role,key):
    for group in (role,'container_quality','perforated_container','support_quality'):
        if key in policy[group]:return policy[group][key]
    raise KeyError(key)


def sweep(candidates,role,key,metric,options,semantic,policy):
    if role=='stack_provider':
        # Merging suppresses duplicate witnesses, not their numeric evidence.
        # Children may still qualify if a changed threshold rejects the union.
        adjusted=[{**c,'failed_thresholds':[f for f in c['failed_thresholds'] if f!='merged_into_region']} for c in candidates]
        return object_sweep(adjusted,key,metric,options)
    if role=='can_contain':
        if semantic['class'] in ('non_container','occupied_container'):return [0]*len(options)
        if semantic['class']=='unknown' and policy['semantic_policy']['unknown_action']=='review':return [0]*len(options)
    adjusted=[]
    for c in candidates:
        m={**c['metrics']};fails=set(c['failed_thresholds'])
        if role=='can_contain':
            m.update(perforated_policy_eligible=True,perforated_wall_required=policy['perforated_container']['wall_coverage_min'],
                perforated_gap_allowed=policy['perforated_container']['gap_aperture_fraction_max'],
                side_gap_to_aperture_max=m.get('side_opening_to_aperture',m.get('side_gap_to_aperture_max',float('inf'))))
            if key=='gap_aperture_fraction_max':
                fails.discard('perforated_gap_aperture_fraction_max')
                if m.get('wall_coverage_min',-1)>=policy['container_quality']['wall_coverage_min']:
                    m[metric]=0.
                else:m[metric]=m['side_gap_to_aperture_max']
        adjusted.append({'metrics':m,'failed_thresholds':list(fails)})
    return object_sweep(adjusted,key,metric,options)


def empty_counts():
    return {role:{key:[0]*len(options) for key,(_,options) in rules.items()} for role,rules in SWEEPS.items()}


def measure_chunk(task):
    export,policy,start,end,expected=task;values=defaultdict(list);n=0;counts=empty_counts()
    with (Path(export['pool'])/'metadata.jsonl').open('rb') as stream:
        stream.seek(start)
        while end is None or stream.tell()<end:
            line=stream.readline()
            if not line:break
            row=json.loads(line);selected=read_region(row['region_cache']['selection']);n+=1
            for role,rules in SWEEPS.items():
                candidates=selected['regions'][role]
                for key,(metric,options) in rules.items():
                    available=[c['metrics'][metric] for c in candidates if isinstance(c['metrics'].get(metric),(int,float))]
                    if available:values[role,metric].append(min(available) if key.endswith('_max') else max(available))
                    result=sweep(candidates,role,key,metric,options,selected['record']['semantic_evidence'],policy)
                    for i,accepted in enumerate(result):counts[role][key][i]+=accepted
    if n!=expected:raise ValueError('Region statistics source chunk changed')
    return export['dataset'],n,counts,dict(values)


def summarise(export,policy,n,counts,values):
    if n!=export['count']:raise ValueError('Region statistics source population changed')
    result={'measured':n,'current_roles':export['roles'],'sweeps':{},'quantiles':{}}
    for role,rules in SWEEPS.items():
        for key,(_,options) in rules.items():
            current=baseline(policy,role,key)
            if current in options:
                assert counts[role][key][options.index(current)]==export['roles'].get(role,0),(export['dataset'],role,key)
        result['sweeps'][role]={key:[{'threshold':v,'accepted':counts[role][key][i],'fraction':counts[role][key][i]/n if n else 0.} for i,v in enumerate(options)] for key,(_,options) in rules.items()}
        result['quantiles'][role]={metric:{'candidate_objects':len(v),'p10':float(np.quantile(v,.1)),'p50':float(np.quantile(v,.5)),'p90':float(np.quantile(v,.9))} for (r,metric),v in values.items() if r==role}
    return export['dataset'],result


def dataset_stats(task):
    """Retain the whole-dataset interface for independent equivalence checks."""
    export,policy=task
    _,n,counts,values=measure_chunk((export,policy,0,None,export['count']))
    return summarise(export,policy,n,counts,values)


def chunk_tasks(export,policy,chunk_objects):
    tasks=[];start=0;n=0;total=0
    with (Path(export['pool'])/'metadata.jsonl').open('rb') as stream:
        for line in iter(stream.readline,b''):
            n+=1;total+=1
            if n==chunk_objects:
                end=stream.tell();tasks.append((export,policy,start,end,n));start=end;n=0
        if n:tasks.append((export,policy,start,stream.tell(),n))
    if total!=export['count']:raise ValueError('Region statistics export count changed')
    return tasks


def build(profile,exports,policy,*,workers=8,chunk_objects=2000):
    profile=Path(profile);target=profile/'distributions.json'
    binding={'exports':{e['dataset']:file_sha(Path(e['pool'])/'export-fingerprint.json') for e in exports},
        'statistics_code':digest([file_sha(__file__),file_sha(Path(__file__).with_name('metadata_role_stats.py'))])}
    if target.exists():
        cached=read_json(target)
        if cached.get('binding')==binding:return cached
    if workers<1 or chunk_objects<1:raise ValueError('Statistics worker and chunk sizes must be positive')
    totals={e['dataset']:{'n':0,'counts':empty_counts(),'values':defaultdict(list)} for e in exports}
    tasks=[task for e in exports for task in chunk_tasks(e,policy,chunk_objects)]
    for _,outcome in bounded_map(measure_chunk,tasks,workers=workers,timeout=7200):
        if not outcome['ok']:raise RuntimeError(outcome)
        ds,n,counts,values=outcome['value'];total=totals[ds];total['n']+=n
        for role,rules in counts.items():
            for key,numbers in rules.items():
                for i,value in enumerate(numbers):total['counts'][role][key][i]+=value
        for key,numbers in values.items():total['values'][key].extend(numbers)
    datasets=dict(summarise(e,policy,totals[e['dataset']]['n'],totals[e['dataset']]['counts'],totals[e['dataset']]['values']) for e in exports)
    result={'selection_identity':profile.name,'policy':policy,'datasets':datasets,'binding':binding,
        'scope':'One numeric threshold at a time, using all source regions. Other geometry and semantic gates are held fixed. Cached orientation and spatial sampling are unchanged.'}
    atomic_json(target,result);return result
