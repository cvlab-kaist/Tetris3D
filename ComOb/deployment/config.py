from __future__ import annotations

import copy
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
INTERACTIONS = ('stacking', 'leaning', 'touching', 'containing', 'piled')
DEFAULTS = {
    'schema': 'comob-deployment-v1', 'mode': 'object-only', 'work_dir': 'outputs/object-only',
    'inputs': {'pools': [], 'manifests': [], 'scenes': None, 'limit': None},
    'runtime': {'engine_python': sys.executable, 'render_python': sys.executable,
                'blender': 'blender', 'tetris_python': sys.executable,
                'stage_timeout_seconds': 7200, 'container_image': None,
                'container_mounts': [], 'container_cpus': 4, 'collision_cache': None},
    'prepare': {'workers': 4, 'task_timeout': 180},
    'tag': {'enabled': True, 'config': None, 'workers': 4, 'task_timeout': 180},
    'simulation': {'seconds': 30.0, 'timestep': .002, 'quiet_seconds': 3.0},
    'generation': {'interactions': list(INTERACTIONS), 'scenes_per_interaction': 2,
        'workers': 4, 'seed': 20261224, 'placement_policy': 'regions-v4',
        'object_size': .4, 'size_jitter': .1, 'max_size_ratio': 1.5,
        'primitive_scale': .4, 'max_attempts': 256, 'cell_timeout': 180,
        'preview_count': 1, 'retry_failed': False, 'optimize_proposals': False},
    'render': {'gpus': [0], 'workers_per_gpu': 1, 'overrides': {},
        'target_selection': 'all-real', 'include_source_assets': False,
        'scene_background': [0, 0, 0], 'workers': 2},
    'tetris3d': {'release': None, 'scene_id': None, 'target_id': None,
        'view_index': 0, 'depth_ratio': 1.0, 'reliable_depth': False,
        'border_px': 3, 'floor_padding': .25},
}

def load_document(path):
    path = Path(path)
    if path.suffix == '.json':
        return json.loads(path.read_text())
    try:
        import yaml
    except ImportError as exc:
        raise ValueError('YAML needs PyYAML; install requirements-deploy.txt or use JSON.') from exc
    class UniqueLoader(yaml.SafeLoader):
        pass
    def mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f'Duplicate YAML key: {key}')
            result[key] = loader.construct_object(value_node, deep=deep)
        return result
    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    return yaml.load(path.read_text(), Loader=UniqueLoader)

def merge(base, update, prefix=''):
    if not isinstance(update, dict):
        raise ValueError(f'{prefix or "config"} must be an object')
    for key, value in update.items():
        path = f'{prefix}.{key}' if prefix else key
        if key not in base:
            raise ValueError(f'Unknown configuration key: {path}')
        if path == 'render.overrides':
            if not isinstance(value, dict): raise ValueError('render.overrides must be an object')
            base[key] = copy.deepcopy(value)
        elif isinstance(base[key], dict):
            merge(base[key], value, path)
        else:
            base[key] = value

def scalar(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value

def override(config, assignment):
    if '=' not in assignment: raise ValueError('--set expects section.key=value')
    key, value = assignment.split('=', 1)
    parts = key.split('.'); dest = config
    for part in parts[:-1]:
        if key.startswith('render.overrides.') and part not in dest:
            dest[part] = {}
        if part not in dest or not isinstance(dest[part], dict):
            raise ValueError(f'Unknown configuration key: {key}')
        dest = dest[part]
    if parts[-1] not in dest and not key.startswith('render.overrides.'):
        raise ValueError(f'Unknown configuration key: {key}')
    dest[parts[-1]] = scalar(value)

def path_value(value, base, executable=False):
    if value is None: return None
    if not isinstance(value, str) or not value: raise ValueError('Paths must be nonempty strings')
    expanded = os.path.expandvars(os.path.expanduser(value))
    if '$' in expanded: raise ValueError(f'Unresolved environment variable in path: {value}')
    if executable and '/' not in expanded:
        return shutil.which(expanded) or expanded
    path = base / expanded
    # Resolving bin/python erases a virtual environment's interpreter path.
    return os.path.abspath(path) if executable else str(path.resolve())

def number(value, key, minimum=0, inclusive=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{key} must be a finite number')
    if integer and not isinstance(value, int): raise ValueError(f'{key} must be an integer')
    if value < minimum or (not inclusive and value == minimum):
        raise ValueError(f'{key} must be {">=" if inclusive else ">"} {minimum}')

def validate(config):
    if config['schema'] != DEFAULTS['schema']: raise ValueError('Unsupported deployment schema')
    if config['mode'] not in ('primitive', 'object-only'): raise ValueError('mode must be primitive or object-only')
    sim, gen, render = config['simulation'], config['generation'], config['render']
    for key, value in sim.items(): number(value, 'simulation.'+key)
    for key in ['seconds','quiet_seconds']:
        ratio = Decimal(str(sim[key])) / Decimal(str(sim['timestep']))
        if ratio != ratio.to_integral_value(): raise ValueError('Simulation durations must be exact timestep multiples')
    if sim['seconds'] < 2*sim['quiet_seconds']: raise ValueError('Simulation must cover two quiet windows')
    for key in ['workers','scenes_per_interaction','max_attempts']:
        number(gen[key], 'generation.'+key, integer=True)
    for key in ['seed','preview_count']:
        number(gen[key], 'generation.'+key, inclusive=True, integer=True)
    for key in ['cell_timeout','object_size','primitive_scale']: number(gen[key], 'generation.'+key)
    number(gen['max_size_ratio'], 'generation.max_size_ratio', 1, inclusive=True)
    number(gen['size_jitter'], 'generation.size_jitter', inclusive=True)
    if gen['size_jitter'] > .2: raise ValueError('size_jitter must be <= 0.2 for the current engine')
    if gen['placement_policy'] not in ('regions-v4','regions-v3','legacy'): raise ValueError('Unsupported placement_policy')
    interactions = gen['interactions']
    if not isinstance(interactions, list) or not interactions or len(set(interactions)) != len(interactions) or any(x not in INTERACTIONS for x in interactions):
        raise ValueError('generation.interactions must be a nonempty unique interaction list')
    for section in ['prepare','tag']:
        number(config[section]['workers'], section+'.workers', integer=True)
        number(config[section]['task_timeout'], section+'.task_timeout')
    for section, key in [('tag','enabled'),('generation','retry_failed'),('generation','optimize_proposals'),('render','include_source_assets'),('tetris3d','reliable_depth')]:
        if type(config[section][key]) is not bool: raise ValueError(f'{section}.{key} must be a boolean')
    for key in ['pools','manifests']:
        if not isinstance(config['inputs'][key],list): raise ValueError(f'inputs.{key} must be a list')
    if config['inputs']['limit'] is not None: number(config['inputs']['limit'],'inputs.limit',integer=True)
    number(config['runtime']['stage_timeout_seconds'],'runtime.stage_timeout_seconds')
    number(config['runtime']['container_cpus'],'runtime.container_cpus')
    if not isinstance(config['runtime']['container_mounts'],list):raise ValueError('runtime.container_mounts must be a list')
    if config['runtime']['container_image'] is not None and not isinstance(config['runtime']['container_image'],str):raise ValueError('container_image must be a string')
    for key in ['workers','workers_per_gpu']: number(render[key], 'render.'+key, integer=True)
    if not isinstance(render['gpus'],list) or not render['gpus'] or len(set(render['gpus'])) != len(render['gpus']):
        raise ValueError('render.gpus must be a nonempty unique list')
    for gpu in render['gpus']: number(gpu,'GPU index',inclusive=True,integer=True)
    if render['target_selection'] not in ('all-real','relation-active'): raise ValueError('Unsupported target_selection')
    bg=render['scene_background']
    if not isinstance(bg,list) or len(bg)!=3 or any(type(x) is not int or not 0<=x<=255 for x in bg):
        raise ValueError('render.scene_background must be three uint8 values')
    t=config['tetris3d'];number(t['depth_ratio'],'tetris3d.depth_ratio')
    if t['depth_ratio']>1:raise ValueError('depth_ratio must be <= 1')
    for key in ['view_index','border_px']:number(t[key],'tetris3d.'+key,inclusive=True,integer=True)
    number(t['floor_padding'],'tetris3d.floor_padding')
    effective_render(config)

def effective_render(config):
    render = load_document(ROOT/'configs/render.json')
    merge(render, config['render']['overrides'])
    render['rendering']['gpus'] = config['render']['gpus']
    render['rendering']['processes_per_gpu'] = config['render']['workers_per_gpu']
    render['run_seed'] = config['generation']['seed']
    if render['dataset_name'] != 'comob_render_v1': raise ValueError('Training path segment must be comob_render_v1')
    if render['resolution'] != render['camera_policy']['resolution']: raise ValueError('Camera and render resolutions differ')
    number(render['resolution'],'render resolution',integer=True)
    lo,hi=render['view_selection']['visible_fraction_range']
    if not 0 < lo <= hi <= 1: raise ValueError('Invalid visible_fraction_range')
    low,high=render['view_selection']['minimum_views'],render['view_selection']['maximum_views']
    if not 1 <= low <= high <= 8: raise ValueError('Target views must be between 1 and 8')
    if high+int(render['view_selection'].get('require_unoccluded_view',True))>8:
        raise ValueError('maximum_views plus the optional unoccluded view must not exceed 8')
    if render['view_selection']['maximum_visible_outside_amodal_pixels_final'] != 0:
        raise ValueError('Raw handover requires visible pixels to be a subset of amodal pixels')
    return render

def load(path, changes=(), direct=None):
    path = Path(path).resolve(); config = copy.deepcopy(DEFAULTS)
    merge(config, load_document(path))
    for change in changes: override(config, change)
    for key,value in (direct or {}).items():
        if value is not None: override(config, key+'='+json.dumps(value))
    base = path.parent
    config['work_dir'] = path_value(config['work_dir'],base)
    for key in config['runtime']:
        if key.endswith('python') or key=='blender': config['runtime'][key]=path_value(config['runtime'][key],base,True)
    config['runtime']['container_mounts']=[path_value(p,base) for p in config['runtime']['container_mounts']]
    config['runtime']['collision_cache']=path_value(config['runtime']['collision_cache'],base)
    for key in ['pools','manifests']:config['inputs'][key]=[path_value(p,base) for p in config['inputs'][key]]
    config['inputs']['scenes']=path_value(config['inputs']['scenes'],base)
    config['tag']['config']=path_value(config['tag']['config'],base)
    config['tetris3d']['release']=path_value(config['tetris3d']['release'],base)
    validate(config)
    return config
