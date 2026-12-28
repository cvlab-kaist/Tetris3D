import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deployment.config import DEFAULTS,ROOT,effective_render,load,validate
from deployment.relations import FIELDS,evidence,plan
from deployment.tetris import metric_camera
from deployment.cli import launch

def test_total_views_includes_unoccluded_view():
    cfg=copy.deepcopy(DEFAULTS)
    cfg['render']['overrides']={'view_selection':{'maximum_views':8}}
    with pytest.raises(ValueError,match='unoccluded'):
        validate(cfg)
    cfg['render']['overrides']['view_selection']['require_unoccluded_view']=False
    validate(cfg)

def test_legacy_path_guard_is_portable(tmp_path):
    import run
    from comob_v2.contracts.cleanroom import guard_not_legacy_path, LEGACY_ROOT
    from comob_v2.contracts.errors import ContractError
    with pytest.raises(ContractError,match='legacy'):
        guard_not_legacy_path(LEGACY_ROOT/'forbidden')
    assert guard_not_legacy_path(tmp_path)==tmp_path

def test_canonical_metadata_output(tmp_path):
    from deployment.cli import write
    p=tmp_path/'meta.json';write(p,{'z':1,'a':'값'})
    assert p.read_bytes()=='{"a":"값","z":1}\n'.encode()

def test_source_tag_exports_measured_placement_samples():
    import run
    import trimesh
    from comob_generator.source_tags import stack_provider
    from comob_v2.pipeline.composition import InventoryRow
    from comob_v2.pipeline.region_placement import provider_options
    mesh=trimesh.creation.box(extents=[1,1,.5])
    stable={'eligible':True,'witnesses':[{'final_quaternion_wxyz':[1.,0.,0.,0.]}]}
    cfg=json.loads((ROOT/'configs/quality-v2.json').read_text())['source_geometry']['stack_provider']
    tag=stack_provider(mesh.vertices,mesh.faces,stable,cfg)
    record={'stack_provider':tag,'stable_standing':stable}
    options=provider_options(InventoryRow('fixture','fixture','fixture',record))
    assert options
    for w,_ in options:
        cells=np.asarray(w['usable_sample_cells']);heights=np.asarray(w['usable_sample_heights'])
        assert len(cells)==len(heights)>0
        frame=w['sample_frame']
        actual_z=heights*frame['extent']+frame['minimum'][2]
        assert np.allclose(actual_z,.25)
        assert np.all((0<=cells)&(cells<4096))
        assert np.isfinite(w['support_square_polygon_normalized']).all()

def config_file(tmp_path,data):
    path=tmp_path/'job.json';path.write_text(json.dumps(data));return path

@pytest.mark.parametrize('mode',['primitive','object-only'])
def test_both_presets_and_relative_paths(mode,tmp_path):
    cfg=load(ROOT/'configs'/f'{mode}.yaml',direct={'work_dir':str(tmp_path/mode)})
    assert cfg['mode']==mode
    assert effective_render(cfg)['dataset_name']=='comob_render_v1'
    assert effective_render(cfg)['camera_policy']['framing_scope']=='complete_scene'
    assert cfg['simulation']['seconds']==30

@pytest.mark.parametrize('key', ['engine_python', 'render_python', 'tetris_python'])
def test_runtime_preserves_virtualenv_python_symlink(tmp_path, key):
    python = tmp_path / 'venv' / 'bin' / 'python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    cfg = load(config_file(tmp_path, {'runtime': {key: 'venv/bin/python'}}))
    assert cfg['runtime'][key] == str(python)

def test_environment_and_cli_precedence(tmp_path,monkeypatch):
    monkeypatch.setenv('DEPLOY_TEST_POOL',str(tmp_path/'data'))
    cfg=load(config_file(tmp_path,{'inputs':{'pools':['${DEPLOY_TEST_POOL}']},'generation':{'workers':3}}),
        ['generation.workers=2'],{'generation.workers':1})
    assert cfg['generation']['workers']==1
    assert cfg['inputs']['pools']==[str(tmp_path/'data')]
    assert cfg['work_dir']==str(tmp_path/'outputs/object-only')

def test_render_overrides_validate_against_native_schema(tmp_path):
    cfg=load(config_file(tmp_path,{}),['render.overrides.camera_policy.candidate_count=32'])
    assert effective_render(cfg)['camera_policy']['candidate_count']==32
    with pytest.raises(ValueError,match='Unknown'):
        load(config_file(tmp_path,{}),['render.overrides.camera_policy.typo=32'])

@pytest.mark.parametrize('change',[
    {'mode':'objects'}, {'simulation':{'seconds':float('nan')}},
    {'simulation':{'seconds':.003}}, {'simulation':{'seconds':1}},
    {'generation':{'workers':True}}, {'generation':{'workers':0}},
    {'generation':{'size_jitter':.3}}, {'generation':{'interactions':['touching','touching']}},
    {'render':{'gpus':[0,0]}}, {'render':{'workers_per_gpu':0}},
    {'tetris3d':{'depth_ratio':0}}, {'tetris3d':{'depth_ratio':1.1}},
    {'render':{'overrides':{'view_selection':{'maximum_views':9}}}},
    {'render':{'overrides':{'view_selection':{'maximum_visible_outside_amodal_pixels_final':1}}}},
    {'generation':{'retry_failed':'false'}}, {'unknown':1},
])
def test_invalid_config_fails_before_execution(tmp_path,change):
    with pytest.raises(ValueError):load(config_file(tmp_path,change))

def test_yaml_duplicate_keys_and_unsafe_tags(tmp_path):
    p=tmp_path/'job.yaml';p.write_text('mode: primitive\nmode: object-only\n')
    with pytest.raises(ValueError,match='Duplicate'):load(p)
    p.write_text('!!python/object/apply:os.system ["false"]')
    import yaml
    with pytest.raises(yaml.YAMLError):load(p)

def test_unset_environment_variable_fails(tmp_path,monkeypatch):
    monkeypatch.delenv('COMOB_UNDEFINED_TEST_PATH',raising=False)
    with pytest.raises(ValueError,match='Unresolved'):
        load(config_file(tmp_path,{'work_dir':'${COMOB_UNDEFINED_TEST_PATH}/out'}))

def scene(kind='stacking'):
    edge={key:False for key in FIELDS};edge.update(source='base',target='top',observed_contact=True,support_source_to_target=True)
    return {'interaction':kind,'objects':[{'object_id':'top'},{'object_id':'base'}],
        'evidence':{'classification':kind,'relations':{'nodes':[{'object_id':'base','ground':True},{'object_id':'top','ground':False}], 'pairs':[edge]}}}

def test_support_order_and_floor_are_from_evidence():
    result=plan(scene(),['top','base'])
    assert result['generation_order']==['base','top']
    assert result['relations']==[{'source':'floor','target':'base','type':'onto'},{'source':'base','target':'top','type':'onto'}]

def test_rim_held_preserves_container_direction():
    record=scene('containing');record['evidence']['relations']['pairs'][0]['rim_held_source_to_target']=True
    result=plan(record,['top','base'])
    assert result['generation_order']==['base','top']
    assert result['relations'][-1]=={'source':'base','target':'top','type':'contain'}

def test_no_fabricated_relations_or_missing_boolean_defaults():
    record=scene();record['evidence']['relations']['pairs'][0]['support_source_to_target']=False
    assert plan(record,['base','top'])['relations']==[{'source':'floor','target':'base','type':'onto'}]
    record['evidence']['relations']['pairs'][0]['observed_contact']=1
    with pytest.raises(ValueError,match='booleans'):evidence(record)

def test_cycles_are_rejected_instead_of_reversing_support():
    record=scene();record['evidence']['relations']['pairs'][0]['support_target_to_source']=True
    with pytest.raises(ValueError,match='cycle'):plan(record,['base','top'])

def test_metric_conversion_keeps_rotation_and_uses_pixel_centers():
    norm=np.eye(4);norm[:3,:3]*=2;norm[:3,3]=[.5,0,-.3]
    cam=np.eye(4);cam[:3,3]=[0,0,2]
    metric,scale=metric_camera(cam,norm)
    np.testing.assert_allclose(metric[:3,:3],np.eye(3))
    np.testing.assert_allclose(metric[:3,3],[-.25,0,1.15])
    assert scale==2
    # Camera planar Z=2 in normalized space is 1 metre, source world z=.15.
    point=metric@np.array([0,0,-2/scale,1])
    np.testing.assert_allclose(point,[-.25,0,.15,1],atol=1e-12)

def test_anisotropic_normalization_and_scaled_camera_rejected():
    norm=np.eye(4);norm[0,0]=2
    with pytest.raises(ValueError):metric_camera(np.eye(4),norm)
    cam=np.eye(4);cam[:3,:3]*=2
    with pytest.raises(ValueError):metric_camera(cam,np.eye(4))

def test_stage_wall_timeout_terminates_child(tmp_path):
    cfg=copy.deepcopy(DEFAULTS);cfg['work_dir']=str(tmp_path);cfg['runtime']['stage_timeout_seconds']=.2
    with pytest.raises(subprocess.TimeoutExpired):
        launch([sys.executable,'-c','import time; time.sleep(60)'],cfg,'timeout-test')
    receipt=json.loads((tmp_path/'receipts/timeout-test.json').read_text())
    assert receipt['status']=='interrupted'

def test_cli_plan_does_not_create_output(tmp_path):
    path=config_file(tmp_path,{'work_dir':'not-created'})
    result=subprocess.run([sys.executable,str(ROOT/'deploy.py'),'plan','--config',str(path)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert not (tmp_path/'not-created').exists()


def test_catalog_csv_quoted_fields():
    import run
    from comob_v2.catalog.trellis import DEFAULT_CAPS, _decode_record

    record = b'asset,"a,b","two ""quotes""",'
    assert _decode_record(record, DEFAULT_CAPS) == (b'asset', b'a,b', b'two "quotes"', b'')


def test_catalog_csv_rejects_invalid_records():
    import run
    from dataclasses import replace
    from comob_v2.catalog.trellis import DEFAULT_CAPS, _decode_record
    from comob_v2.contracts.errors import ContractError

    with pytest.raises(ContractError, match="unclosed_quote"):
        _decode_record(b'"unterminated', DEFAULT_CAPS)
    with pytest.raises(ContractError, match="field_byte_cap"):
        _decode_record(b'abcd', replace(DEFAULT_CAPS, csv_field_bytes=3))
