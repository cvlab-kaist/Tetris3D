from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .config import ROOT, load, effective_render

STAGES = ('prepare','tag','interaction-pool','generate','prepare-render','render','seal','verify','training-view','inference-input','tetris-check')

def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)

def environment(config):
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OPENCV_IO_ENABLE_OPENEXR='1',
        COMOB_COLLISION_CACHE_ROOT=config['runtime']['collision_cache'] or str(Path(config['work_dir'])/'collision-cache'),
        COMOB_BAKE_PYTHON=config['runtime']['engine_python'],
        COMOB_V2_SRC=str(ROOT/'vendor/comob-v2/src'),COMOB_V3_SRC=str(ROOT/'vendor/comob-v3/src'))
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in [ROOT,ROOT/'src',ROOT/'vendor/comob-v2/src',ROOT/'vendor/comob-v3/src',ROOT/'rendering'])
    # A different process imports each Tetris3D flavor; do not inherit a pixal3d tree.
    if config['runtime']['container_image']:
        env['BLENDER_CONTAINER_IMAGE']=config['runtime']['container_image']
        env['BLENDER_CONTAINER_MOUNTS']=os.pathsep.join(config['runtime']['container_mounts'])
        env['BLENDER_CONTAINER_CPUS']=str(config['runtime']['container_cpus'])
    else:env.pop('BLENDER_CONTAINER_IMAGE',None)
    return env

def launch(command, config, stage, env=None):
    work=Path(config['work_dir']);logs=work/'logs';logs.mkdir(parents=True,exist_ok=True)
    log=logs/(stage+'.log');started=time.time()
    with log.open('ab') as stream:
        proc=subprocess.Popen([str(x) for x in command],env=env or environment(config),
            cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=proc.wait(timeout=config['runtime']['stage_timeout_seconds'])
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            if stage=='render' and config['runtime']['container_image']:
                raw=(work/'raw').resolve();tag=raw.parent.name+'-'+hashlib.sha256(str(raw).encode()).hexdigest()[:10]
                for gpu in config['render']['gpus']:
                    subprocess.run(['docker','rm','-f',f'comob-render-{tag}-gpu{gpu}'],capture_output=True,timeout=30)
            write(work/'receipts'/f'{stage}.json',dict(stage=stage,status='interrupted',log=str(log),elapsed=time.time()-started))
            raise
    write(work/'receipts'/f'{stage}.json',dict(stage=stage,exit_code=code,log=str(log),elapsed=time.time()-started))
    print(f'{stage}: exit={code}; log={log}',flush=True)
    if code:
        raise RuntimeError(f'{stage} failed (exit {code}); see {log}')

def command(config, stage, resolved):
    work=Path(config['work_dir']);rt=config['runtime'];engine=rt['engine_python'];render=rt['render_python']
    pools=config['inputs']['pools'] or [str(work/'pool')]
    if stage=='prepare':
        if not config['inputs']['manifests']: raise ValueError('prepare needs inputs.manifests')
        args=[engine,ROOT/'run.py','prepare','--output',work/'pool']
        for path in config['inputs']['manifests']:args+=['--manifest',path]
        if config['inputs']['limit']:args+=['--limit',config['inputs']['limit']]
        for k,v in config['prepare'].items():args+=['--'+k.replace('_','-'),v]
        return args
    if stage=='tag':
        # Tagging shared supplied pools is an explicit separate action.
        if len(pools)!=1:raise ValueError('Tag one pool at a time; combine pools at generation')
        args=[engine,ROOT/'run.py','tag','--pool',pools[0]]
        for k in ['workers','task_timeout']:args+=['--'+k.replace('_','-'),config['tag'][k]]
        if config['tag']['config']:args+=['--tag-config',config['tag']['config']]
        return args
    if stage=='generate':
        if config['mode']=='object-only' and config['generation']['placement_policy']!='legacy':
            pools=[str(work/'interaction-pool')]
            if not (work/'interaction-pool/tag-summary.json').exists():
                raise ValueError('Run interaction-pool first to resolve measured region samples and collision geometry')
        args=[engine,ROOT/'run.py','generate','--mode',config['mode'],'--output',work/'generation']
        for path in pools:args+=['--pool',path]
        for name in config['generation']['interactions']:args+=['--interaction',name]
        for k,v in config['generation'].items():
            if k=='interactions':continue
            if isinstance(v,bool):
                if v:args+=['--'+k.replace('_','-')]
            else:args+=['--'+k.replace('_','-'),v]
        args+=['--sim-seconds',config['simulation']['seconds'],'--timestep',config['simulation']['timestep'],
               '--quiet-seconds',config['simulation']['quiet_seconds']]
        return args
    if stage=='render':
        if effective_render(config)['rendering']['pipeline']=='fast_raster_v1' and not rt['container_image']:
            raise ValueError('fast_raster_v1 needs runtime.container_image for reliable per-GPU EEVEE pinning; see README.md')
        return [render,ROOT/'rendering/tools/render_comob_smoke.py','--config',work/'raw/render_config.json',
                '--corpus-root',work/'raw','--blender',rt['blender'],
                '--gpus',','.join(map(str,config['render']['gpus'])),'--per-gpu',config['render']['workers_per_gpu']]
    if stage=='tetris-check':
        release=config['tetris3d']['release']
        if not release:raise ValueError('tetris3d.release is required')
        args=[rt['tetris_python'],Path(release)/'inference.py','check',
            '--scene',work/'inference-input/scene.json','--plan',work/'inference-input/plan.json',
            '--output',work/'inference-check','--no-floor-estimation',
            '--depth-ratio',config['tetris3d']['depth_ratio'],'--border-px',config['tetris3d']['border_px']]
        args+=['--reliable-depth' if config['tetris3d']['reliable_depth'] else '--no-reliable-depth']
        return args
    return [engine if stage in ('prepare-render','interaction-pool') else render,ROOT/'deploy_worker.py',stage,'--config',resolved]

def main(argv=None):
    p=argparse.ArgumentParser(description='Portable CoMoB → Tetris3D raw dataset pipeline',allow_abbrev=False)
    p.add_argument('stage',choices=('plan','doctor','run',*STAGES))
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--set',action='append',default=[],metavar='SECTION.KEY=JSON_VALUE')
    p.add_argument('--mode',choices=('primitive','object-only'));p.add_argument('--pool',action='append')
    p.add_argument('--manifest',action='append');p.add_argument('--output')
    p.add_argument('--workers',type=int);p.add_argument('--sim-seconds',type=float)
    p.add_argument('--seed',type=int);p.add_argument('--scenes-per-interaction',type=int)
    p.add_argument('--gpus',help='comma-separated physical GPU IDs');p.add_argument('--workers-per-gpu',type=int)
    p.add_argument('--stages',default='prepare,tag,interaction-pool,generate,prepare-render,render,seal,verify,training-view',help='run only: comma separated stages')
    args=p.parse_args(argv)
    try:
        cfg=load(args.config,args.set,{'mode':args.mode,'inputs.pools':args.pool,'inputs.manifests':args.manifest,
            'work_dir':args.output,'generation.workers':args.workers,'simulation.seconds':args.sim_seconds,
            'generation.seed':args.seed,'generation.scenes_per_interaction':args.scenes_per_interaction,
            'render.gpus':[int(x) for x in args.gpus.split(',')] if args.gpus else None,
            'render.workers_per_gpu':args.workers_per_gpu})
        stages=args.stages.split(',') if args.stage=='run' else [args.stage]
        if args.stage=='run':
            if any(x not in STAGES for x in stages):raise ValueError('Unknown stage in --stages')
            if not cfg['inputs']['manifests']:stages=[x for x in stages if x not in ('prepare','tag')]
            if not cfg['tag']['enabled']:stages=[x for x in stages if x!='tag']
            if cfg['mode']=='primitive':stages=[x for x in stages if x!='interaction-pool']
        if args.stage=='plan':
            print(json.dumps({'configuration':cfg,'render_configuration':effective_render(cfg)},indent=2));return 0
        if args.stage=='doctor':
            rows=[]
            for key in ['engine_python','render_python','tetris_python','blender']:
                path=cfg['runtime'][key];rows.append({'runtime':key,'path':path,'exists':Path(path).is_file()})
            for key in ['pools','manifests']:
                rows.extend({'input':key,'path':path,'exists':Path(path).exists()} for path in cfg['inputs'][key])
            print(json.dumps(rows,indent=2));return 0 if all(r['exists'] for r in rows) else 1
        work=Path(cfg['work_dir']);work.mkdir(parents=True,exist_ok=True)
        with (work/'.deployment.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            resolved=work/'resolved-config.json';write(resolved,cfg)
            for stage in stages:
                launch(command(cfg,stage,resolved),cfg,stage)
        return 0
    except (ValueError,OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 1
    except KeyboardInterrupt:
        return 130
