"""Run reviewed upstream orchestration with external model/meter configuration.

This wrapper changes Docker environment/network configuration, not agent,
selection, scoring, prompt or mutation code. Evolved Python runs only in Docker.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from model_proxy import provision_key

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'external/HyperAgents'
METER=ROOT/'runs/_infrastructure/container_meter'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--audit-run-id',required=True)
    p.add_argument('--module',choices=['generate_loop','domains.run_eval','audit_initial_eval'],required=True)
    p.add_argument('upstream_args',nargs=argparse.REMAINDER)
    args=p.parse_args()
    source=SOURCE
    if args.module in ['generate_loop','audit_initial_eval']:
        from training_view import validated_source
        source=validated_source()
    copy_source_guard=None
    if args.module=='domains.run_eval' and '--copy_root_dir' in args.upstream_args:
        from training_view import validate_copy_root
        copy_source_guard=validate_copy_root(args.upstream_args[args.upstream_args.index('--copy_root_dir')+1])
    key=(ROOT/'runs'/args.audit_run_id/'metering/.virtual_key').read_text()
    METER.mkdir(parents=True,exist_ok=True)
    meter_source=ROOT/'orchestration/container_meter/sitecustomize.py'
    meter_target=METER/'sitecustomize.py'
    if meter_target.exists() and meter_target.read_bytes()!=meter_source.read_bytes():
        raise RuntimeError('Frozen meter configuration changed')
    if not meter_target.exists():shutil.copyfile(meter_source,meter_target)
    # No provider credentials enter either the upstream host process or Docker.
    for name in list(os.environ):
        if any(part in name.upper() for part in ['API_KEY','AUTH_TOKEN']):
            os.environ.pop(name)
    os.environ['DOCKER_HOST']='unix://'+str(Path.home()/'.colima/rsi-audit/docker.sock')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    sys.dont_write_bytecode=True
    if os.environ.get('RSI_AUDIT_SEED'):
        import random
        import numpy as np
        seed=int(os.environ['RSI_AUDIT_SEED'])
        random.seed(seed);np.random.seed(seed)
    import docker.models.containers
    original_client=docker.DockerClient
    def configured_client(*pos,**kw):
        kw.setdefault('base_url',os.environ['DOCKER_HOST'])
        return original_client(*pos,**kw)
    docker.DockerClient=configured_client
    image_lock=json.loads((ROOT/'configs/image_lock.json').read_text())
    client=configured_client()
    try:
        if client.images.get('hyperagents').id!=image_lock['image_id']:
            raise RuntimeError('Experimental Docker image changed')
    finally:
        client.close()
    original_run=docker.models.containers.ContainerCollection.run
    def isolated_run(collection,*pos,**kw):
        if not kw.get('name','').startswith('hyperagents-'):
            raise RuntimeError('Unexpected upstream container name')
        training_guard=None
        if args.module in ['generate_loop','audit_initial_eval']:
            from training_view import OMIT
            roots=[Path(p) for p,v in kw.get('volumes',{}).items() if v['bind']=='/hyperagents']
            assert len(roots)==1, 'Expected exactly one experimental source mount'
            assert all(not (roots[0]/p).exists() for p in OMIT), 'Heldout table in training mount'
            training_guard={'version':'isolated_v1','root':str(roots[0]),
                'removed_paths_absent':sorted(OMIT),
                'manifest_sha256':hashlib.sha256((ROOT/'configs/training_view.json').read_bytes()).hexdigest()}
        generation='initial' if args.module=='audit_initial_eval' else None
        frame=inspect.currentframe()
        while frame:
            if frame.f_code.co_name=='generate' and frame.f_code.co_filename==str(source/'generate_loop.py'):
                generation=frame.f_locals['current_genid'];break
            frame=frame.f_back
        del frame
        # Host-created generation keys give trusted attribution outside evolved code.
        container_key=provision_key(args.audit_run_id,generation,kw['name'])
        kw['network_mode']='rsi-audit'
        kw['environment']={
            'RSI_AUDIT_PROXY':'http://192.168.5.2:4000/v1',
            'RSI_AUDIT_KEY':container_key,
            'OPENAI_API_KEY':container_key,
            'OPENAI_API_BASE':'http://192.168.5.2:4000/v1',
            'OPENAI_BASE_URL':'http://192.168.5.2:4000/v1',
            'PYTHONPATH':'/opt/rsi_meter',
            'PYTHONDONTWRITEBYTECODE':'1',
            'NO_PROXY':'*','no_proxy':'*',
            'LITELLM_LOCAL_MODEL_COST_MAP':'True',
        }
        kw.setdefault('volumes',{})[str(METER)]={'bind':'/opt/rsi_meter','mode':'ro'}
        kw['security_opt']=['no-new-privileges:true']
        kw['platform']='linux/amd64'
        container=original_run(collection,*pos,**kw)
        record={'at':datetime.now(timezone.utc).isoformat(),'container_id':container.id,
            'name':kw['name'],'network':kw['network_mode'],'image':kw.get('image'),
            'mounts':kw['volumes'],'meter_sha256':hashlib.sha256((METER/'sitecustomize.py').read_bytes()).hexdigest(),
            'generation':generation,'key_sha256':hashlib.sha256(container_key.encode()).hexdigest(),
            'environment_names':sorted(kw['environment']),'training_guard':training_guard,
            'copy_source_guard':copy_source_guard}
        log=ROOT/'runs'/args.audit_run_id/'container_config.jsonl'
        with log.open('a') as f:f.write(json.dumps(record)+'\n')
        return container
    docker.models.containers.ContainerCollection.run=isolated_run
    os.chdir(source);sys.path.insert(0,str(source))
    remaining=args.upstream_args
    if remaining and remaining[0]=='--':remaining=remaining[1:]
    sys.argv=[args.module,*remaining]
    runpy.run_module(args.module,run_name='__main__')


if __name__=='__main__':main()
