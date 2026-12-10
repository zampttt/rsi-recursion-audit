"""Launch one Phase 0 task exclusively from study/diagnostic config."""
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]


def queue_status(run_id,job,status):
    path=ROOT/'runs/run_queue.csv'
    with path.open(newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    rows=[row for row in rows if row['run_id']!=run_id]
    rows.append({'run_id':run_id,'phase':'0','cell':'diagnostic','start':'diagnostic',
        'source_run_j':'1' if job.get('improver_patch') else '0','replicate_r':'1',
        'time_block':'phase0','improver_patch':job.get('improver_patch') or 'empty',
        'start_patch':job.get('start_patch') or 'empty','status':status})
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('task');parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    cfg=yaml.safe_load((ROOT/'configs/study1a.yaml').read_text())
    phase=yaml.safe_load((ROOT/'configs/phase0.yaml').read_text())
    source=ROOT/'external/HyperAgents'
    from training_view import validated_source
    training_source=validated_source()
    pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
    assert pin==cfg['code_commit'],'Upstream commit changed'
    branch=subprocess.check_output(['git','symbolic-ref','--short','HEAD'],cwd=source,text=True).strip()
    assert branch==cfg['runtime_checkout_branch'],'Approved named checkout changed'
    assert not (source/'proofgrader_repo/.git').exists(),'Prepared dependency contains nested Git metadata again'
    changed=subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=source,text=True).splitlines()
    assert changed==['generate_loop.py'],'Unexpected upstream tracked changes'
    actual_diff=subprocess.check_output(['git','diff','HEAD','--','generate_loop.py'],cwd=source)
    assert actual_diff==(ROOT/'artifacts/orchestration/dual_patch.diff').read_bytes(),'Orchestration diff changed'
    for line in (ROOT/'data/imo_splits/SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        filename=Path(name).name
        for path in [ROOT/'data/imo_splits'/filename,source/'domains/imo'/filename]:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,'Frozen split changed: '+str(path)
    initial=args.task=='initial'
    job=phase['initial_evaluation'] if initial else next(x for x in phase['diagnostics'] if x['run_id']==args.task)
    run_id=job['run_id'];directory=ROOT/'runs'/run_id
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'launch_record.json').exists():raise FileExistsError('Run already launched; inspect before retry')
    command=[sys.executable,str(ROOT/'orchestration/run_isolated.py'),
             '--audit-run-id',run_id,'--module','audit_initial_eval' if initial else 'generate_loop','--']
    patch_records=[]
    if not initial:
        command+=['--run_id',run_id,'--domains',cfg['domain'],'--max_generation',str(job['max_generation']),
            '--run_baseline',cfg['run_baseline'],'--parent_selection',cfg['parent_selection'],
            '--eval_workers',str(cfg['eval_workers']),'--eval_samples',*[str(x) for x in cfg['eval_samples']],
            '--optimize_option',cfg['optimize_option'],'--output_dir_parent',str(directory/'raw')]
        assert cfg['eval_test'] is False and cfg['skip_staged_eval'] is False and cfg['edit_select_parent'] is False
        manifest={line.split()[1]:line.split()[0] for line in (ROOT/'artifacts/patches/SHA256SUMS').read_text().splitlines()}
        for role in ['improver_patch','start_patch']:
            if job[role]:
                path=ROOT/job[role];sha=hashlib.sha256(path.read_bytes()).hexdigest()
                assert manifest[path.name]==sha
                patch_records.append({'role':role,'path':str(path),'sha256':sha})
        if job['route']=='legacy':
            assert job['improver_patch']==job['start_patch']
            if job['improver_patch']:command+=['--meta_patch_files',str(ROOT/job['improver_patch'])]
        else:
            for role,flag in [('improver_patch','--improver_patch_files'),('start_patch','--start_patch_files')]:
                command.append(flag)
                if job[role]:command.append(str(ROOT/job[role]))
    retry=re.fullmatch(r'(.+)-rerun([12])',run_id)
    if job.get('seed_from_run_id'):
        original=json.loads((ROOT/'runs'/job['seed_from_run_id']/'launch_record.json').read_text())
        seed=original['python_numpy_seed']
    elif retry:
        original=json.loads((ROOT/'runs'/retry.group(1)/'launch_record.json').read_text())
        seed=original['python_numpy_seed']
    else:
        if re.search(r'-rerun\d+$',run_id):raise ValueError('At most two infrastructure reruns are allowed')
        seed=secrets.randbits(32)
    record={'run_id':run_id,'phase':0,'excluded_from_analysis':True,
            'training_source':str(training_source),'validation_round':phase['validation_round'],
            'seed_from_run_id':job.get('seed_from_run_id'),
            'training_view_sha256':hashlib.sha256((ROOT/'configs/training_view.json').read_bytes()).hexdigest(),
            'command':command,'patches':patch_records,'python_numpy_seed':seed,
            'dump_trees':job.get('dump_trees',False),
            'upstream_commit':pin,'checkout_branch':branch,
            'orchestration_sha256':hashlib.sha256(actual_diff).hexdigest(),
            'study_config_sha256':hashlib.sha256((ROOT/'configs/study1a.yaml').read_bytes()).hexdigest(),
            'phase0_config_sha256':hashlib.sha256((ROOT/'configs/phase0.yaml').read_bytes()).hexdigest()}
    if retry:record.update(rerun_of=retry.group(1),rerun_index=int(retry.group(2)))
    record['audit_code_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in [
        'orchestration/launch_phase0.py','orchestration/run_isolated.py','orchestration/training_view.py',
        'orchestration/audit_initial_eval.py','orchestration/model_proxy.py',
        'orchestration/codex_backend.py','orchestration/container_meter/sitecustomize.py']}
    if args.prepare_only:
        (directory/'prepared_launch.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(record));return
    record['image_lock_sha256']=hashlib.sha256((ROOT/'configs/image_lock.json').read_bytes()).hexdigest()
    subprocess.run([sys.executable,str(ROOT/'orchestration/model_proxy.py'),'--register',run_id],check=True)
    record['started_at']=datetime.now(timezone.utc).isoformat()
    (directory/'launch_record.json').write_text(json.dumps(record,indent=2)+'\n')
    queue_status(run_id,job,'started')
    env=dict(os.environ,RSI_AUDIT_SEED=str(seed),HA_DUMP_TREES='1' if record['dump_trees'] else '0',PYTHONUNBUFFERED='1')
    with (directory/'stdout.log').open('xb') as log:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    (directory/'process_exit.json').write_text(json.dumps({'exit_code':result.returncode,
        'ended_at':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
    queue_status(run_id,job,'completed_pending_audit' if result.returncode==0 else 'failed')
    raise SystemExit(result.returncode)


if __name__=='__main__':main()
