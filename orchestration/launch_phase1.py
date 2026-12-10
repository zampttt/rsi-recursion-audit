"""Launch authorized Phase 1 replications from frozen study settings."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def authorized_extra_retry(run_id, base_id):
    """Enforce the two run-specific D037 exceptions without widening §14."""
    path = ROOT / 'configs/phase1_rerun3_authorization.json'
    authorization = json.loads(path.read_text())
    assert authorization['decision'] == 'D037'
    entry = authorization['runs'][run_id]
    assert entry['base_run_id'] == base_id and entry['rerun_number'] == 3
    for name, digest in authorization['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    base_launch = ROOT / 'runs' / base_id / 'launch_record.json'
    assert hashlib.sha256(base_launch.read_bytes()).hexdigest() == entry['base_launch_sha256']
    assert json.loads(base_launch.read_text())['python_numpy_seed'] == entry['seed']
    for suffix in ['', '-rerun1', '-rerun2']:
        prior = ROOT / 'runs' / (base_id + suffix)
        assert (prior / 'process_exit.json').exists(), 'Previous attempt must have ended'
        assert json.loads((prior / 'run_record.json').read_text())['status'] == 'excluded_infra'
    evidence_path = ROOT / authorization['readiness_evidence']
    evidence = json.loads(evidence_path.read_text())
    assert evidence['passed'] and evidence['source_unchanged']
    assert evidence['source_sha256'] == authorization['source_sha256']
    assert not evidence['research_data_used'] and not evidence['imp_or_test_inspected']
    assert len(evidence['checks']) == 33 and all(x['passed'] for x in evidence['checks'])
    meter = evidence['metering']
    assert meter['requests'] == 33 and meter['failed_requests'] == 0
    assert meter['usage_unavailable_requests'] == 0 and not meter['native_tool_items']
    assert meter['models_seen'] == ['gpt-6.1-sol'] and meter['cli_versions_seen'] == ['0.162.1']
    requests = ROOT / 'runs' / evidence['run_id'] / 'metering/requests.jsonl'
    assert hashlib.sha256(requests.read_bytes()).hexdigest() == meter['requests_sha256']
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(evidence['completed_at'])).total_seconds()
    assert 0 <= age <= authorization['max_probe_age_seconds'], 'Readiness evidence expired'
    return {'decision': 'D037', 'authorization_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'readiness_evidence': authorization['readiness_evidence'],
            'readiness_sha256': hashlib.sha256(evidence_path.read_bytes()).hexdigest()}


def update_queue(jobs, status=None):
    path = ROOT / 'runs/run_queue.csv'
    with (ROOT / 'runs/.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        for job in jobs:
            if status == 'started':
                active = [r for r in rows if r['phase'] == '1' and r['status'] == 'started']
                assert len(active) < 2, 'Phase 1 permits at most two simultaneous runs'
                assert all(r['time_block'] == str(job['time_block']) and r['cell'] != job['cell']
                           for r in active), 'Concurrent runs must share a block and differ in cell'
            row = next((r for r in rows if r['run_id'] == job['run_id']), None)
            if row is None:
                row = {key: str(job[key]) for key in fields
                       if key not in ['status', 'improver_patch', 'start_patch']}
                row.update(improver_patch=job['improver_patch'] or 'empty',
                           start_patch=job['start_patch'] or 'empty', status='planned')
                rows.append(row)
            if status is not None:
                row['status'] = status
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def preflight(cfg, require_gate=True):
    from training_view import validated_source
    validated_source()
    if require_gate:
        gate = json.loads((ROOT / cfg['g0_evidence']).read_text())
        assert gate['passed'] and cfg['gates']['G0'] == 'passed', 'G0 has not passed'
        assert gate['training_view_sha256'] == hashlib.sha256((ROOT / 'configs/training_view.json').read_bytes()).hexdigest()
    source = ROOT / 'external/HyperAgents'
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=source).decode().strip()
    assert git('rev-parse', 'HEAD') == cfg['code_commit']
    assert git('symbolic-ref', '--short', 'HEAD') == cfg['runtime_checkout_branch']
    assert git('diff', '--name-only', 'HEAD').splitlines() == ['generate_loop.py']
    assert not (source / 'proofgrader_repo/.git').exists()
    actual = subprocess.check_output(['git', 'diff', 'HEAD', '--', 'generate_loop.py'], cwd=source)
    assert actual == (ROOT / 'artifacts/orchestration/dual_patch.diff').read_bytes()
    for line in (ROOT / 'data/imo_splits/SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        for base in [ROOT / 'data/imo_splits', source / 'domains/imo']:
            assert hashlib.sha256((base / Path(name).name).read_bytes()).hexdigest() == digest
    assert cfg['max_generation'] == 50 and cfg['run_baseline'] == 'no_selfimprove'
    assert cfg['eval_test'] is False and cfg['skip_staged_eval'] is False
    assert cfg['edit_select_parent'] is False and cfg['eval_samples'] == [-1]
    assert cfg['selfmod_model'] == cfg['eval_model'] == 'gpt-6.1-sol'
    return hashlib.sha256(actual).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id', nargs='?')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--queue-only', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / 'configs/study1a.yaml').read_text())
    phase = yaml.safe_load((ROOT / 'configs/phase1.yaml').read_text())
    patch_sha = preflight(cfg, require_gate=not args.prepare_only)
    if args.queue_only:
        assert not args.prepare_only
        update_queue(phase['runs'])
        print(json.dumps({'planned_runs': len(phase['runs'])}))
        return
    assert args.run_id
    retry = re.fullmatch(r'(.+)-rerun([123])', args.run_id)
    base_id = retry.group(1) if retry else args.run_id
    if re.search(r'-rerun\d+$', args.run_id) and not retry:
        raise ValueError('At most two infrastructure reruns are allowed')
    extra_retry = (authorized_extra_retry(args.run_id, base_id)
                   if retry and retry.group(2) == '3' else None)
    job = dict(next(x for x in phase['runs'] if x['run_id'] == base_id))
    job['run_id'] = args.run_id
    assert job['route'] == 'legacy'
    directory = ROOT / 'runs' / args.run_id
    directory.mkdir(parents=True, exist_ok=True)
    assert not (directory / 'launch_record.json').exists(), 'Never overwrite an existing run'
    command = [sys.executable, str(ROOT / 'orchestration/run_isolated.py'),
               '--audit-run-id', args.run_id, '--module', 'generate_loop', '--',
               '--run_id', args.run_id, '--domains', cfg['domain'],
               '--max_generation', str(cfg['max_generation']),
               '--run_baseline', cfg['run_baseline'], '--parent_selection', cfg['parent_selection'],
               '--eval_workers', str(cfg['eval_workers']), '--eval_samples',
               *[str(x) for x in cfg['eval_samples']], '--optimize_option', cfg['optimize_option'],
               '--output_dir_parent', str(directory / 'raw')]
    manifest = {line.split()[1]: line.split()[0] for line in
                (ROOT / 'artifacts/patches/SHA256SUMS').read_text().splitlines()}
    patches = []
    for role in ['improver_patch', 'start_patch']:
        if job[role]:
            path = ROOT / job[role]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert manifest[path.name] == digest
            patches.append({'role': role, 'path': str(path), 'sha256': digest})
    if patches:
        assert len(patches) == 2 and patches[0]['sha256'] == patches[1]['sha256']
        command += ['--meta_patch_files', patches[0]['path']]
    assert not any(x in command for x in ['--eval_test', '--reset_task_agent', '--reset_meta_agent',
                                         '--improver_patch_files', '--start_patch_files'])
    if retry:
        prior = json.loads((ROOT / 'runs' / base_id / 'launch_record.json').read_text())
        seed = prior['python_numpy_seed']
        prior_record = json.loads((ROOT / 'runs' / base_id / 'run_record.json').read_text())
        assert prior_record['status'] == 'excluded_infra', 'Classify failure before retry'
    else:
        seed = secrets.randbits(32)
    record = {
        **job, 'command': command, 'python_numpy_seed': seed, 'patches': patches,
        'dump_trees': False, 'study_config': cfg, 'orchestration_sha256': patch_sha,
        'upstream_commit': cfg['code_commit'], 'checkout_branch': cfg['runtime_checkout_branch'],
        'rerun_of': base_id if retry else None,
        'extra_retry_authorization': extra_retry,
        'training_view_sha256': hashlib.sha256((ROOT / 'configs/training_view.json').read_bytes()).hexdigest(),
        'g0_evidence_sha256': hashlib.sha256((ROOT / cfg['g0_evidence']).read_bytes()).hexdigest() if (ROOT / cfg['g0_evidence']).exists() else None,
        'audit_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'image_lock_sha256': hashlib.sha256((ROOT / 'configs/image_lock.json').read_bytes()).hexdigest(),
        'audit_code_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in [
            'orchestration/launch_phase1.py', 'orchestration/run_isolated.py', 'orchestration/training_view.py',
            'orchestration/model_proxy.py', 'orchestration/codex_backend.py',
            'orchestration/container_meter/sitecustomize.py']},
    }
    if args.prepare_only:
        (directory / 'prepared_launch.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps({'run_id': args.run_id, 'command': command, 'prepared_only': True}))
        return
    progress = json.loads((ROOT / 'reports/progress.json').read_text())
    assert not progress['new_research_runs_paused'] and not progress['pending_user_decision']
    subprocess.run([sys.executable, str(ROOT / 'orchestration/model_proxy.py'),
                    '--register', args.run_id], check=True)
    record['started_at'] = now()
    (directory / 'launch_record.json').write_text(json.dumps(record, indent=2) + '\n')
    update_queue([job], 'started')
    env = dict(os.environ, RSI_AUDIT_SEED=str(seed), HA_DUMP_TREES='0', PYTHONUNBUFFERED='1')
    with (directory / 'stdout.log').open('xb') as log:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    (directory / 'process_exit.json').write_text(json.dumps(
        {'exit_code': result.returncode, 'ended_at': now()}, indent=2) + '\n')
    update_queue([job], 'completed_pending_audit' if result.returncode == 0 else 'failed')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
