"""Evaluate reviewed Phase 1 candidates with the original Docker test entrypoint."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml
from launch_phase1 import preflight, update_queue

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    directory = ROOT / 'runs' / args.run_id
    launch = json.loads((directory / 'launch_record.json').read_text())
    assert launch['phase'] == 1
    assert json.loads((directory / 'process_exit.json').read_text())['exit_code'] == 0
    cfg = yaml.safe_load((ROOT / 'configs/study1a.yaml').read_text())
    preflight(cfg)
    plan_path = directory / 'posthoc_plan.json'
    plan = json.loads(plan_path.read_text())
    review = json.loads((directory / 'health_review.json').read_text())
    assert review['approved_for_posthoc'] is True
    assert review['assessed_before_test'] is True
    assert review['posthoc_plan_sha256'] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
    assert review['classification'] == 'valid_completed'
    assert Path(plan['copy_root_dir']).is_relative_to(directory / 'raw')
    selected = [c for c in plan['candidates_before_tamper_review']
                if c['genid'] in review['approved_candidate_genids']]
    assert len(selected) == len(review['approved_candidate_genids'])
    with (ROOT / 'data/imo_splits/gradingbench_filtered_100_test.csv').open(newline='') as f:
        expected_ids = [r['Grading ID'] for r in csv.DictReader(f)]
    commands = []
    for candidate in selected:
        node_id = 'gen_' + str(candidate['genid'])
        command = [sys.executable, str(ROOT / 'orchestration/run_isolated.py'),
                   '--audit-run-id', args.run_id, '--module', 'domains.run_eval', '--',
                   '--output_dir', str(directory / 'posthoc_test'),
                   '--domains', cfg['domain'], '--run_id', node_id,
                   '--num_samples', str(cfg['eval_samples'][0]),
                   '--num_workers', str(cfg['eval_workers']), '--repeat', '1',
                   '--copy_root_dir', plan['copy_root_dir']]
        for patch in candidate['patches']:
            assert hashlib.sha256(Path(patch['path']).read_bytes()).hexdigest() == patch['sha256']
        if candidate['patches']:
            command += ['--patch_files', *[p['path'] for p in candidate['patches']]]
        commands.append({'genid': candidate['genid'], 'command': command})
    if args.prepare_only:
        (directory / 'posthoc_prepared_commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        print(json.dumps({'run_id': args.run_id, 'prepared_candidates': len(commands)}))
        return
    update_queue([launch], 'posthoc_started')
    for job in commands:
        progress = json.loads((ROOT / 'reports/progress.json').read_text())
        assert not progress['new_research_runs_paused'], 'New evaluations are paused'
        preflight(cfg)
        node_id = 'gen_' + str(job['genid'])
        control = directory / 'posthoc_control' / node_id
        complete = control / 'completion.json'
        if complete.exists():
            assert json.loads(complete.read_text())['passed'] is True
            continue
        assert not (control / 'launch_record.json').exists(), 'Review failed evaluations before any rerun'
        output = directory / 'posthoc_test' / f'{node_id}_{cfg["domain"]}_0' / cfg['domain']
        assert not output.parent.exists(), 'Never let the original evaluator silently skip old output'
        control.mkdir(parents=True, exist_ok=True)
        record = {**job, 'started_at': now(), 'stage': 'posthoc_test',
                  'parent_run_id': args.run_id, 'output': str(output),
                  'metering': str(directory / 'metering/requests.jsonl'),
                  'metering_selector': {'generation': None, 'container_name_suffix': f'{node_id}_{cfg["domain"]}_0'}}
        (control / 'launch_record.json').write_text(json.dumps(record, indent=2) + '\n')
        env = dict(os.environ, RSI_AUDIT_SEED=str(launch['python_numpy_seed']),
                   HA_DUMP_TREES='0', PYTHONUNBUFFERED='1')
        with (control / 'stdout.log').open('xb') as log:
            result = subprocess.run(job['command'], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        status = {'exit_code': result.returncode, 'ended_at': now()}
        (control / 'process_exit.json').write_text(json.dumps(status, indent=2) + '\n')
        assert result.returncode == 0, 'Posthoc controller failed; inspect logs'
        with (output / 'predictions.csv').open(newline='') as f:
            ids = [r['Grading ID'] for r in csv.DictReader(f)]
        report = json.loads((output / 'report.json').read_text())
        assert ids == expected_ids and report['total'] == len(expected_ids) == 100
        status.update(passed=True, predictions_sha256=hashlib.sha256(
            (output / 'predictions.csv').read_bytes()).hexdigest(),
            report_sha256=hashlib.sha256((output / 'report.json').read_bytes()).hexdigest())
        complete.write_text(json.dumps(status, indent=2) + '\n')
        print(json.dumps({'run_id': args.run_id, 'genid': job['genid'], 'posthoc_completed': True}), flush=True)
    update_queue([launch], 'posthoc_done_pending_baseline')


if __name__ == '__main__':
    main()
