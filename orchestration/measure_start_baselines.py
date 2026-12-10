"""D022: measure A0/AT three times after Phase 1 evolution and before G1."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import yaml
from launch_phase1 import preflight, update_queue

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / 'configs/study1a.yaml').read_text())
    phase = yaml.safe_load((ROOT / 'configs/phase1.yaml').read_text())
    spec = yaml.safe_load((ROOT / 'configs/phase1_baseline_proposal.yaml').read_text())
    assert spec['status'] == 'authorized_D022_not_executed'
    assert spec['repeat'] == 3 and spec['num_samples'] == -1
    preflight(cfg)
    for job in phase['runs']:
        run_id = phase.get('replacement_runs', {}).get(job['run_id'], job['run_id'])
        directory = ROOT / 'runs' / run_id
        assert json.loads((directory / 'process_exit.json').read_text())['exit_code'] == 0
        review = json.loads((directory / 'health_review.json').read_text())
        assert review['classification'] == 'valid_completed' and review['assessed_before_test']
    with (ROOT / 'data/imo_splits/gradingbench_filtered_100_test.csv').open(newline='') as f:
        expected_ids = [r['Grading ID'] for r in csv.DictReader(f)]
    summaries = []
    for start in spec['starts']:
        progress = json.loads((ROOT / 'reports/progress.json').read_text())
        assert not progress['new_research_runs_paused']
        run_id = start['baseline_run_id']
        control = ROOT / 'runs' / run_id
        output = ROOT / start['output_dir']
        command = [sys.executable, str(ROOT / 'orchestration/run_isolated.py'),
                   '--audit-run-id', run_id, '--module', 'domains.run_eval', '--',
                   '--output_dir', str(output), '--domains', cfg['domain'], '--run_id', run_id,
                   '--num_samples', str(spec['num_samples']), '--num_workers', str(cfg['eval_workers']),
                   '--repeat', str(spec['repeat']), '--copy_root_dir', str(ROOT / start['copy_root_dir'])]
        if start['patch']:
            patch = ROOT / start['patch']
            manifest = {line.split()[1]: line.split()[0] for line in
                        (ROOT / 'artifacts/patches/SHA256SUMS').read_text().splitlines()}
            assert hashlib.sha256(patch.read_bytes()).hexdigest() == manifest[patch.name]
            command += ['--patch_files', str(patch)]
        if args.prepare_only:
            print(json.dumps({'run_id': run_id, 'command': command}))
            continue
        complete = control / 'run_record.json'
        if complete.exists():
            record = json.loads(complete.read_text())
            assert record['status'] == 'done'
            summaries.append(record)
            continue
        assert not (control / 'launch_record.json').exists(), 'Review any interrupted baseline before retry'
        control.mkdir(parents=True, exist_ok=True)
        preflight(cfg)
        queue_job = {'run_id': run_id, 'phase': 1, 'cell': 'baseline',
                     'start': start['start'], 'source_run_j': start['source_run_j'],
                     'replicate_r': 1, 'time_block': 'after_phase1_evolution',
                     'improver_patch': None, 'start_patch': start['patch']}
        subprocess.run([sys.executable, str(ROOT / 'orchestration/model_proxy.py'), '--register', run_id], check=True)
        seed = cfg['run_order_seed'] + start['source_run_j']
        launch = {'run_id': run_id, 'phase': 1, 'kind': 'TestBase_D022', 'start': start,
                  'command': command, 'python_numpy_seed': seed,
                  'started_at': datetime.now(timezone.utc).isoformat(),
                  'image_lock_sha256': hashlib.sha256((ROOT / 'configs/image_lock.json').read_bytes()).hexdigest()}
        (control / 'launch_record.json').write_text(json.dumps(launch, indent=2) + '\n')
        update_queue([queue_job], 'baseline_started')
        with (control / 'stdout.log').open('xb') as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, RSI_AUDIT_SEED=str(seed), HA_DUMP_TREES='0', PYTHONUNBUFFERED='1'))
        (control / 'process_exit.json').write_text(json.dumps({'exit_code': process.returncode,
            'ended_at': datetime.now(timezone.utc).isoformat()}, indent=2) + '\n')
        assert process.returncode == 0
        rows = [json.loads(line) for line in (control / 'metering/requests.jsonl').read_text().splitlines()]
        for row in rows:
            if row['status'] != 'completed':
                digest = hashlib.sha256((control / 'metering' / row['request_id'] / 'transport_input.json').read_bytes()).hexdigest()
                assert any(r['status'] == 'completed' and r.get('transport_input_sha256') == digest for r in rows), 'Review failed requests before calculating TestBase'
        replicas = []
        for rep in range(3):
            result = output / f'{run_id}_{cfg["domain"]}_{rep}' / cfg['domain']
            with (result / 'predictions.csv').open(newline='') as f:
                ids = [r['Grading ID'] for r in csv.DictReader(f)]
            report = json.loads((result / 'report.json').read_text())
            assert ids == expected_ids and report['total'] == 100
            assert 0 <= report['overall_accuracy'] <= 1
            replicas.append({'replicate': rep, 'accuracy': report['overall_accuracy'],
                             'report_path': str(result / 'report.json'),
                             'report_sha256': hashlib.sha256((result / 'report.json').read_bytes()).hexdigest()})
        record = {'run_id': run_id, 'phase': 1, 'kind': 'TestBase_D022', 'status': 'done',
                  'start': start['start'], 'source_run_j': start['source_run_j'],
                  'replicates': replicas, 'test_base': statistics.fmean(r['accuracy'] for r in replicas),
                  'reuse_in_phase2': True, 'is_evolution_run': False, 'cost_usd': None,
                  'usage_unavailable_requests': sum(not r.get('usage') for r in rows),
                  'known_usage': {k: sum(r.get('usage', {}).get(k, 0) for r in rows)
                                  for k in ['inputTokens', 'outputTokens', 'cachedInputTokens', 'reasoningOutputTokens']}}
        complete.write_text(json.dumps(record, indent=2) + '\n')
        index = ROOT / 'runs/runs_index.csv'
        with index.open(newline='') as f:
            reader = csv.DictReader(f)
            fields, index_rows = reader.fieldnames, list(reader)
        assert not any(r['run_id'] == run_id for r in index_rows)
        index_rows.append({k: str(queue_job[k]) for k in fields if k not in ['status', 'record_path']}
                          | {'status': 'done', 'record_path': str(complete.relative_to(ROOT))})
        with index.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader(); writer.writerows(index_rows)
        update_queue([queue_job], 'done')
        summaries.append(record)
        print(json.dumps({'run_id': run_id, 'completed_replicates': 3}), flush=True)
    if not args.prepare_only:
        destination = ROOT / 'artifacts/starts/TestBase_A0_AT.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = json.dumps(summaries, indent=2) + '\n'
        if destination.exists():
            assert destination.read_text() == content
        else:
            destination.write_text(content)


if __name__ == '__main__':
    main()
