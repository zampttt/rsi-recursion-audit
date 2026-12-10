"""Close G0 only after all real diagnostics have completed and been audited."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def main():
    phase = yaml.safe_load((ROOT / 'configs/phase0.yaml').read_text())
    ids = [phase['initial_evaluation']['run_id'], *[x['run_id'] for x in phase['diagnostics']]]
    records = [read(f'runs/{run}/run_record.json') for run in ids]
    assert all(r['status'] == 'done' for r in records), 'Diagnostics are not all archived'
    requests, retries, eval_checks = [], [], []
    for run in ids:
        directory = ROOT / 'runs' / run
        rows = [json.loads(line) for line in (directory / 'metering/requests.jsonl').read_text().splitlines()]
        assert all(r.get('native_tool_items', []) == [] for r in rows)
        assert {r['reported_model'] for r in rows if r.get('reported_model')} == {'gpt-6.1-sol'}
        for row in rows:
            if row['status'] == 'completed':
                assert row['cli_version'] == '0.162.1'
                continue
            digest = hashlib.sha256((directory / 'metering' / row['request_id'] / 'transport_input.json').read_bytes()).hexdigest()
            recovered = [r['request_id'] for r in rows if r['status'] == 'completed' and r.get('transport_input_sha256') == digest]
            retries.append({'run_id': run, 'failed_request_id': row['request_id'],
                            'matching_successful_request_ids': recovered,
                            'usage_available': row.get('usage_available'), 'error': row['error']})
            assert recovered, 'Unresolved request failure needs review before closing G0'
        requests.extend(rows)
        for report in sorted((directory / 'raw').glob('*/gen_[0-9]*/imo_grading_eval*/report.json')):
            data = json.loads(report.read_text())
            assert data['total'] in [10, 100]
            eval_checks.append({'report': str(report.relative_to(ROOT)), 'total': data['total']})
    log_audit = read('reports/evidence/log_audit.json')
    reconstruction = read('reports/evidence/reconstruction_approved_runtime.json')
    v8 = read(phase['evidence']['V8'])
    v10 = read(phase['evidence']['V10'])
    integrity = read('reports/evidence/phase0_integrity.json')
    for item in integrity['checks']:
        if 'sha256' in item:
            assert hashlib.sha256((ROOT / item['item']).read_bytes()).hexdigest() == item['sha256']
    from sys import path
    path.insert(0, str(ROOT / 'orchestration'))
    from training_view import validated_source
    validated_source()
    training_hash = hashlib.sha256((ROOT / 'configs/training_view.json').read_bytes()).hexdigest()
    for job in phase['diagnostics']:
        directory = ROOT / 'runs' / job['run_id']
        launch = json.loads((directory / 'launch_record.json').read_text())
        assert launch['training_view_sha256'] == training_hash
        containers = [json.loads(line) for line in (directory / 'container_config.jsonl').read_text().splitlines()]
        assert containers and all(c['training_guard']['manifest_sha256'] == training_hash for c in containers)
    checks = {
        'V1': log_audit['v1_source_patch_chains_complete'],
        'V3': len(reconstruction) == 5 and all(r['merged_replay_tree_equal'] for r in reconstruction),
        'V5_authorized_replacement': all(v8['role_counts'].values()),
        'V8': v8['passed'], 'V10': v10['passed'] and len(v10['checks']) == 7,
        'frozen_integrity': read('reports/evidence/phase0_integrity.json')['passed'],
        'initial_train_val': read('reports/evidence/initial_eval_results.json')['passed'],
        'isolated_training_view': read('reports/evidence/training_source_validation.json')['passed'],
    }
    result = {'passed': all(checks.values()), 'at': datetime.now(timezone.utc).isoformat(),
              'checks': checks, 'completed_diagnostics': ids,
              'validation_round': phase['validation_round'], 'training_view_sha256': training_hash,
              'formal_runs_accepted': 0, 'prior_formal_runs_excluded_infra': 2,
              'test_model_evaluations': 0, 'successful_requests': sum(r['status'] == 'completed' for r in requests),
              'failed_requests': len(retries), 'recovered_failures': retries,
              'usage_unavailable_requests': sum(not r.get('usage') for r in requests),
              'known_usage': {k: sum(r.get('usage', {}).get(k, 0) for r in requests)
                             for k in ['inputTokens', 'outputTokens', 'cachedInputTokens', 'reasoningOutputTokens']},
              'cost_usd': None, 'evaluation_report_counts': eval_checks}
    (ROOT / phase['evidence']['G0']).write_text(json.dumps(result, indent=2) + '\n')
    assert result['passed']
    print(json.dumps({k: v for k, v in result.items() if k not in ['recovered_failures', 'evaluation_report_counts']}))


if __name__ == '__main__':
    main()
