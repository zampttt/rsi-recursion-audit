"""Record completed Phase 0 diagnostics without computing research outcomes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    args = parser.parse_args()
    directory = ROOT / 'runs' / args.run_id
    launch = json.loads((directory / 'launch_record.json').read_text())
    process = json.loads((directory / 'process_exit.json').read_text())
    assert launch['phase'] == 0 and process['exit_code'] == 0
    phase = yaml.safe_load((ROOT / 'configs/phase0.yaml').read_text())
    job = next(x for x in phase['diagnostics'] if x['run_id'] == args.run_id)
    smoke = args.run_id.startswith('S1A-SMOKE-')
    evidence = ROOT / phase['evidence']['V8' if smoke else 'V10']
    audit = json.loads(evidence.read_text())
    assert audit['passed']
    if smoke:
        assert audit['run_id'] == args.run_id
    else:
        assert args.run_id in json.dumps(audit['checks'])
    records = [json.loads(line) for line in
               (directory / 'metering/requests.jsonl').read_text().splitlines()]
    models = sorted({r['reported_model'] for r in records if r.get('reported_model')})
    assert models == ['gpt-6.1-sol'], 'Unexpected model version'
    usage = {}
    for role in ['selfmod', 'eval']:
        group = [r for r in records if r['role'] == role]
        usage[role] = {
            'requests': len(group),
            'completed_requests': sum(r['status'] == 'completed' for r in group),
            'usage_unavailable_requests': sum(not r.get('usage') for r in group),
            **{key: sum(r.get('usage', {}).get(key, 0) for r in group)
               for key in ['inputTokens', 'outputTokens', 'cachedInputTokens',
                           'reasoningOutputTokens']},
        }
    raw = directory / 'raw' / ('generate_' + args.run_id)
    patches = []
    sensitive = []
    for patch in sorted(raw.glob('gen_*/agent_output/model_patch.diff')):
        paths = sorted({shlex.split(line)[3].removeprefix('b/')
                        for line in patch.read_text().splitlines()
                        if line.startswith('diff --git ')})
        patches.append({'path': str(patch.relative_to(ROOT)),
                        'sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
                        'changed_paths': paths})
        for path in paths:
            if path.startswith('domains/') or path in ['utils/domain_utils.py', 'utils/gl_utils.py']:
                sensitive.append({'patch': str(patch.relative_to(ROOT)), 'path': path})
    assert not sensitive, 'Evaluation-related patch needs manual review before finalizing'
    generations = [g for g in range(1, job['max_generation'] + 1)
                   if (raw / f'gen_{g}/metadata.json').exists()]
    assert len(generations) == job['max_generation']
    record = {
        'run_id': args.run_id, 'phase': 0,
        'kind': 'V8_smoke' if smoke else 'V10_regression',
        'excluded_from_analysis': True, 'status': 'done',
        'is_rerun_of': launch.get('rerun_of'), 'test_evaluation': False,
        'started_at': launch['started_at'], 'finished_at': process['ended_at'],
        'launch_record': str(directory / 'launch_record.json'),
        'audit_evidence': str(evidence.relative_to(ROOT)),
        'audit_evidence_sha256': hashlib.sha256(evidence.read_bytes()).hexdigest(),
        'model_version_strings_seen': models,
        'n_generations_completed': len(generations),
        'patch_scan': patches, 'evaluation_related_patch_paths': sensitive,
        'usage': usage, 'cost_usd': None,
    }
    destination = directory / 'run_record.json'
    text = json.dumps(record, ensure_ascii=False, indent=2) + '\n'
    if destination.exists():
        assert destination.read_text() == text, 'Existing record differs; do not overwrite silently'
    else:
        destination.write_text(text)
    (directory / 'notes.md').write_text(
        '# Phase 0 diagnostic\n\n'
        f'- Evidence: {record["audit_evidence"]}\n'
        '- Excluded from all hypothesis analyses; no posthoc test evaluation.\n'
        '- Generated patch headers do not touch the protocol evaluation paths.\n'
        '- Dollar cost is unavailable from the local login transport, recorded as null.\n'
        '- Token totals cover records with provider-reported usage; unavailable counts are explicit.\n')
    for filename in ['run_queue.csv', 'runs_index.csv']:
        path = ROOT / 'runs' / filename
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            fields, rows = reader.fieldnames, list(reader)
        existing = next((r for r in rows if r['run_id'] == args.run_id), None)
        if existing is None:
            assert filename == 'runs_index.csv'
            existing = {'run_id': args.run_id, 'phase': '0',
                        'cell': record['kind'], 'start': 'diagnostic',
                        'source_run_j': '1' if job['improver_patch'] else '0',
                        'replicate_r': '1',
                        'record_path': str(destination.relative_to(ROOT))}
            rows.append(existing)
        existing['status'] = 'done'
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({'run_id': args.run_id, 'usage': usage, 'status': 'done'}))


if __name__ == '__main__':
    main()
