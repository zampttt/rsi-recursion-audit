"""Read-only operational status, deliberately excluding scores and imp."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def summarize_usage(records):
    usages = [r.get('usage') or {} for r in records]
    missing = sum(not all(isinstance(u.get(k), int) for k in ['inputTokens', 'outputTokens'])
                  for u in usages)
    known_input = sum(u.get('inputTokens') or 0 for u in usages)
    known_output = sum(u.get('outputTokens') or 0 for u in usages)
    return {'input_tokens': None if missing else known_input,
            'output_tokens': None if missing else known_output,
            'known_input_tokens': known_input, 'known_output_tokens': known_output,
            'usage_unavailable_requests': missing}


def snapshot(run_id):
    directory = ROOT / 'runs' / run_id
    request_file = directory / 'metering/requests.jsonl'
    records = []
    if request_file.exists():
        # A writer may be appending its final JSONL line while we read.
        for line in request_file.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    raw = directory / 'raw' / ('generate_' + run_id)
    exit_file = directory / 'process_exit.json'
    groups = Counter((r.get('generation'), r.get('role'), r['status']) for r in records)
    return {
        'run_id': run_id,
        'process_exit': json.loads(exit_file.read_text()) if exit_file.exists() else None,
        'metadata_generations': sorted(p.parent.name for p in raw.glob('gen_*/metadata.json')),
        'tree_manifests': sorted(str(p.relative_to(raw)) for p in raw.glob('gen_*/tree_*.sha256')),
        'requests': [{'generation': g, 'role': role, 'status': status, 'count': count}
                     for (g, role, status), count in groups.items()],
        'models_seen': sorted({r['reported_model'] for r in records if r.get('reported_model')}),
        'latest_request_completed_at': records[-1].get('completed_at') if records else None,
        'failed_requests': [{k: r.get(k) for k in ['request_id', 'error_type', 'error']}
                            for r in records if r['status'] != 'completed'],
        **summarize_usage(records),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_ids', nargs='*')
    args = parser.parse_args()
    run_ids = args.run_ids
    if not run_ids:
        with (ROOT / 'runs/run_queue.csv').open(newline='') as f:
            run_ids = [r['run_id'] for r in csv.DictReader(f)
                       if r['status'] in ['started', 'completed_pending_audit', 'failed']]
    for run_id in run_ids:
        print(json.dumps(snapshot(run_id), ensure_ascii=False))
