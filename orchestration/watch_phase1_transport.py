"""Pause only the specified running block on external transport failure.

Reads trusted host metering; never reads research scores or executes patches.
Preserves processes and containers for subsequent audit instead of rerunning.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
DOCKER = ['docker', '--host', 'unix:///Users/lyz/.colima/rsi-audit/docker.sock']


def transport_issue(row):
    if row.get('status') != 'completed':
        return 'external_request_failed'
    if row.get('reported_model') != 'gpt-6.1-sol' or row.get('cli_version') != '0.162.1':
        return 'model_or_client_drift'
    if row.get('native_tool_items'):
        return 'native_tool_item'
    if not row.get('usage'):
        return 'missing_usage'
    return None


def row_sha256(row):
    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def reviewed_errors(record):
    """Load only the explicitly approved, evidence-bound historical failures."""
    path = record.get('resume_authorization')
    if path is None:
        return {}
    contents = (ROOT / path).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == record['resume_authorization_sha256']
    authorization = json.loads(contents)
    assert authorization['approved_resume'] is True
    assert authorization['research_rerun_authorized'] is False
    assert authorization['processes'] == record['processes']
    evidence = (ROOT / authorization['review_evidence']).read_bytes()
    assert hashlib.sha256(evidence).hexdigest() == authorization['review_evidence_sha256']
    known = {}
    for item in authorization['reviewed_transport_errors']:
        assert item['reason'] == 'external_request_failed'
        key = (item['run_id'], item['request_id'])
        assert key not in known
        known[key] = item['row_sha256']
    return known


def unreviewed_issue(run_id, row, known):
    reason = transport_issue(row)
    if (reason == 'external_request_failed'
            and known.get((run_id, row.get('request_id'))) == row_sha256(row)):
        return None
    return reason


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('process_record', type=Path)
    parser.add_argument('--ready-file', type=Path)
    args = parser.parse_args()
    record = json.loads(args.process_record.read_text())
    launches = record['processes']
    assert len(launches) == 2
    known = reviewed_errors(record)
    if args.ready_file:
        with args.ready_file.open('x') as file:
            json.dump({'at': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(),
                       'process_record_sha256': hashlib.sha256(args.process_record.read_bytes()).hexdigest(),
                       'reviewed_error_count': len(known)}, file, indent=2)
            file.write('\n')
    while True:
        issues = []
        for launch in launches:
            path = ROOT / 'runs' / launch['run_id'] / 'metering/requests.jsonl'
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A writer may still be appending the last line.
                reason = unreviewed_issue(launch['run_id'], row, known)
                if reason:
                    issues.append({'run_id': launch['run_id'], 'reason': reason,
                                   'request_id': row.get('request_id'), 'error': row.get('error')})
        if issues:
            actions = []
            for launch in launches:
                pid = launch['pid']
                command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='],
                                         capture_output=True, text=True).stdout
                controller_matches = any(name in command for name in
                                         ['orchestration/launch_phase1.py', 'orchestration/posthoc_evaluate.py'])
                if controller_matches and launch['run_id'] in command:
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGSTOP)
                        actions.append({'run_id': launch['run_id'], 'controller_group_paused': pid})
                configs = ROOT / 'runs' / launch['run_id'] / 'container_config.jsonl'
                if configs.exists():
                    for line in configs.read_text().splitlines():
                        try:
                            container = json.loads(line)['container_id']
                        except (json.JSONDecodeError, KeyError):
                            continue
                        state = subprocess.run(DOCKER + ['inspect', '--format', '{{.State.Running}} {{.State.Paused}}', container],
                                               capture_output=True, text=True)
                        if state.returncode == 0 and state.stdout.strip() == 'true false':
                            result = subprocess.run(DOCKER + ['pause', container], capture_output=True, text=True)
                            actions.append({'container_id': container, 'pause_exit': result.returncode})
            evidence = {'at': datetime.now(timezone.utc).isoformat(), 'issues': issues,
                        'actions': actions, 'scores_inspected': False, 'requires_review': True}
            destination = args.process_record.with_name(args.process_record.stem + '_transport_pause.json')
            destination.write_text(json.dumps(evidence, indent=2) + '\n')
            path = ROOT / 'reports/progress.json'
            progress = json.loads(path.read_text())
            progress.update(updated_at=evidence['at'], new_research_runs_paused=True,
                            pending_user_decision='transport_watch_pause_requires_review',
                            execution_state='transport_watch_paused',
                            transport_watch_evidence=str(destination.relative_to(ROOT)))
            temporary = path.with_suffix('.watch.tmp')
            temporary.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + '\n')
            temporary.replace(path)
            return
        if all((ROOT / launch.get('completion_file',
                'runs/' + launch['run_id'] + '/process_exit.json')).exists() for launch in launches):
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
