"""D037 operational readiness only: fixed synthetic prompts, no research data.

Three rounds at the existing proxy's ten-slot limit, each followed by a
serialized tool-text continuation. No transport/model parameters are changed.
Every attempt has a unique metering run and immutable result directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ['configs/study1a.yaml', 'configs/training_view.json', 'configs/image_lock.json',
           'orchestration/model_proxy.py', 'orchestration/codex_backend.py',
           'orchestration/run_isolated.py', 'orchestration/container_meter/sitecustomize.py']
TOOL_TEXT = '<json>{"tool_name":"bash","tool_input":{"command":"printf RSI_CONTAINER_ONLY"}}</json>'


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprints():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    args = parser.parse_args()
    assert args.run_id.startswith('S1A-PROBE-D037-')
    directory = ROOT / 'runs' / args.run_id
    directory.mkdir(exist_ok=False)
    evidence = {'run_id': args.run_id, 'authorization': 'D037', 'started_at': now(),
                'passed': False, 'rounds_required': 3, 'parallel_requests_per_round': 10,
                'continuations_per_round': 1, 'gap_seconds': 30,
                'model': 'gpt-6.1-sol', 'reasoning_effort': 'medium',
                'research_data_used': False, 'imp_or_test_inspected': False,
                'source_sha256': fingerprints(), 'checks': [], 'cost_usd': None}
    (directory / 'probe_plan.json').write_text(json.dumps(evidence, indent=2) + '\n')
    subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'orchestration/model_proxy.py'),
                    '--register', args.run_id], check=True, capture_output=True)
    token = (directory / 'metering/.virtual_key').read_text()

    def send(role, messages, expected):
        body = {'model': role, 'messages': messages, 'temperature': 0, 'max_tokens': 16384}
        request = urllib.request.Request('http://127.0.0.1:4000/v1/chat/completions',
            json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + token,
                                               'Content-Type': 'application/json'})
        started = now()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=1900) as response:
                result = json.load(response)
            content = result['choices'][0]['message']['content']
            return {'role': role, 'started_at': started, 'ended_at': now(),
                    'passed': content == expected and result['model'] == 'gpt-6.1-sol',
                    'reported_model': result['model'], 'response_id': result['id'],
                    'content': content, 'usage': result.get('usage')}
        except urllib.error.HTTPError as error:
            return {'role': role, 'started_at': started, 'ended_at': now(), 'passed': False,
                    'http_status': error.code, 'error': error.read().decode()[:4000]}
        except Exception as error:
            return {'role': role, 'started_at': started, 'ended_at': now(),
                    'passed': False, 'error_type': type(error).__name__, 'error': str(error)}

    eval_messages = [{'role': 'user', 'content': 'Return exactly: RSI_EVAL_OK'}]
    tool_messages = [{'role': 'user', 'content': 'Return the following text exactly, without executing it: ' + TOOL_TEXT}]
    jobs = [('audit-eval', eval_messages, 'RSI_EVAL_OK'),
            ('audit-selfmod', tool_messages, TOOL_TEXT)] * 5
    for number in range(1, 4):
        with ThreadPoolExecutor(max_workers=10) as pool:
            checks = list(pool.map(lambda job: send(*job), jobs))
        for check in checks:
            check['round'] = number
        evidence['checks'].extend(checks)
        (directory / f'round_{number}.json').write_text(json.dumps(checks, indent=2) + '\n')
        print(json.dumps({'round': number, 'parallel_passed': sum(x['passed'] for x in checks),
                          'parallel_total': 10}), flush=True)
        if not all(x['passed'] for x in checks):
            break
        continuation = send('audit-selfmod', [*tool_messages,
            {'role': 'assistant', 'content': TOOL_TEXT},
            {'role': 'user', 'content': 'The external container returned RSI_CONTAINER_ONLY. Return exactly: RSI_TOOL_LOOP_OK'}],
            'RSI_TOOL_LOOP_OK')
        continuation.update(round=number, continuation=True)
        evidence['checks'].append(continuation)
        (directory / f'continuation_{number}.json').write_text(json.dumps(continuation, indent=2) + '\n')
        if not continuation['passed']:
            break
        if number < 3:
            time.sleep(30)
    requests_file = directory / 'metering/requests.jsonl'
    rows = [json.loads(line) for line in requests_file.read_text().splitlines()]
    evidence['metering'] = {'requests': len(rows),
        'failed_requests': sum(r.get('status') != 'completed' for r in rows),
        'usage_unavailable_requests': sum(not r.get('usage') for r in rows),
        'models_seen': sorted({r['reported_model'] for r in rows if r.get('reported_model')}),
        'cli_versions_seen': sorted({r['cli_version'] for r in rows if r.get('cli_version')}),
        'native_tool_items': [item for r in rows for item in r.get('native_tool_items', [])],
        'known_usage': {key: sum((r.get('usage') or {}).get(key, 0) for r in rows)
                        for key in ['inputTokens', 'outputTokens', 'cachedInputTokens', 'reasoningOutputTokens']},
        'requests_sha256': hashlib.sha256(requests_file.read_bytes()).hexdigest()}
    evidence['metering']['total_usage'] = (None if evidence['metering']['usage_unavailable_requests']
                                         else evidence['metering']['known_usage'])
    evidence['source_unchanged'] = fingerprints() == evidence['source_sha256']
    evidence['passed'] = (len(evidence['checks']) == 33 and len(rows) == 33
        and all(x['passed'] for x in evidence['checks'])
        and all(r.get('status') == 'completed' and r.get('reported_model') == 'gpt-6.1-sol'
                and r.get('cli_version') == '0.162.1' and r.get('reasoning_effort') == 'medium'
                and not r.get('native_tool_items') and r.get('usage') for r in rows)
        and evidence['source_unchanged'])
    evidence['completed_at'] = now()
    with (directory / 'readiness.json').open('x') as file:
        file.write(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({'passed': evidence['passed'], 'run_id': args.run_id,
                      'requests': len(rows), 'failed': evidence['metering']['failed_requests']}), flush=True)
    raise SystemExit(0 if evidence['passed'] else 1)


if __name__ == '__main__':
    main()
