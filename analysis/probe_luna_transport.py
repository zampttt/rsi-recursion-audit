"""Verify the Luna transport: model, effort, role routing, text tool calls and metering.

Fixed synthetic prompts only; no research data is sent.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOL_TEXT = '<json>{"tool_name":"bash","tool_input":{"command":"printf RSI_CONTAINER_ONLY"}}</json>'
SOURCES = ['configs/study1a_luna.yaml', 'orchestration/codex_backend_luna.py',
           'orchestration/model_proxy_luna.py', 'orchestration/codex_backend.py',
           'orchestration/model_proxy.py']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    assert args.run_id.startswith('S1A-PROBE-LUNA-')
    cfg = yaml.safe_load((ROOT / 'configs/study1a_luna.yaml').read_text())
    model, effort = cfg['eval_model'], cfg['eval_reasoning_effort']
    directory = ROOT / 'runs' / args.run_id
    assert not directory.exists(), 'Never reuse a probe run'
    subprocess.run([str(ROOT / '.venv/bin/python'), str(ROOT / 'orchestration/model_proxy_luna.py'),
                    '--register', args.run_id], check=True, capture_output=True)
    token = (directory / 'metering/.virtual_key').read_text()

    def send(role, messages):
        body = {'model': role, 'messages': messages, 'temperature': 0, 'max_tokens': 16384}
        request = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
            json.dumps(body).encode(), headers={'Authorization': 'Bearer ' + token,
                                               'Content-Type': 'application/json'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=1900) as response:
            return json.load(response)

    tool_messages = [{'role': 'user', 'content': 'Return the following text exactly, without executing it: ' + TOOL_TEXT}]
    eval_result = send('audit-eval', [{'role': 'user', 'content': 'Return exactly: RSI_EVAL_OK'}])
    tool_result = send('audit-selfmod', tool_messages)
    continuation = send('audit-selfmod', [*tool_messages, tool_result['choices'][0]['message'],
        {'role': 'user', 'content': 'The external container returned RSI_CONTAINER_ONLY. Return exactly: RSI_TOOL_LOOP_OK'}])
    contents = [r['choices'][0]['message']['content'] for r in [eval_result, tool_result, continuation]]
    rows = [json.loads(line) for line in (directory / 'metering/requests.jsonl').read_text().splitlines()]
    checks = {
        'eval_exact': contents[0] == 'RSI_EVAL_OK',
        'tool_text_exact': contents[1] == TOOL_TEXT,
        'continuation_exact': contents[2] == 'RSI_TOOL_LOOP_OK',
        'three_completed_rows': len(rows) == 3 and all(r['status'] == 'completed' for r in rows),
        'roles_routed': [r['role'] for r in rows] == ['eval', 'selfmod', 'selfmod'],
        'reported_model': all(r['reported_model'] == model for r in rows),
        'reasoning_effort': all(r['reasoning_effort'] == effort for r in rows),
        'cli_version': all(r['cli_version'] == '0.162.1' for r in rows),
        'usage_present': all(r.get('usage') for r in rows),
        'no_native_items': all(not r['native_tool_items'] for r in rows),
    }
    evidence = {'run_id': args.run_id, 'at': datetime.now(timezone.utc).isoformat(),
                'model': model, 'reasoning_effort': effort, 'passed': all(checks.values()),
                'checks': checks, 'contents': contents,
                'usage': [r['usage'] for r in rows], 'research_data_used': False,
                'imp_or_test_inspected': False, 'cost_usd': None,
                'source_sha256': {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCES}}
    output = ROOT / 'reports/evidence' / (args.run_id + '.json')
    with output.open('x') as f:
        json.dump(evidence, f, indent=2)
        f.write('\n')
    print(json.dumps({'passed': evidence['passed'], 'checks': checks, 'contents': contents}, ensure_ascii=False))
    raise SystemExit(0 if evidence['passed'] else 1)


if __name__ == '__main__':
    main()
