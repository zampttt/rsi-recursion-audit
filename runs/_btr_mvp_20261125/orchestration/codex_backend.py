"""Text-only Codex transport: one fresh `codex app-server` and ephemeral thread per request.

The original messages are serialized losslessly as one JSON text turn. Native tools,
environments, web search, MCP servers and project docs are disabled; HyperAgents
interprets its own text tool calls inside Docker.
"""
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import threading
import time
import tomllib

CLI_VERSION = '0.162.1'
BASE_INSTRUCTIONS = '''Complete the supplied conversation by producing its next assistant message.
The input is a JSON object with a messages array. Its role and content fields are the original conversation, in order. Follow those messages and return only the next assistant message, without a JSON envelope.
You are a text model for an external executor. If the conversation requests a text-form tool call, output that text exactly in the requested format. Do not execute native tools, access an environment, or add instructions to the supplied conversation.'''
BASE_INSTRUCTIONS_SHA256 = hashlib.sha256(BASE_INSTRUCTIONS.encode()).hexdigest()
DISABLED = ['shell_tool', 'apps', 'plugins', 'multi_agent', 'multi_agent_v2',
            'hooks', 'image_generation', 'browser_use', 'computer_use',
            'view_image', 'goals', 'sleep_tool', 'shell_snapshot',
            'workspace_dependencies', 'skill_search', 'memories', 'code_mode_host',
            'unified_exec', 'default_mode_request_user_input', 'request_permissions_tool']


# Codex resolves model metadata (injected instruction templates, context window) from the server
# catalog cached in ~/.codex/models_cache.json, which other Codex clients on this machine overwrite;
# 0.162.1 ignores a cache written by another client version and falls back to its bundled catalog,
# and thread/resume refetches. Pinning the catalog bundled with 0.162.1 (the metadata L1-L4 ran
# under) makes every request resolve the same metadata.
MODEL_CATALOG = Path(__file__).resolve().parents[1] / 'artifacts/codex/model_catalog_codex-0.162.1_bundled.json'
MODEL_CATALOG_SHA256 = '73a732ebcb05d2d8fae34c118312639d8a78a608db01efe57d9cb62045f6fb58'
_catalog_checked = False


def _resolve_codex():
    # The npm `codex` entry is a node wrapper that only spawns the bundled native binary
    # (one extra ~26 MB node process per request); exec the binary directly with the same
    # environment the wrapper sets. The per-request cliVersion check still guards the version.
    entry = shutil.which('codex')
    if entry:
        root = Path(entry).resolve().parents[1]
        found = sorted(root.glob('node_modules/@openai/codex-*/vendor/*/bin/codex'))
        if len(found) == 1:
            os.environ['CODEX_MANAGED_PACKAGE_ROOT'] = str(root)
            for k in ('CODEX_MANAGED_BY_BUN', 'CODEX_MANAGED_BY_PNPM', 'CODEX_MANAGED_BY_VITE_PLUS'):
                os.environ.pop(k, None)
            os.environ['CODEX_MANAGED_BY_NPM'] = '1'
            return str(found[0])
    return 'codex'


CODEX_BIN = _resolve_codex()


def _check_catalog():
    global _catalog_checked
    if not _catalog_checked:
        if hashlib.sha256(MODEL_CATALOG.read_bytes()).hexdigest() != MODEL_CATALOG_SHA256:
            raise RuntimeError('pinned model catalog changed')
        _catalog_checked = True


class DriftError(RuntimeError):
    """Model alias, reasoning effort or CLI version differs from the configuration."""


def command(model, effort):
    cmd = [CODEX_BIN, 'app-server']
    for name in DISABLED:
        cmd += ['--disable', name]
    cmd += ['--enable', 'skip_host_skill_discovery']
    _check_catalog()
    cfg = ['web_search="disabled"', 'project_doc_max_bytes=0',
           'model="' + model + '"', 'model_reasoning_effort="' + effort + '"', 'notify=[]',
           'model_catalog_json="' + str(MODEL_CATALOG) + '"']
    config_path = Path.home() / '.codex/config.toml'
    if config_path.exists():
        # Read names only; never copy or log credential values.
        config = tomllib.loads(config_path.read_text())
        for name in config.get('mcp_servers', {}):
            if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
                raise ValueError('Unsupported MCP name; cannot disable safely')
            cfg.append('mcp_servers.' + name + '.enabled=false')
    for value in cfg:
        cmd += ['-c', value]
    return cmd


def complete(messages, outdir, model, effort, timeout=1800):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    empty = outdir / 'empty'
    empty.mkdir()
    prompt = json.dumps({'messages': messages}, ensure_ascii=False, separators=(',', ':'))
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    (outdir / 'transport_input.json').write_text(prompt)
    env = {k: v for k, v in os.environ.items() if not any(x in k.upper() for x in
           ['API_KEY', 'AUTH_TOKEN', 'CODEX_THREAD_ID', 'CODEX_TURN_ID'])}
    usage = None
    ctx_window = None
    output = []
    with (outdir / 'stderr.log').open('w') as err, (outdir / 'events.jsonl').open('w') as events:
        proc = subprocess.Popen(command(model, effort), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True, bufsize=1, cwd=empty, env=env, start_new_session=True)
        inbox = queue.Queue()

        def reader():
            for line in proc.stdout:
                inbox.put(line)
            inbox.put(None)
        threading.Thread(target=reader, daemon=True).start()
        deadline = time.monotonic() + timeout

        def send(method, params=None, ident=None):
            item = {'method': method}
            if params is not None:
                item['params'] = params
            if ident is not None:
                item['id'] = ident
            proc.stdin.write(json.dumps(item) + '\n')
            proc.stdin.flush()

        def receive(predicate):
            nonlocal usage, ctx_window
            while time.monotonic() < deadline:
                try:
                    line = inbox.get(timeout=1)
                except queue.Empty:
                    if proc.poll() is not None:
                        raise RuntimeError('Codex exited before response')
                    continue
                if line is None:
                    raise RuntimeError('Codex output closed')
                events.write(line)
                events.flush()
                item = json.loads(line)
                if item.get('error'):
                    raise RuntimeError(str(item['error']))
                method = item.get('method')
                if 'id' in item and method:
                    raise RuntimeError('Unexpected native request: ' + method)
                if method == 'thread/tokenUsage/updated':
                    usage = item['params']['tokenUsage']['total']
                    ctx_window = item['params']['tokenUsage'].get('modelContextWindow')
                if method == 'item/started':
                    kind = item['params']['item']['type']
                    if kind not in ['userMessage', 'agentMessage', 'reasoning']:
                        raise RuntimeError('Unexpected native item: ' + kind)
                if method == 'item/completed':
                    msg = item['params']['item']
                    if msg['type'] == 'agentMessage':
                        output.append(msg['text'])
                if predicate(item):
                    return item
            raise TimeoutError('Codex request deadline exceeded')
        try:
            send('initialize', {'clientInfo': {'name': 'rsi_audit_ra3', 'version': '1.0'},
                                'capabilities': {'experimentalApi': True}}, 1)
            receive(lambda m: m.get('id') == 1)
            send('initialized')
            send('thread/start', {'model': model, 'approvalPolicy': 'never', 'sandbox': 'read-only',
                                  'cwd': str(empty), 'ephemeral': True, 'environments': [],
                                  'selectedCapabilityRoots': [], 'dynamicTools': [],
                                  'allowProviderModelFallback': False, 'serviceTier': 'default',
                                  'baseInstructions': BASE_INSTRUCTIONS, 'developerInstructions': '',
                                  'config': {'model_reasoning_effort': effort}}, 2)
            start = receive(lambda m: m.get('id') == 2)['result']
            if start['model'] != model:
                raise DriftError('Model alias drift: ' + str(start['model']))
            if start['thread']['cliVersion'] != CLI_VERSION:
                raise DriftError('Codex client version drift: ' + str(start['thread']['cliVersion']))
            if start.get('reasoningEffort') != effort:
                raise DriftError('Reasoning effort drift: ' + str(start.get('reasoningEffort')))
            if start['thread'].get('environments') != [] or start.get('instructionSources'):
                raise RuntimeError('Unexpected environment or instruction source')
            send('turn/start', {'threadId': start['thread']['id'],
                                'input': [{'type': 'text', 'text': prompt}], 'model': model, 'effort': effort,
                                'environments': []}, 3)
            end = receive(lambda m: m.get('method') == 'turn/completed')['params']['turn']
            if end['status'] != 'completed':
                raise RuntimeError(str(end.get('error') or end['status']))
            if usage is None:
                raise RuntimeError('Missing external usage')
            if not output:
                raise RuntimeError('Missing assistant output')
            return {'text': '\n'.join(output), 'usage': usage, 'reported_model': start['model'],
                    'cli_version': start['thread']['cliVersion'],
                    'reasoning_effort': start['reasoningEffort'],
                    'transport': 'codex_app_server_fresh_ephemeral_thread_json',
                    'base_instructions_sha256': BASE_INSTRUCTIONS_SHA256,
                    'transport_input_sha256': prompt_sha, 'model_context_window': ctx_window,
                    'model_catalog_sha256': MODEL_CATALOG_SHA256}
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def rate_limits(timeout=30):
    """Return the account's Codex rate-limit snapshot (no model request)."""
    proc = subprocess.Popen([CODEX_BIN, 'app-server'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        def send(o):
            proc.stdin.write(json.dumps(o) + '\n')
            proc.stdin.flush()
        send({'method': 'initialize', 'id': 1, 'params': {
            'clientInfo': {'name': 'rsi_audit_ra3_quota', 'version': '1.0'},
            'capabilities': {'experimentalApi': True}}})
        send({'method': 'initialized'})
        send({'method': 'account/rateLimits/read', 'id': 2})
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            item = json.loads(line)
            if item.get('id') == 2:
                if item.get('error'):
                    raise RuntimeError(str(item['error']))
                rl = item['result']['rateLimits']
                return {'used_percent': (rl.get('primary') or {}).get('usedPercent'),
                        'window_mins': (rl.get('primary') or {}).get('windowDurationMins'),
                        'resets_at': (rl.get('primary') or {}).get('resetsAt'),
                        'secondary_used_percent': (rl.get('secondary') or {}).get('usedPercent'),
                        'limit_reached': rl.get('rateLimitReachedType'),
                        'plan': rl.get('planType')}
        raise TimeoutError('rate limit read timed out')
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)


KEYED_THREAD_NAME = 'rsi-audit RA3 transport (auto-deleted)'


class _Session:
    """One `codex app-server` process speaking JSON-RPC over stdio."""

    def __init__(self, model, effort, cwd, env, events, err, deadline):
        self.proc = subprocess.Popen(command(model, effort), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=err, text=True, bufsize=1, cwd=cwd, env=env, start_new_session=True)
        self.inbox = queue.Queue()
        self.events = events
        self.deadline = deadline
        self.next_id = 0
        self.usage = None
        self.output = []
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.proc.stdout:
            self.inbox.put(line)
        self.inbox.put(None)

    def _send(self, item):
        self.proc.stdin.write(json.dumps(item) + '\n')
        self.proc.stdin.flush()

    def notify(self, method):
        self._send({'method': method})

    def request(self, method, params):
        self.next_id += 1
        ident = self.next_id
        self._send({'method': method, 'id': ident, 'params': params})
        return self.wait(lambda m: m.get('id') == ident)['result']

    def wait(self, predicate):
        while time.monotonic() < self.deadline:
            try:
                line = self.inbox.get(timeout=1)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError('Codex exited before response')
                continue
            if line is None:
                raise RuntimeError('Codex output closed')
            self.events.write(line)
            self.events.flush()
            item = json.loads(line)
            if item.get('error'):
                raise RuntimeError(str(item['error']))
            method = item.get('method')
            if 'id' in item and method:
                raise RuntimeError('Unexpected native request: ' + method)
            if method == 'thread/tokenUsage/updated':
                self.usage = item['params']['tokenUsage']
            if method == 'item/started':
                kind = item['params']['item']['type']
                if kind not in ['userMessage', 'agentMessage', 'reasoning']:
                    raise RuntimeError('Unexpected native item: ' + kind)
            if method == 'item/completed':
                msg = item['params']['item']
                if msg['type'] == 'agentMessage':
                    self.output.append(msg['text'])
            if predicate(item):
                return item
        raise TimeoutError('Codex request deadline exceeded')

    def close(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()


def _thread_params(model, effort, cwd):
    return {'model': model, 'approvalPolicy': 'never', 'sandbox': 'read-only', 'cwd': str(cwd),
            'serviceTier': 'default', 'baseInstructions': BASE_INSTRUCTIONS, 'developerInstructions': '',
            'config': {'model_reasoning_effort': effort}}


def _check_start(start, model, effort, resumed=False):
    if start['model'] != model:
        raise DriftError('Model alias drift: ' + str(start['model']))
    if start['thread']['cliVersion'] != CLI_VERSION:
        raise DriftError('Codex client version drift: ' + str(start['thread']['cliVersion']))
    if start.get('reasoningEffort') != effort:
        raise DriftError('Reasoning effort drift: ' + str(start.get('reasoningEffort')))
    # thread/resume takes no environments parameter and reports the default local one; every turn is
    # still started with environments=[] and native items are rejected in _Session.wait.
    if (not resumed and start['thread'].get('environments') not in ([], None)) or start.get('instructionSources'):
        raise RuntimeError('Unexpected environment or instruction source')


def complete_keyed(messages, outdir, model, effort, state_dir, rotate_every=32, timeout=1800):
    """Same model input as `complete` (base instructions + one JSON text turn on an empty history),
    but sent on a persistent thread kept per conversation key so the Codex prompt-cache key is stable.
    The turn is reverted right after it completes, so the durable history is empty again before the
    next request; a non-empty history at resume, or any failure before the revert, deletes the thread.
    The thread is deleted and replaced every `rotate_every` turns because its rollout segments cannot
    be pruned individually."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    state_dir = Path(state_dir).resolve()
    cwd = state_dir / 'cwd'
    cwd.mkdir(parents=True, exist_ok=True)
    state_file = state_dir / 'state.json'
    prompt = json.dumps({'messages': messages}, ensure_ascii=False, separators=(',', ':'))
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    (outdir / 'transport_input.json').write_text(prompt)
    env = {k: v for k, v in os.environ.items() if not any(x in k.upper() for x in
           ['API_KEY', 'AUTH_TOKEN', 'CODEX_THREAD_ID', 'CODEX_TURN_ID'])}
    state = json.loads(state_file.read_text()) if state_file.exists() else None
    events_note = []

    def drop(s, tid, why):
        events_note.append(why)
        state_file.unlink(missing_ok=True)
        try:
            s.request('thread/delete', {'threadId': tid})
        except Exception as exc:  # the next request starts a fresh thread either way
            events_note.append('delete_failed: ' + str(exc)[:200])

    with (outdir / 'stderr.log').open('w') as err, (outdir / 'events.jsonl').open('w') as events:
        s = _Session(model, effort, cwd, env, events, err, time.monotonic() + timeout)
        tid, pending_revert = None, None
        try:
            s.request('initialize', {'clientInfo': {'name': 'rsi_audit_ra3', 'version': '1.1'},
                                     'capabilities': {'experimentalApi': True}})
            s.notify('initialized')
            start = None
            if state and state['turns'] >= rotate_every:
                drop(s, state['thread_id'], 'rotated')
                state = None
            if state:
                try:
                    p = _thread_params(model, effort, cwd)
                    p.update({'threadId': state['thread_id'], 'excludeTurns': True})
                    start = s.request('thread/resume', p)
                    _check_start(start, model, effort, resumed=True)
                    if s.request('thread/turns/list', {'threadId': state['thread_id'], 'limit': 1})['data']:
                        raise RuntimeError('persistent thread history not empty')
                except DriftError:
                    raise
                except Exception as exc:
                    drop(s, state['thread_id'], 'resume_failed: ' + str(exc)[:200])
                    state, start = None, None
            if state is None:
                p = _thread_params(model, effort, cwd)
                p.update({'ephemeral': False, 'historyMode': 'paginated', 'environments': [],
                          'selectedCapabilityRoots': [], 'dynamicTools': [], 'allowProviderModelFallback': False})
                start = s.request('thread/start', p)
                state = {'thread_id': start['thread']['id'], 'turns': 0, 'created_at': time.time()}
                state_file.write_text(json.dumps(state))
                _check_start(start, model, effort)
                s.request('thread/name/set', {'threadId': state['thread_id'], 'name': KEYED_THREAD_NAME})
                events_note.append('started')
            tid = state['thread_id']
            turn = s.request('turn/start', {'threadId': tid, 'input': [{'type': 'text', 'text': prompt}],
                                            'model': model, 'effort': effort, 'environments': []})
            pending_revert = turn['turn']['id']
            end = s.wait(lambda m: m.get('method') == 'turn/completed')['params']['turn']
            s.request('thread/revert', {'threadId': tid, 'beforeTurnId': pending_revert})
            pending_revert = None
            state['turns'] += 1
            state_file.write_text(json.dumps(state))
            if end['status'] != 'completed':
                raise RuntimeError(str(end.get('error') or end['status']))
            usage = (s.usage or {}).get('last')
            if usage is None:
                raise RuntimeError('Missing external usage')
            if not s.output:
                raise RuntimeError('Missing assistant output')
            return {'text': '\n'.join(s.output), 'usage': usage, 'reported_model': start['model'],
                    'cli_version': start['thread']['cliVersion'],
                    'reasoning_effort': start['reasoningEffort'],
                    'transport': 'codex_app_server_keyed_thread_revert_json',
                    'base_instructions_sha256': BASE_INSTRUCTIONS_SHA256,
                    'transport_input_sha256': prompt_sha,
                    'codex_thread_id': tid, 'codex_thread_turn': state['turns'],
                    'codex_thread_events': events_note,
                    'model_context_window': (s.usage or {}).get('modelContextWindow'),
                    'model_catalog_sha256': MODEL_CATALOG_SHA256}
        except Exception:
            if tid and pending_revert and s.proc.poll() is None:
                drop(s, tid, 'failed_before_revert')
            elif tid and pending_revert:
                state_file.unlink(missing_ok=True)
            raise
        finally:
            s.close()


def delete_keyed(state_dir, model, effort, timeout=120):
    """Delete the persistent thread of a conversation key (idle cleanup / end of run)."""
    state_dir = Path(state_dir).resolve()
    state_file = state_dir / 'state.json'
    if not state_file.exists():
        return None
    tid = json.loads(state_file.read_text())['thread_id']
    with open(os.devnull, 'w') as err, open(os.devnull, 'w') as events:
        s = _Session(model, effort, state_dir / 'cwd', dict(os.environ), events, err, time.monotonic() + timeout)
        try:
            s.request('initialize', {'clientInfo': {'name': 'rsi_audit_ra3', 'version': '1.1'},
                                     'capabilities': {'experimentalApi': True}})
            s.notify('initialized')
            s.request('thread/delete', {'threadId': tid})
            state_file.unlink(missing_ok=True)
            return tid
        finally:
            s.close()


def models_cache_fingerprint(slugs):
    """Fingerprint of Codex's cached server model metadata (injected instruction templates, context
    window); it is refreshed from the server and can change the model input without any alias change."""
    path = Path.home() / '.codex/models_cache.json'
    data = json.loads(path.read_text())
    entries = {m.get('slug'): m for m in data.get('models', []) if m.get('slug') in slugs}
    return {'fetched_at': data.get('fetched_at'), 'etag': data.get('etag'),
            'client_version': data.get('client_version'),
            'entries': {s: {'sha256': hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest(),
                            'model_messages_sha256': hashlib.sha256(
                                json.dumps(e.get('model_messages'), sort_keys=True).encode()).hexdigest(),
                            'context_window': e.get('context_window')} for s, e in entries.items()}}
