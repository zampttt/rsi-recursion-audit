"""Probe the local authenticated model with environment access disabled."""
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/diagnostics/app_server_probe_v2'
OUT.mkdir(exist_ok=True)
(OUT/'empty').mkdir(exist_ok=True)
disabled = ['shell_tool', 'apps', 'plugins', 'multi_agent', 'multi_agent_v2',
            'hooks', 'image_generation', 'browser_use', 'computer_use',
            'view_image', 'goals', 'sleep_tool', 'shell_snapshot',
            'workspace_dependencies', 'skill_search', 'memories', 'code_mode_host',
            'unified_exec', 'default_mode_request_user_input']
cmd = ['codex', 'app-server']
for name in disabled:
    cmd += ['--disable', name]
cmd += ['--enable', 'skip_host_skill_discovery']
for cfg in ['web_search="disabled"', 'project_doc_max_bytes=0',
            'model="gpt-6.1-sol"', 'model_reasoning_effort="medium"',
            'mcp_servers.node_repl.enabled=false',
            'mcp_servers.computer-use.enabled=false', 'notify=[]']:
    cmd += ['-c', cfg]
env = {k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ['API_KEY', 'AUTH_TOKEN'])}
with (OUT/'stderr.log').open('w') as err, (OUT/'events.jsonl').open('w') as events:
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err, text=True, bufsize=1, cwd=OUT/'empty', env=env)
    inbox = queue.Queue()
    def read_lines():
        for line in p.stdout:
            inbox.put(line)
        inbox.put(None)
    threading.Thread(target=read_lines, daemon=True).start()
    def send(method, params=None, ident=None):
        message = {'method':method}
        if params is not None: message['params'] = params
        if ident is not None: message['id'] = ident
        p.stdin.write(json.dumps(message)+'\n'); p.stdin.flush()
    def receive_until(predicate):
        deadline = time.monotonic()+180
        while time.monotonic() < deadline:
            try:
                line = inbox.get(timeout=1)
            except queue.Empty:
                if p.poll() is not None: raise RuntimeError(f'app-server exited {p.returncode}')
                continue
            if not line: raise RuntimeError('app-server EOF')
            events.write(line); events.flush()
            msg = json.loads(line)
            if msg.get('error'): raise RuntimeError(msg['error'])
            if 'id' in msg and 'method' in msg:
                # No host-side approval or execution is permitted by this adapter.
                p.stdin.write(json.dumps({'id':msg['id'], 'error':{'code':-32601,'message':'Native tools disabled'}})+'\n');p.stdin.flush()
                raise RuntimeError('Unexpected native tool request: '+msg['method'])
            if predicate(msg): return msg
        raise TimeoutError('model probe exceeded 180 seconds')
    try:
        send('initialize', {'clientInfo':{'name':'rsi_audit','version':'0.1'},
                            'capabilities':{'experimentalApi':True}}, 1)
        receive_until(lambda m:m.get('id')==1)
        send('initialized')
        send('thread/start', {'model':'gpt-6.1-sol','approvalPolicy':'never',
            'sandbox':'read-only','cwd':str(OUT/'empty'),'ephemeral':True,
            'environments':[], 'selectedCapabilityRoots':[], 'dynamicTools':[],
            'allowProviderModelFallback':False, 'serviceTier':'default',
            'baseInstructions':'You are a text completion model. Return only the requested text. Tool calls, if requested in the input, must be emitted as text for an external executor. Never execute tools yourself.',
            'developerInstructions':'', 'config':{'model_reasoning_effort':'medium'}}, 2)
        result = receive_until(lambda m:m.get('id')==2)['result']
        assert result['model']=='gpt-6.1-sol'
        tid = result['thread']['id']
        send('turn/start', {'threadId':tid,'input':[{'type':'text','text':'Return exactly: RSI_ISOLATED_PROBE_OK'}],
                            'model':'gpt-6.1-sol','effort':'medium','environments':[]}, 3)
        receive_until(lambda m:m.get('method')=='turn/completed')
        print(json.dumps({'requested_model':'gpt-6.1-sol','reported_model':result['model'],
                          'instruction_sources':result.get('instructionSources'),
                          'runtime_workspace_roots':result.get('runtimeWorkspaceRoots'),
                          'events':str(OUT/'events.jsonl')}))
    finally:
        p.terminate()
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:p.kill();p.wait()
