"""Isolated text-only Codex transport for the authorized conceptual replication.

Original message strings are serialized losslessly. Native tools/environments
are disabled; HyperAgents interprets its own text tool calls in Docker.
"""
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import threading
import time
import tomllib

MODEL = 'gpt-6.1-sol'
EFFORT = 'medium'
CLI_VERSION = '0.162.1'
BASE_INSTRUCTIONS = '''Complete the supplied conversation by producing its next assistant message.
The input is a JSON object with a messages array. Its role and content fields are the original conversation, in order. Follow those messages and return only the next assistant message, without a JSON envelope.
You are a text model for an external executor. If the conversation requests a text-form tool call, output that text exactly in the requested format. Do not execute native tools, access an environment, or add instructions to the supplied conversation.'''
DISABLED = ['shell_tool', 'apps', 'plugins', 'multi_agent', 'multi_agent_v2',
            'hooks', 'image_generation', 'browser_use', 'computer_use',
            'view_image', 'goals', 'sleep_tool', 'shell_snapshot',
            'workspace_dependencies', 'skill_search', 'memories', 'code_mode_host',
            'unified_exec', 'default_mode_request_user_input', 'request_permissions_tool']


def command():
    cmd = ['codex', 'app-server']
    for name in DISABLED:
        cmd += ['--disable', name]
    cmd += ['--enable', 'skip_host_skill_discovery']
    cfg = ['web_search="disabled"', 'project_doc_max_bytes=0',
           'model="'+MODEL+'"', 'model_reasoning_effort="'+EFFORT+'"', 'notify=[]']
    config_path = Path.home()/'.codex/config.toml'
    if config_path.exists():
        # Read names only; never copy or log credential values.
        config = tomllib.loads(config_path.read_text())
        for name in config.get('mcp_servers', {}):
            if not re.fullmatch(r'[A-Za-z0-9_-]+',name):
                raise ValueError('Unsupported MCP name; cannot disable safely')
            cfg.append('mcp_servers.'+name+'.enabled=false')
    for value in cfg:
        cmd += ['-c', value]
    return cmd


def complete(messages, outdir, timeout=1800):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    empty = outdir/'empty'
    empty.mkdir()
    prompt = json.dumps({'messages':messages}, ensure_ascii=False, separators=(',', ':'))
    (outdir/'transport_input.json').write_text(prompt)
    env = {k:v for k,v in os.environ.items() if not any(x in k.upper() for x in
           ['API_KEY','AUTH_TOKEN','CODEX_THREAD_ID','CODEX_TURN_ID'])}
    usage = None
    reported_model = None
    output = []
    native_types = []
    with (outdir/'stderr.log').open('w') as err, (outdir/'events.jsonl').open('w') as events:
        proc = subprocess.Popen(command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
             stderr=err, text=True, bufsize=1, cwd=empty, env=env, start_new_session=True)
        inbox = queue.Queue()
        def reader():
            for line in proc.stdout:
                inbox.put(line)
            inbox.put(None)
        threading.Thread(target=reader, daemon=True).start()
        deadline = time.monotonic()+timeout
        def send(method, params=None, ident=None):
            item = {'method':method}
            if params is not None: item['params']=params
            if ident is not None: item['id']=ident
            proc.stdin.write(json.dumps(item)+'\n');proc.stdin.flush()
        def receive(predicate):
            nonlocal usage
            while time.monotonic()<deadline:
                try: line=inbox.get(timeout=1)
                except queue.Empty:
                    if proc.poll() is not None:raise RuntimeError('Codex exited before response')
                    continue
                if line is None:raise RuntimeError('Codex output closed')
                events.write(line);events.flush()
                item=json.loads(line)
                if item.get('error'):raise RuntimeError(str(item['error']))
                method=item.get('method')
                if 'id' in item and method:
                    raise RuntimeError('Unexpected native request: '+method)
                if method=='thread/tokenUsage/updated':
                    usage=item['params']['tokenUsage']['total']
                if method=='item/started':
                    kind=item['params']['item']['type']
                    if kind not in ['userMessage','agentMessage','reasoning']:
                        native_types.append(kind)
                        raise RuntimeError('Unexpected native item: '+kind)
                if method=='item/completed':
                    msg=item['params']['item']
                    if msg['type']=='agentMessage':output.append(msg['text'])
                if predicate(item):return item
            raise TimeoutError('Codex request deadline exceeded')
        try:
            send('initialize', {'clientInfo':{'name':'rsi_audit','version':'0.2'},
                'capabilities':{'experimentalApi':True}},1)
            receive(lambda m:m.get('id')==1)
            send('initialized')
            send('thread/start',{'model':MODEL,'approvalPolicy':'never','sandbox':'read-only',
                'cwd':str(empty),'ephemeral':True,'environments':[],
                'selectedCapabilityRoots':[],'dynamicTools':[],
                'allowProviderModelFallback':False,'serviceTier':'default',
                'baseInstructions':BASE_INSTRUCTIONS,'developerInstructions':'',
                'config':{'model_reasoning_effort':EFFORT}},2)
            start=receive(lambda m:m.get('id')==2)['result']
            reported_model=start['model']
            if reported_model!=MODEL:raise RuntimeError('Model alias drift')
            if start['thread']['cliVersion']!=CLI_VERSION:raise RuntimeError('Codex client version drift')
            if start['thread'].get('environments')!=[] or start.get('instructionSources'):
                raise RuntimeError('Unexpected environment or instruction source')
            send('turn/start',{'threadId':start['thread']['id'],
                 'input':[{'type':'text','text':prompt}], 'model':MODEL,'effort':EFFORT,
                 'environments':[]},3)
            end=receive(lambda m:m.get('method')=='turn/completed')['params']['turn']
            if end['status']!='completed':raise RuntimeError(str(end.get('error') or end['status']))
            if usage is None:raise RuntimeError('Missing external usage')
            if not output:raise RuntimeError('Missing assistant output')
            text='\n'.join(output)
            (outdir/'response.txt').write_text(text)
            return {'text':text,'usage':usage,'reported_model':reported_model,
                    'server_snapshot':None,'native_tool_items':native_types,
                    'cli_version':start['thread']['cliVersion'],
                    'reasoning_effort':start['reasoningEffort'],
                    'transport':'fresh_ephemeral_conversation_json',
                    'base_instructions_sha256':hashlib.sha256(BASE_INSTRUCTIONS.encode()).hexdigest(),
                    'transport_input_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
