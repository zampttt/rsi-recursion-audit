"""External OpenAI-compatible meter; real Codex credentials stay on the host."""
import argparse
from datetime import datetime, timezone
import hashlib
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import threading
import time
import uuid

from codex_backend import complete, MODEL

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT/'.env.proxy_registry.json'
LOCK = threading.Lock()
SLOTS = threading.BoundedSemaphore(10)


def provision_key(run_id, generation=None, container_name=None):
    token='audit-'+secrets.token_urlsafe(32)
    with (ROOT/'.env.proxy_registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        registry=json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        registry[hashlib.sha256(token.encode()).hexdigest()]={
            'run_id':run_id,'generation':generation,'container_name':container_name}
        temporary=REGISTRY.with_suffix('.tmp')
        temporary.write_text(json.dumps(registry,indent=2)+'\n');temporary.chmod(0o600)
        temporary.replace(REGISTRY)
    return token


def now():
    return datetime.now(timezone.utc).isoformat()


def append(record):
    output=ROOT/'runs'/record['run_id']/'metering/requests.jsonl'
    output.parent.mkdir(parents=True,exist_ok=True)
    with LOCK, output.open('a') as f:
        f.write(json.dumps(record,ensure_ascii=False)+'\n')


def last_event_usage(outdir):
    """Recover provider-reported usage even when a response fails afterward."""
    path=Path(outdir)/'events.jsonl'
    usage=None
    if not path.exists():return None
    for line in path.read_text().splitlines():
        try:item=json.loads(line)
        except json.JSONDecodeError:continue
        if item.get('method')=='thread/tokenUsage/updated':
            usage=item['params']['tokenUsage']['total']
    return usage


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Avoid logging virtual credentials/headers.

    def reply(self,status,data):
        body=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)));self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200,{'status':'ready','model':MODEL})

    def do_POST(self):
        if self.path not in ['/v1/chat/completions','/chat/completions']:
            return self.reply(404,{'error':{'message':'Unknown path'}})
        registry=json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        token=self.headers.get('Authorization','').removeprefix('Bearer ')
        keyhash=hashlib.sha256(token.encode()).hexdigest()
        binding=registry.get(keyhash)
        if not binding:return self.reply(401,{'error':{'message':'Unknown run key'}})
        if isinstance(binding,str):binding={'run_id':binding,'generation':None,'container_name':None}
        run_id=binding['run_id']
        request_id=str(uuid.uuid4())
        record={'request_id':request_id,'run_id':run_id,'received_at':now(),
                'model_requested':MODEL,'key_sha256':keyhash,'cost_usd':None,
                'generation':binding['generation'],'container_name':binding['container_name'],
                'cost_note':'Local Codex login usage; dollar charge not exposed'}
        recorded=False
        outdir=None
        try:
            length=int(self.headers.get('Content-Length',0))
            if length<=0 or length>16_000_000:raise ValueError('Invalid body length')
            body=json.loads(self.rfile.read(length))
            role={'audit-selfmod':'selfmod','audit-eval':'eval'}.get(body.get('model'))
            if role is None:raise ValueError('Unknown model role alias')
            record.update(role=role,original_request_parameters={k:v for k,v in body.items() if k!='messages'})
            if body.get('stream') or body.get('tools'):raise ValueError('Only original text-call interface is supported')
            messages=body['messages']
            if not messages or not all(isinstance(m.get('content'),str) and m.get('role') in
                    ['user','assistant','system','developer'] for m in messages):
                raise ValueError('Unsupported message format')
            outdir=ROOT/'runs'/run_id/'metering'/request_id
            with SLOTS:
                record['started_at']=now()
                result=complete(messages,outdir)
            record.update(status='completed',completed_at=now(),
                          **{k:v for k,v in result.items() if k!='text'})
            append(record)
            recorded=True
            u=result['usage']
            response={'id':'chatcmpl-'+request_id,'object':'chat.completion','created':int(time.time()),
                 'model':MODEL,'choices':[{'index':0,'message':{'role':'assistant','content':result['text']},'finish_reason':'stop'}],
                 'usage':{'prompt_tokens':u['inputTokens'],'completion_tokens':u['outputTokens'],
                   'total_tokens':u['inputTokens']+u['outputTokens'],
                   'prompt_tokens_details':{'cached_tokens':u.get('cachedInputTokens',0)},
                   'completion_tokens_details':{'reasoning_tokens':u.get('reasoningOutputTokens',0)}}}
            self.reply(200,response)
        except Exception as exc:
            if recorded:
                # A disconnected client must not double-count a completed call.
                return
            record.update(status='failed',completed_at=now(),error_type=type(exc).__name__,error=str(exc))
            usage=last_event_usage(outdir) if outdir else None
            record['usage_available']=usage is not None
            if usage is not None:
                record.update(usage=usage,usage_source='app_server_events_after_failure')
            append(record)
            self.reply(502,{'error':{'message':str(exc),'type':'audit_backend_error'}})


def main():
    p=argparse.ArgumentParser();p.add_argument('--register');p.add_argument('--port',type=int,default=4000)
    p.add_argument('--host',default='127.0.0.1');args=p.parse_args()
    if args.register:
        if not re.fullmatch(r'S1A-[A-Za-z0-9_-]+',args.register):raise ValueError('Invalid run_id')
        token=provision_key(args.register)
        keyfile=ROOT/'runs'/args.register/'metering/.virtual_key'
        keyfile.parent.mkdir(parents=True,exist_ok=True)
        keyfile.write_text(token);keyfile.chmod(0o600)
        print(json.dumps({'run_id':args.register,'key_file':str(keyfile)}))
        return
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=='__main__':main()
