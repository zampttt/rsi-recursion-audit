"""Build-only PyPI/PyTorch transport cache with resumable verified range downloads.

Package versions, dependency metadata and upstream artifact bytes are preserved.
Only index link hosts are rewritten to route downloads through this local cache.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.parse
import uuid
import requests

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'data/package_mirror'
CACHE.mkdir(parents=True,exist_ok=True)
ORIGINS={'pypi':'https://pypi.org','files':'https://files.pythonhosted.org',
         'torch':'https://download.pytorch.org','torch_r2':'https://download-r2.pytorch.org'}
LOCAL='http://192.168.5.2:18882'
LOCK=threading.Lock()
FILE_LOCKS={}
EXPECTED={}
CHUNK=4*1024*1024


def request(url,**kwargs):
    kwargs['headers']={'Accept-Encoding':'identity',**kwargs.get('headers',{})}
    error=None
    for attempt in range(8):
        try:
            response=requests.get(url,timeout=(15,90),**kwargs)
            if response.status_code in [200,206]:return response
            if response.status_code not in [408,429,500,502,503,504]:
                return response
            error=RuntimeError(f'upstream status {response.status_code}')
        except requests.RequestException as exc:error=exc
        time.sleep(min(5,attempt+1))
    raise RuntimeError(f'Upstream download failed: {error}')


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def artifact(url):
    key=hashlib.sha256(url.encode()).hexdigest()
    final=CACHE/key
    with LOCK:lock=FILE_LOCKS.setdefault(key,threading.Lock())
    with lock:
        if final.exists():return final
        partial=final.with_suffix('.partial');statefile=final.with_suffix('.progress.json')
        if url.endswith('.metadata'):
            response=request(url);response.raise_for_status()
            partial.write_bytes(response.content)
            partial.replace(final)
            return final
        # A one-byte range discovers the exact remote size without a large response.
        first=request(url,headers={'Range':'bytes=0-0'})
        first.raise_for_status()
        if first.status_code==200:
            partial.write_bytes(first.content)
            size=len(first.content)
        else:
            assert first.headers['Content-Range'].startswith('bytes 0-0/'), first.headers
            size=int(first.headers['Content-Range'].split('/')[-1])
            state=json.loads(statefile.read_text()) if statefile.exists() else {'size':size,'done':[]}
            assert state['size']==size
            if not partial.exists():state['done']=[]
            fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,size)
            done=set(state['done']);state_lock=threading.Lock()
            def chunk(index):
                start=index*CHUNK;end=min(size-1,start+CHUNK-1)
                response=request(url,headers={'Range':f'bytes={start}-{end}'})
                response.raise_for_status()
                assert response.status_code==206, response.status_code
                assert response.headers.get('Content-Range')==f'bytes {start}-{end}/{size}', response.headers
                assert len(response.content)==end-start+1, (len(response.content),end-start+1)
                offset=0
                while offset<len(response.content):
                    offset+=os.pwrite(fd,response.content[offset:],start+offset)
                with state_lock:
                    done.add(index)
                    temporary=statefile.with_suffix('.'+uuid.uuid4().hex)
                    temporary.write_text(json.dumps({'size':size,'done':sorted(done)}))
                    temporary.replace(statefile)
            try:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures=[pool.submit(chunk,i) for i in range((size+CHUNK-1)//CHUNK) if i not in done]
                    for future in as_completed(futures):future.result()
                os.fsync(fd)
            finally:os.close(fd)
        actual=digest(partial)
        expected=EXPECTED.get(url)
        if expected and actual!=expected:raise RuntimeError('Artifact SHA256 mismatch')
        partial.replace(final)
        (final.with_suffix('.json')).write_text(json.dumps({'url':url,'size':size,
            'sha256':actual,'expected_sha256':expected,'verified_against_index':expected is not None},indent=2)+'\n')
        print(json.dumps({'downloaded':url.rsplit('/',1)[-1],'size':size,'sha256':actual}),flush=True)
        return final


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'

    def do_GET(self):
        parts=urllib.parse.urlsplit(self.path)
        segments=parts.path.split('/',2)
        if len(segments)<3 or segments[1] not in ORIGINS:
            self.send_error(404);return
        origin=ORIGINS[segments[1]]
        url=origin+'/'+segments[2]+(('?'+parts.query) if parts.query else '')
        try:
            if segments[1]=='files' or segments[2].endswith(('.whl','.gz','.zip','.metadata')):
                path=artifact(url);size=path.stat().st_size
                self.send_response(200);self.send_header('Content-Length',str(size))
                self.send_header('Content-Type','application/octet-stream');self.end_headers()
                with path.open('rb') as f:
                    while block:=f.read(1024*1024):self.wfile.write(block)
                return
            # Full index responses may be compressed; byte-range artifact requests
            # retain identity encoding so their offsets remain verifiable.
            response=request(url,headers={'Accept':'text/html','Cache-Control':'no-cache',
                                          'Accept-Encoding':'gzip, deflate'})
            body=response.text
            for found in re.finditer(r'(https://[^\s"<>]+)#sha256=([0-9a-f]{64})',body):
                EXPECTED[found.group(1)]=found.group(2)
            for name,remote in ORIGINS.items():body=body.replace(remote,LOCAL+'/'+name)
            data=body.encode()
            self.send_response(response.status_code);self.send_header('Content-Length',str(len(data)))
            self.send_header('Content-Type','text/html; charset=utf-8');self.end_headers();self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
        except requests.HTTPError as exc:
            self.send_error(exc.response.status_code,'Upstream artifact unavailable')
        except Exception as exc:
            self.log_message('mirror failure: %s %r',type(exc).__name__,exc)
            self.send_error(502,str(exc))


if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',18882),Handler).serve_forever()
