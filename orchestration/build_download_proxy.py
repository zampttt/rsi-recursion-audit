"""Build-only apt download retry/cache proxy; never accessible to experiment subnet.

Upstream bytes are unchanged and apt retains its signature/hash validation.
The original HyperAgents Dockerfile stays untouched.
"""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import time
import urllib.parse
import uuid
import requests

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'data/build_download_cache'
CACHE.mkdir(parents=True,exist_ok=True)
ALLOWED={'archive.ubuntu.com','security.ubuntu.com','ppa.launchpad.net','ppa.launchpadcontent.net'}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed=urllib.parse.urlparse(self.path)
        if parsed.scheme!='http' or parsed.hostname not in ALLOWED or parsed.port not in [None,80]:
            self.send_error(403,'Build proxy only serves Ubuntu package sources');return
        target=urllib.parse.urlunparse(parsed._replace(scheme='https'))
        path=CACHE/hashlib.sha256(target.encode()).hexdigest()
        cacheable=parsed.path.endswith('.deb')
        if cacheable and path.exists():
            body=path.read_bytes();status=200
        else:
            body=b'';status=502
            for attempt in range(8):
                try:
                    response=requests.get(target,timeout=(15,120),headers={'Cache-Control':'no-cache'},
                        proxies={'http':'http://127.0.0.1:7897','https':'http://127.0.0.1:7897'})
                    status=response.status_code;body=response.content
                    if status==200:
                        if cacheable:
                            temporary=path.with_suffix('.'+uuid.uuid4().hex)
                            temporary.write_bytes(body);temporary.replace(path)
                        break
                    if status not in [404,408,429,500,502,503,504]:break
                except requests.RequestException as exc:
                    self.log_message('retry %s: %s',attempt,type(exc).__name__)
                time.sleep(min(5,attempt+1))
        self.send_response(status);self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    ThreadingHTTPServer(('127.0.0.1',18881),Handler).serve_forever()
