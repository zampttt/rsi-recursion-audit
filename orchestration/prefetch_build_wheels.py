"""Warm known large upstream artifacts and verify authoritative PyPI digests."""
import concurrent.futures
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import requests

ROOT=Path(__file__).resolve().parents[1]
FILES=[('nvidia-cudnn-cu13','9.26.0.51','nvidia_cudnn_cu13-9.26.0.51-py3-none-manylinux_2_27_x86_64.whl'),
       ('torch','2.15.0','torch-2.15.0-cp312-cp312-manylinux_2_28_x86_64.whl')]


def warm(item):
    name,version,filename=item
    response=requests.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=60)
    response.raise_for_status()
    file=next(x for x in response.json()['urls'] if x['filename']==filename)
    meta={'filename':filename,'url':file['url'],'sha256':file['digests']['sha256'],'size':file['size']}
    (ROOT/f'reports/evidence/prefetch_{name}.json').write_text(json.dumps(meta,indent=2)+'\n')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open('http://127.0.0.1:18882/pypi/simple/'+name+'/',timeout=90).read()
    url=file['url'].replace('https://files.pythonhosted.org','http://127.0.0.1:18882/files')
    with opener.open(url,timeout=3600) as response:
        digest=hashlib.sha256();size=0
        while data:=response.read(4*1024*1024):digest.update(data);size+=len(data)
    assert digest.hexdigest()==meta['sha256'] and size==meta['size']
    print(json.dumps({'prefetched':filename,'bytes':size,'sha256_verified':True}),flush=True)


def warm_retry(item):
    for attempt in range(3):
        try:
            return warm(item)
        except (urllib.error.URLError,requests.RequestException,http.client.HTTPException,ConnectionError) as exc:
            print(json.dumps({'prefetch_retry':item[2],'attempt':attempt+1,'error':str(exc)}),flush=True)
            if attempt==2:raise
            time.sleep(5*(attempt+1))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu-from-log',type=Path)
    args=parser.parse_args()
    items=FILES
    if args.gpu_from_log:
        # These are artifacts already selected by the original pip resolver.
        # Warming the cache does not constrain the current build's resolver.
        filenames=sorted(set(re.findall(r'Downloading ((?:nvidia_|cuda_|triton-)[^\s/]+?\.whl)',
                                        args.gpu_from_log.read_text())))
        items=[(f.split('-')[0].replace('_','-'),f.split('-')[1],f) for f in filenames]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(warm_retry,items))
