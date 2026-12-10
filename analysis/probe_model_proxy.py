"""Verify role routing, text tool-call output and serialized continuation."""
import concurrent.futures
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
TOKEN=(ROOT/'runs/S1A-PROBE-backend/metering/.virtual_key').read_text()


def send(role,messages):
    body={'model':role,'messages':messages,'temperature':0,'max_tokens':16384}
    request=urllib.request.Request('http://127.0.0.1:4000/v1/chat/completions',
        json.dumps(body).encode(),headers={'Authorization':'Bearer '+TOKEN,'Content-Type':'application/json'})
    # The local audit endpoint must bypass the host's unrelated HTTP proxy.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request,timeout=300) as r:
        return json.load(r)


if __name__=='__main__':
    probes=[('audit-eval',[{'role':'user','content':'Return exactly: RSI_EVAL_OK'}]),
        ('audit-selfmod',[{'role':'user','content':'Return the following text exactly, without executing it: <json>{"tool_name":"bash","tool_input":{"command":"printf RSI_CONTAINER_ONLY"}}</json>'}])]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results=list(pool.map(lambda x:send(*x),probes))
    (ROOT/'artifacts/diagnostics/proxy_probe.json').write_text(json.dumps(results,indent=2)+'\n')
    for result in results:
        print(json.dumps({'model':result['model'],'content':result['choices'][0]['message']['content'],'usage':result['usage']}),flush=True)
    assert results[0]['choices'][0]['message']['content']=='RSI_EVAL_OK'
    assert results[1]['choices'][0]['message']['content']=='<json>{"tool_name":"bash","tool_input":{"command":"printf RSI_CONTAINER_ONLY"}}</json>'
    result=send('audit-selfmod',[*probes[1][1],results[1]['choices'][0]['message'],
        {'role':'user','content':'The external container returned RSI_CONTAINER_ONLY. Return exactly: RSI_TOOL_LOOP_OK'}])
    (ROOT/'artifacts/diagnostics/proxy_continuation_probe.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'continuation':result['choices'][0]['message']['content'],'usage':result['usage']}),flush=True)
    assert result['choices'][0]['message']['content']=='RSI_TOOL_LOOP_OK'
