"""Probe the original LiteLLM version in a network-restricted container."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import docker

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'orchestration'))
from model_proxy import provision_key


def main():
    meter=ROOT/'runs/_infrastructure/container_meter'
    meter.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ROOT/'orchestration/container_meter/sitecustomize.py',meter/'sitecustomize.py')
    run_id='S1A-PROBE-container-routing'
    key=provision_key(run_id,'probe','rsi-meter-routing-probe')
    client=docker.DockerClient(base_url='unix://'+str(Path.home()/'.colima/rsi-audit/docker.sock'))
    script='''import json,litellm,os
results=[]
for model in ["gpt-o4-mini-genai","anthropic/claude-sonnet-4-5-20250929"]:
 response=litellm.completion(model=model,messages=[{"role":"user","content":"Return exactly: RSI_LITELLM_OK"}],temperature=0,max_tokens=16384)
 results.append({"original_alias":model,"reported_model":response.model,"text":response.choices[0].message.content,"usage":response.usage.model_dump()})
assert all(r["text"]=="RSI_LITELLM_OK" for r in results)
print(json.dumps(results))'''
    container=client.containers.run('rsi-proxy-diagnostic',['python','-c',script],
        name='rsi-meter-routing-probe',network_mode='rsi-audit',detach=True,
        volumes={str(meter):{'bind':'/opt/rsi_meter','mode':'ro'}},
        environment={'PYTHONPATH':'/opt/rsi_meter','RSI_AUDIT_PROXY':'http://192.168.5.2:4000/v1',
            'RSI_AUDIT_KEY':key,'OPENAI_API_KEY':key,'NO_PROXY':'*','no_proxy':'*',
            'LITELLM_LOCAL_MODEL_COST_MAP':'True'})
    try:
        status=container.wait(timeout=600)
        logs=container.logs()
        (ROOT/'reports/evidence/container_meter_probe.log').write_bytes(logs)
        evidence={'exit_code':status['StatusCode'],'container_id':container.id,
            'image_id':container.image.id,'meter_sha256':hashlib.sha256((meter/'sitecustomize.py').read_bytes()).hexdigest()}
        (ROOT/'reports/evidence/container_meter_probe.json').write_text(json.dumps(evidence,indent=2)+'\n')
        print(json.dumps(evidence))
        if status['StatusCode']:raise RuntimeError('Container meter probe failed; inspect log')
    finally:
        container.remove(force=True)


if __name__=='__main__':main()
