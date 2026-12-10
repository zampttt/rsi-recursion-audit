"""Record the image built from the original recipe with audited download routing."""
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import docker

ROOT=Path(__file__).resolve().parents[1]


def main():
    destination=ROOT/'configs/image_lock.json'
    if destination.exists():raise FileExistsError('Image already frozen; do not replace silently')
    client=docker.DockerClient(base_url='unix://'+str(Path.home()/'.colima/rsi-audit/docker.sock'))
    image=client.images.get('hyperagents')
    script='''import json,sys,importlib,importlib.metadata as m,subprocess,hashlib,pathlib
check=subprocess.run([sys.executable,"-m","pip","check"],capture_output=True,text=True)
imports={}
for name in ["litellm","openai","pandas","numpy","backoff","requests","git","hydra","matplotlib","run_meta_agent","task_agent","domains.harness","domains.report"]:
 try:importlib.import_module(name);imports[name]="ok"
 except Exception as exc:imports[name]=type(exc).__name__+": "+str(exc)
try:
 from agent.tools import load_tools
 load_tools(names="all");imports["agent.tools.load_tools"]="ok"
except Exception as exc:imports["agent.tools.load_tools"]=type(exc).__name__+": "+str(exc)
print(json.dumps({"python":sys.version,"patch":subprocess.check_output(["patch","--version"],text=True).splitlines()[0],"packages":{d.metadata["Name"]:d.version for d in m.distributions()},"core_imports":imports,"entrypoint_sha256":hashlib.sha256(pathlib.Path("/usr/local/bin/fix-cuda.sh").read_bytes()).hexdigest(),"dependency_check":{"exit_code":check.returncode,"stdout":check.stdout,"stderr":check.stderr}},sort_keys=True))'''
    output=client.containers.run(image.id,['python','-c',script],remove=True,network_mode='none',platform='linux/amd64',
        environment={'LITELLM_LOCAL_MODEL_COST_MAP':'True','PYTHONDONTWRITEBYTECODE':'1'})
    # The original entrypoint may print CUDA diagnostics before the JSON line.
    runtime=json.loads(output.decode().splitlines()[-1])
    expected_entrypoint=hashlib.sha256((ROOT/'artifacts/orchestration/fix-cuda.original.sh').read_bytes()).hexdigest()
    assert runtime['entrypoint_sha256']==expected_entrypoint,'Image entrypoint differs from the original recipe'
    (ROOT/'reports/evidence/container_dependency_check.json').write_text(
        json.dumps(runtime['dependency_check'],indent=2)+'\n')
    (ROOT/'reports/evidence/core_runtime_imports.json').write_text(
        json.dumps({'image_id':image.id,'imports':runtime['core_imports'],'network':'none','model_calls':0},indent=2)+'\n')
    if any(status!='ok' for status in runtime['core_imports'].values()):
        raise RuntimeError('Experimental runtime import failed')
    if runtime['dependency_check']['exit_code']:
        # D018: keep the upstream OS/package recipe intact. PyGObject is an
        # unused Ubuntu GUI package; the actual IMO runtime is checked above.
        if (runtime['dependency_check']['stdout'].strip()!=
                'pygobject 3.42.1 requires pycairo, which is not installed.'
                or runtime['dependency_check']['stderr']):
            raise RuntimeError('New dependency inconsistency; inspect before freezing')
        runtime['accepted_system_dependency_warning']='D018: unused Ubuntu PyGObject requires pycairo; upstream recipe preserved'
    freeze=client.containers.run(image.id,['python','-m','pip','freeze'],remove=True,network_mode='none',platform='linux/amd64')
    (ROOT/'reports/evidence/container_pip_freeze.txt').write_bytes(freeze)
    result={'created_at':datetime.now(timezone.utc).isoformat(),'image_id':image.id,
        'repo_digests':image.attrs.get('RepoDigests',[]),'architecture':image.attrs['Architecture'],
        'os':image.attrs['Os'],'runtime':runtime,
        'build_transport':json.loads((ROOT/'reports/evidence/build_transport.json').read_text())}
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'image_id':image.id,'python':runtime['python'],'architecture':result['architecture']}))


if __name__=='__main__':main()
