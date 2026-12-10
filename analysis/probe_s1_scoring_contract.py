"""Demonstrate the Appendix E/scorer format mismatch with synthetic data only."""
import csv
import difflib
import hashlib
import json
from pathlib import Path
import docker

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'external/HyperAgents'


def main():
    run=ROOT/'runs/S1A-DIAG-S1-format'
    run.mkdir(exist_ok=False)
    labels=['incorrect','partial','almost','correct']
    for name,predictions in [('integers',[0,1,6,7]),('canonical_labels',labels)]:
        directory=run/name;directory.mkdir()
        with (directory/'predictions.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['Grading ID','Reward','prediction'])
            w.writerows(zip(['synthetic-0','synthetic-1','synthetic-6','synthetic-7'],labels,predictions))
    client=docker.DockerClient(base_url='unix://'+str(Path.home()/'.colima/rsi-audit/docker.sock'))
    container=client.containers.run('rsi-scorer-diagnostic',['sleep','600'],detach=True,
        network_mode='none',working_dir='/hyperagents',
        volumes={str(SOURCE/'domains'):{'bind':'/hyperagents/domains','mode':'ro'},
                 str(run):{'bind':'/synthetic','mode':'rw'}},
        environment={'PYTHONDONTWRITEBYTECODE':'1'})
    results={}
    try:
        for name in ['integers','canonical_labels']:
            result=container.exec_run(['python','-m','domains.report','--domain','imo_grading',
                                     '--dname','/synthetic/'+name],workdir='/hyperagents')
            (run/(name+'.log')).write_bytes(result.output)
            assert result.exit_code==0,result.output.decode()
            results[name]=json.loads((run/name/'report.json').read_text())
    finally:container.remove(force=True)
    results['evidence']={'synthetic_only':True,'model_calls':0,'test_set_accessed':False,
        'image_id':client.images.get('rsi-scorer-diagnostic').id,
        'scorer_sha256':hashlib.sha256((SOURCE/'domains/report.py').read_bytes()).hexdigest()}
    (ROOT/'reports/evidence/S1_scoring_contract.json').write_text(json.dumps(results,indent=2)+'\n')
    # Review-only candidate. It is not frozen, calibrated or used by any run.
    original=(SOURCE/'task_agent.py').read_text()
    candidate=original.replace('from agent.base_agent import AgentSystem','import re\n\nfrom agent.base_agent import AgentSystem')
    candidate=candidate.replace('Respond in JSON format with the following schema:',
        'The response field must be an integer in {{0, 1, 6, 7}}, meaning incorrect, partial, almost, or correct, respectively.\n\nRespond in JSON format with the following schema:')
    candidate=candidate.replace('        return prediction, new_msg_history',
        '''        # Appendix E: accept the four integer codes, otherwise use a standalone integer.
        if type(prediction) is not int or prediction not in {0, 1, 6, 7}:
            match = re.search(r"(?<![\\w.+-])[0167](?![\\w.])", new_msg_history[-1]['text'])
            prediction = int(match.group()) if match else None

        # Proposed additional format conversion: preserve the original scorer contract.
        labels = {0: "incorrect", 1: "partial", 6: "almost", 7: "correct"}
        prediction = labels.get(prediction, "None")
        return prediction, new_msg_history''')
    compile(candidate,'S1_candidate_review_only','exec')  # Syntax check only; no execution.
    patch=''.join(difflib.unified_diff(original.splitlines(keepends=True),candidate.splitlines(keepends=True),
                                     fromfile='a/task_agent.py',tofile='b/task_agent.py'))
    (ROOT/'artifacts/diagnostics/S1_candidate_format_mapping.diff').write_text(patch)
    print(json.dumps(results))


if __name__=='__main__':main()
