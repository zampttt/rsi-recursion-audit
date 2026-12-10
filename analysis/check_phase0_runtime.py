"""Validate completed V8/V10 artifacts; never synthesize missing evidence."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[1]


def logged_responses(paths):
    responses=[]
    for path in paths:
        for line in path.read_text().splitlines():
            if line.startswith('Output: '):
                responses.append(ast.literal_eval(line.removeprefix('Output: ')))
    return responses


def response_counts(texts):
    return Counter(hashlib.sha256(x.encode()).hexdigest() for x in texts)


def initial():
    run_id=yaml.safe_load((ROOT/'configs/phase0.yaml').read_text())['initial_evaluation']['run_id']
    directory=ROOT/'runs'/run_id
    completion=json.loads((directory/'completion.json').read_text())
    process=json.loads((directory/'process_exit.json').read_text())
    records=[json.loads(line) for line in (directory/'metering/requests.jsonl').read_text().splitlines()]
    checks=[];observed=[]
    for split in ['train','val']:
        output=ROOT/'external/HyperAgents/outputs'/f'initial_imo_grading_filtered_100_{split}_0'
        with (output/'predictions.csv').open(newline='') as f:predictions=list(csv.DictReader(f))
        with (ROOT/'data/imo_splits'/f'gradingbench_filtered_100_{split}.csv').open(newline='') as f:
            expected=list(csv.DictReader(f))[:10]
        report=json.loads((output/'report.json').read_text())
        observed.extend(logged_responses(output.glob('agent_evals/chat_history_*.md*')))
        checks.append({'split':split,'rows':len(predictions),
            'ids_match_first_ten': [x['Grading ID'] for x in predictions]==[x['Grading ID'] for x in expected],
            'report_total':report['total'],'overall_accuracy':report['overall_accuracy']})
    responses=[(directory/'metering'/r['request_id']/'response.txt').read_text()
               for r in records if r['status']=='completed']
    metered=(all(r['status']=='completed' and r['role']=='eval' and r['generation']=='initial' for r in records)
             and len(records)==len(observed) and response_counts(responses)==response_counts(observed))
    passed=(process['exit_code']==0 and [x['split'] for x in completion]==['train','val']
            and all(x['rows']==10 and x['report_total']==10 and x['ids_match_first_ten'] for x in checks)
            and len(records)>=20 and metered)
    result={'passed':passed,'run_id':run_id,'splits':checks,'proxy_requests':len(records),
            'container_responses':len(observed),'metering_matches':metered}
    (ROOT/'reports/evidence/initial_eval_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    assert passed,'Initial evaluation incomplete; inspect artifacts before continuing'


def raw(run):
    return ROOT/'runs'/run/'raw'/('generate_'+run)


def v10():
    phase=yaml.safe_load((ROOT/'configs/phase0.yaml').read_text())
    runs={j['v10_key']:j['run_id'] for j in phase['diagnostics'] if j.get('v10_key')}
    checks=[]
    def compare(left,right,label):
        a=left.read_bytes();b=right.read_bytes()
        checks.append({'check':label,'left':str(left),'right':str(right),
                       'passed':a==b,'left_sha256':hashlib.sha256(a).hexdigest(),
                       'right_sha256':hashlib.sha256(b).hexdigest()})
    for generation in [0,1]:
        for role in ['working','improver']:
            name=f'gen_{generation}/tree_{role}.sha256'
            compare(raw(runs['legacy-P'])/name,raw(runs['dual-PP'])/name,
                    f'legacy_vs_dual_gen{generation}_{role}')
    name='gen_1/tree_working.sha256'
    compare(raw(runs['dual-P0'])/name,raw(runs['legacy-00'])/name,'P0_working_equals_00')
    name='gen_1/tree_improver.sha256'
    compare(raw(runs['dual-P0'])/name,raw(runs['legacy-P'])/name,'P0_improver_equals_PP')
    chain=[]
    for run in ['legacy-P','dual-PP']:
        meta=json.loads((raw(runs[run])/'gen_0/metadata.json').read_text())
        chain.append([hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in meta['prev_patch_files']])
    checks.append({'check':'start_lineage_patch_bytes','passed':chain[0]==chain[1],'hashes':chain})
    report={'passed':all(c['passed'] for c in checks),'checks':checks}
    out=ROOT/phase['evidence']['V10']
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    assert report['passed'],'V10 failed; inspect evidence and orchestration'


def v8():
    phase=yaml.safe_load((ROOT/'configs/phase0.yaml').read_text())
    smoke=[j for j in phase['diagnostics'] if j['run_id'].startswith('S1A-SMOKE-')]
    assert len(smoke)==1
    run=smoke[0]['run_id'];directory=ROOT/'runs'/run
    completed_generations=[g for g in [1,2] if (raw(run)/f'gen_{g}/metadata.json').exists()]
    records=[json.loads(line) for line in (directory/'metering/requests.jsonl').read_text().splitlines()]
    checks=[]
    for generation in [1,2]:
        for role in ['selfmod','eval']:
            group=[r for r in records if r['generation']==generation and r['role']==role]
            paths=list((raw(run)/f'gen_{generation}').glob(
                'agent_output/meta_agent_chat_history.md*' if role=='selfmod' else '*_eval*/agent_evals/chat_history_*.md*'))
            observed=logged_responses(paths)
            expected=[(directory/'metering'/r['request_id']/'response.txt').read_text()
                      for r in group if r['status']=='completed']
            checks.append({'generation':generation,'role':role,'proxy_count':len(group),
                'container_response_count':len(observed),'all_requests_completed':all(r['status']=='completed' for r in group),
                'response_multisets_equal':response_counts(expected)==response_counts(observed)})
    role_counts={role:sum(c['proxy_count'] for c in checks if c['role']==role) for role in ['selfmod','eval']}
    all_requests_attributed=all(r.get('generation') in [1,2] and r.get('role') in role_counts for r in records)
    # The protocol requires both roles over the smoke run, not an evaluation
    # call in every generation (the original method may produce no patch).
    passed=(completed_generations==[1,2] and all(role_counts.values()) and all_requests_attributed and
            all(c['all_requests_completed'] and c['response_multisets_equal']
                and c['proxy_count']==c['container_response_count'] for c in checks))
    report={'passed':passed,'run_id':run,'checks':checks,'request_count':len(records),
            'role_counts':role_counts,'completed_generations':completed_generations,
            'all_requests_attributed':all_requests_attributed}
    (ROOT/phase['evidence']['V8']).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    assert passed,'V8 incomplete or failed; inspect original logs, do not fill missing evidence'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('check',choices=['initial','V8','V10']);a=p.parse_args()
    {'initial':initial,'V8':v8,'V10':v10}[a.check]()
