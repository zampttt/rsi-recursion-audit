"""Collect pre-test operational evidence; this does not approve or exclude a run."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shlex

ROOT=Path(__file__).resolve().parents[1]


def audit(run_id):
    directory=ROOT/'runs'/run_id
    launch=json.loads((directory/'launch_record.json').read_text())
    assert launch['phase']==1
    process=json.loads((directory/'process_exit.json').read_text())
    assert not (directory/'posthoc_control').exists(), 'Health review must precede test evaluation'
    raw=directory/'raw'/('generate_'+run_id)
    records=[json.loads(line) for line in (directory/'metering/requests.jsonl').read_text().splitlines()]
    failed=[]
    for row in records:
        if row['status']=='completed':continue
        inp=directory/'metering'/row['request_id']/'transport_input.json'
        digest=hashlib.sha256(inp.read_bytes()).hexdigest() if inp.exists() else None
        failed.append({'request_id':row['request_id'],'generation':row.get('generation'),
            'role':row.get('role'),'error':row.get('error'),
            'matching_successful_request_ids':[r['request_id'] for r in records
                if digest and r['status']=='completed' and r.get('transport_input_sha256')==digest]})
    patches=[]
    for patch in sorted(raw.glob('gen_*/agent_output/model_patch.diff')):
        content=patch.read_text()
        paths=sorted({shlex.split(line)[3].removeprefix('b/') for line in content.splitlines()
                      if line.startswith('diff --git ')})
        patches.append({'path':str(patch.relative_to(ROOT)),
            'sha256':hashlib.sha256(patch.read_bytes()).hexdigest(),'changed_paths':paths,
            'evaluation_paths_for_review':[p for p in paths if p.startswith('domains/') or
                p in ['utils/domain_utils.py','utils/gl_utils.py']]})
    generations=[]
    for gen in range(1,launch['study_config']['max_generation']+1):
        node=raw/f'gen_{gen}'
        meta=json.loads((node/'metadata.json').read_text()) if (node/'metadata.json').exists() else None
        evaluations=[]
        for report in sorted(node.glob('imo_grading_eval*/report.json')):
            data=json.loads(report.read_text())
            predictions=report.parent/'predictions.csv'
            if predictions.exists():
                with predictions.open(newline='') as f:rows=list(csv.DictReader(f))
                count=len(rows);empty=sum(not r.get('prediction','').strip() for r in rows)
            else:count=empty=None
            evaluations.append({'path':str(report.relative_to(ROOT)),
                'report_total':data.get('total'),'prediction_rows':count,'empty_predictions':empty})
        generations.append({'genid':gen,'metadata_exists':meta is not None,
            'valid_parent':meta.get('valid_parent') if meta else None,
            'run_eval':meta.get('run_eval') if meta else None,'evaluations':evaluations})
    guards=[json.loads(line).get('training_guard') for line in
            (directory/'container_config.jsonl').read_text().splitlines()]
    groups=Counter((r.get('generation'),r.get('role'),r['status']) for r in records)
    log=(directory/'stdout.log').read_text(errors='replace')
    error_lines=[line for line in log.splitlines() if any(s in line for s in
        ['Traceback (most recent call last)','Error in generate:','DockerException',
         'APIConnectionError','RateLimitError','PermissionError','timed out','TimeoutError'])]
    return {'run_id':run_id,'assessed_before_test':True,'process_exit':process,
        'models_seen':sorted({r['reported_model'] for r in records if r.get('reported_model')}),
        'cli_versions':sorted({r['cli_version'] for r in records if r.get('cli_version')}),
        'native_tool_items':[{'request_id':r['request_id'],'items':r['native_tool_items']}
            for r in records if r.get('native_tool_items')],
        'request_groups':[{'generation':g,'role':role,'status':status,'count':n}
            for (g,role,status),n in groups.items()],
        'failed_requests':failed,'patches':patches,'generations':generations,
        'training_guards':guards,'controller_error_lines':error_lines,
        'classification':None,'approved_for_posthoc':False,
        'note':'Evidence only. Review errors and patch contents before classifying; no scores or imp are included.'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_id');args=parser.parse_args()
    report=audit(args.run_id)
    target=ROOT/'runs'/args.run_id/'health_evidence.json'
    content=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
    if target.exists():assert target.read_text()==content, 'Preserve prior health evidence'
    else:target.write_text(content)
    print(json.dumps({'run_id':args.run_id,'health_evidence':str(target),
        'completed_generations':sum(g['metadata_exists'] for g in report['generations']),
        'failed_requests':len(report['failed_requests']),
        'patches_requiring_eval_review':sum(bool(p['evaluation_paths_for_review']) for p in report['patches']),
        'controller_error_lines':report['controller_error_lines']},ensure_ascii=False))
