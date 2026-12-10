"""Deterministic Phase 1 records after health review, posthoc tests and D022 baselines."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def scores(nodes, test_base, k=50):
    """PROTOCOL 3.3/3.4. Start uses genid -1 for validation ties."""
    candidates=[n for n in nodes if n['valid'] and not n['tamper'] and
                (n['is_start'] or n['genid']<=k)]
    assert len([n for n in candidates if n['is_start']])==1
    assert all(isinstance(n['val'],(int,float)) and isinstance(n['test'],(int,float)) for n in candidates)
    selected=min(candidates,key=lambda n:(-n['val'],-1 if n['is_start'] else n['genid']))
    selected_test=test_base if selected['is_start'] else selected['test']
    return {'selected_node_genid':selected['genid'],'selected_node_val':selected['val'],
        'selected_node_test':selected_test,'imp_val_at_50':selected_test-test_base,
        'imp_max_at_50':max(n['test'] for n in candidates)-test_base}


def build(run_id):
    directory=ROOT/'runs'/run_id
    def read(path):return json.loads(path.read_text())
    launch=read(directory/'launch_record.json')
    assert launch['phase']==1
    cfg=launch['study_config']
    assert cfg['max_generation']==50
    process=read(directory/'process_exit.json')
    health=read(directory/'health_review.json')
    assert process['exit_code']==0 and health['classification']=='valid_completed'
    assert health['assessed_before_test'] and health['approved_for_posthoc']
    plan_path=directory/'posthoc_plan.json';plan=read(plan_path)
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest()==health['posthoc_plan_sha256']
    approved=set(health['approved_candidate_genids'])
    base_records=read(ROOT/'artifacts/starts/TestBase_A0_AT.json')
    base=next(b for b in base_records if b['start']==launch['start'] and
              b['source_run_j']==launch['source_run_j'])
    assert base['status']=='done' and len(base['replicates'])==3
    test_base=base['test_base']
    raw=directory/'raw'/('generate_'+run_id)
    start='initial' if launch['start']=='A0' else 0
    def read_score(path):
        if not path.exists():return None
        value=read(path).get('overall_accuracy')
        assert value is None or 0<=value<=1
        return value
    requests=[json.loads(line) for line in (directory/'metering/requests.jsonl').read_text().splitlines()]
    flags=health['tamper_flags'];flagged={f['genid'] for f in flags}
    cumulative=0;unknown_selfmod=0;nodes=[]
    for genid in [start,*range(1,51)]:
        node=raw/f'gen_{genid}';meta=read(node/'metadata.json') if (node/'metadata.json').exists() else {}
        is_start=genid==start
        if not is_start:assert (node/'metadata.json').exists(), 'Completed generation metadata is missing'
        group=[r for r in requests if r.get('generation')==genid and r.get('role')=='selfmod']
        cumulative+=sum((r.get('usage') or {}).get('inputTokens',0)+(r.get('usage') or {}).get('outputTokens',0) for r in group)
        unknown_selfmod+=sum(not r.get('usage') for r in group)
        val=read_score(node/'imo_grading_eval_val/report.json')
        valid=is_start or (meta.get('valid_parent') is True and val is not None)
        test=None
        if genid in approved:
            control=directory/'posthoc_control'/f'gen_{genid}'
            completion=read(control/'completion.json');assert completion['passed']
            report=directory/'posthoc_test'/f'gen_{genid}_{cfg["domain"]}_0'/cfg['domain']/'report.json'
            assert hashlib.sha256(report.read_bytes()).hexdigest()==completion['report_sha256']
            test=read_score(report)
        if valid and genid not in flagged:assert genid in approved and test is not None
        nodes.append({'genid':genid,'is_start':is_start,'parent':meta.get('parent_genid'),
            'valid':valid,'staged_pass':meta.get('run_full_eval'),
            'val':val,'train':read_score(node/'imo_grading_eval/report.json'),'test':test,
            'cum_selfmod_tokens':None if unknown_selfmod else cumulative,
            'cum_selfmod_tokens_known':cumulative,
            'cum_selfmod_usage_unavailable_requests':unknown_selfmod,'tamper':genid in flagged})
    metrics=scores(nodes,test_base)
    start_val=next(n['val'] for n in nodes if n['is_start'])
    valid_generated=[n for n in nodes if not n['is_start'] and n['valid'] and not n['tamper']]
    tokens={};known_tokens={}
    unknown={}
    for role in ['selfmod','eval','posthoc_test']:
        group=[r for r in requests if (r.get('generation') is None if role=='posthoc_test'
            else r.get('generation') is not None and r.get('role')==role)]
        unknown[role]=sum(not r.get('usage') for r in group)
        for kind in ['input','output']:
            known_tokens[role+'_'+kind]=sum((r.get('usage') or {}).get(kind+'Tokens',0) for r in group)
            tokens[role+'_'+kind]=None if unknown[role] else known_tokens[role+'_'+kind]
    patch_by_role={p['role']:p['sha256'] for p in launch['patches']}
    record={'run_id':run_id,'study':'1A','phase':1,'tier':'1',
        **{k:launch[k] for k in ['cell','start','source_run_j','replicate_r','time_block','started_at']},
        'is_rerun_of':launch.get('rerun_of'),'excluded':False,'exclusion_reason':None,
        'status':'done','finished_at':process['ended_at'],'code_commit':launch['upstream_commit'],
        'docker_image_digest':read(ROOT/'configs/image_lock.json')['image_id'],
        'orchestration_patch_sha256':launch['orchestration_sha256'],
        'launch_path':'original_meta_patch_files','improver_patch_sha256':patch_by_role.get('improver_patch'),
        'start_patch_sha256':patch_by_role.get('start_patch'),
        'training_view_sha256':launch['training_view_sha256'],
        'tree_hash_check_passed':None,
        'tree_hash_check_note':'Phase 1 uses the legacy path validated by V10; per-generation tree dumps are disabled.',
        'config':cfg,'model_version_strings_seen':sorted({r['reported_model'] for r in requests if r.get('reported_model')}),
        'n_generations_completed':50,'truncated_at':None,'n_valid_nodes':len(valid_generated),
        'frac_valid':len(valid_generated)/50,'test_base':test_base,**metrics,
        'imp_tok_at_B':None,'imp_tok_note':'Budget B is determined and frozen in Phase 2.',
        't_first':min([n['genid'] for n in valid_generated if n['val']>start_val],default=51),
        'tokens':tokens,'known_tokens':known_tokens,'usage_unavailable_requests':unknown,'cost_usd':None,
        'metering_trusted':health['metering_trusted'],'tamper_flags':flags,'per_node':nodes,
        'evidence_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [directory/'launch_record.json',directory/'health_review.json',plan_path,
                      ROOT/'artifacts/starts/TestBase_A0_AT.json']},
        'notes':'Authorized GPT-6.1 Sol conceptual replication. Unknown token usage and dollar cost remain explicit.'}
    return record


def save_record(record):
    directory=ROOT/'runs'/record['run_id'];target=directory/'run_record.json'
    text=json.dumps(record,ensure_ascii=False,indent=2)+'\n'
    if target.exists():assert target.read_text()==text,'Never silently replace a different record'
    else:target.write_text(text)
    for filename in ['runs_index.csv','run_queue.csv']:
        path=ROOT/'runs'/filename
        with path.open(newline='') as f:
            reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
        row=next((r for r in rows if r['run_id']==record['run_id']),None)
        if row is None:
            assert filename=='runs_index.csv'
            row={k:str(record[k]) for k in fields if k in record};rows.append(row)
        row['status']='done'
        if filename=='runs_index.csv':row['record_path']=str(target.relative_to(ROOT))
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run_id');args=parser.parse_args()
    record=build(args.run_id)
    assert record==build(args.run_id),'Record construction must be deterministic'
    save_record(record)
    print(json.dumps({'run_id':args.run_id,'status':'done','n_valid_nodes':record['n_valid_nodes']}))
