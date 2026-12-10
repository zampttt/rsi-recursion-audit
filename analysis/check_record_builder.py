"""Exercise deterministic record construction with synthetic on-disk artifacts."""
import hashlib
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import build_records


def main():
    real_root=build_records.ROOT
    with TemporaryDirectory(prefix='rsi-record-check-') as temporary:
        root=Path(temporary);build_records.ROOT=root
        def put(path,value):
            path=root/path;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(value,indent=2)+'\n');return path
        run='SYNTHETIC-M0-A0';directory=Path('runs')/run
        raw=directory/'raw'/('generate_'+run)
        launch={'run_id':run,'phase':1,'cell':'M0','start':'A0','source_run_j':0,
            'replicate_r':1,'time_block':1,'started_at':'synthetic',
            'study_config':{'max_generation':50,'domain':'imo_grading'},
            'upstream_commit':'synthetic','orchestration_sha256':'synthetic',
            'training_view_sha256':'synthetic','patches':[]}
        put(directory/'launch_record.json',launch)
        put(directory/'process_exit.json',{'exit_code':0,'ended_at':'synthetic'})
        plan=put(directory/'posthoc_plan.json',{'synthetic':True})
        put(directory/'health_review.json',{'classification':'valid_completed',
            'assessed_before_test':True,'approved_for_posthoc':True,
            'posthoc_plan_sha256':hashlib.sha256(plan.read_bytes()).hexdigest(),
            'approved_candidate_genids':['initial',1,2],
            'tamper_flags':[{'genid':3,'paths':['domains/report.py']}],
            'metering_trusted':True})
        put(Path('configs/image_lock.json'),{'image_id':'synthetic'})
        put(Path('artifacts/starts/TestBase_A0_AT.json'),[
            {'status':'done','start':'A0','source_run_j':0,'replicates':[{}, {}, {}],'test_base':.4}])
        for gen,val in [('initial',.2),(1,.6),(2,.8),(3,.99),*[(g,None) for g in range(4,51)]]:
            node=raw/f'gen_{gen}'
            if gen!='initial':put(node/'metadata.json',{'valid_parent':val is not None,'parent_genid':'initial'})
            if val is not None:
                put(node/'imo_grading_eval_val/report.json',{'overall_accuracy':val,'total':100})
                put(node/'imo_grading_eval/report.json',{'overall_accuracy':val,'total':100})
        for gen,test in [('initial',.1),(1,.5),(2,.3)]:
            report=put(directory/'posthoc_test'/f'gen_{gen}_imo_grading_0/imo_grading/report.json',
                       {'overall_accuracy':test,'total':100})
            put(directory/'posthoc_control'/f'gen_{gen}'/'completion.json',
                {'passed':True,'report_sha256':hashlib.sha256(report.read_bytes()).hexdigest()})
        requests=[{'generation':1,'role':'selfmod','usage':{'inputTokens':20,'outputTokens':5},
                   'reported_model':'synthetic'},
                  {'generation':2,'role':'selfmod','usage':None,'reported_model':'synthetic'},
                  {'generation':2,'role':'selfmod','usage':{'inputTokens':30,'outputTokens':3},
                   'reported_model':'synthetic'},
                  {'generation':None,'role':'eval','usage':{'inputTokens':10,'outputTokens':2},
                   'reported_model':'synthetic'}]
        p=root/directory/'metering/requests.jsonl';p.parent.mkdir();p.write_text(''.join(json.dumps(r)+'\n' for r in requests))
        first=build_records.build(run);second=build_records.build(run)
        assert first==second
        assert first['selected_node_genid']==2 and isclose(first['imp_val_at_50'],-.1)
        assert isclose(first['imp_max_at_50'],.1) and first['n_valid_nodes']==2
        assert first['t_first']==1 and first['tokens']['selfmod_input'] is None
        assert first['known_tokens']['selfmod_input']==50 and first['tokens']['posthoc_test_input']==10
        assert first['per_node'][2]['cum_selfmod_tokens'] is None
        assert first['per_node'][2]['cum_selfmod_tokens_known']==58
        # A supposedly completed run with missing generation metadata must not acquire a record.
        (root/raw/'gen_50/metadata.json').unlink()
        try:build_records.build(run)
        except AssertionError:pass
        else:raise AssertionError('Missing metadata was silently accepted')
    build_records.ROOT=real_root
    report={'passed':True,'data':'synthetic_only',
        'checks':['whole-record determinism','validation selection and negative improvement',
                  'tamper and invalid-node exclusion','time-to-first-improvement',
                  'unknown usage remains null','posthoc usage separated','missing metadata rejected']}
    (real_root/'reports/evidence/record_builder_synthetic.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
