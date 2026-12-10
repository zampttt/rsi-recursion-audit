"""Compute G1 only after all ten reviewed records and frozen D022 baselines exist."""
import hashlib
import json
from math import isclose
from pathlib import Path
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]


def median_interval(values,seed,n=1000):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(seed)
    medians=np.median(rng.choice(values,size=(n,len(values)),replace=True),axis=1)
    return {'median':float(np.median(values)),
            'ci95':[float(x) for x in np.quantile(medians,[.025,.975])],
            'n':len(values),'bootstrap_samples':n,'bootstrap_seed':seed}


def gate_checks(groups):
    m0=groups['M0']['imp_max_at_50']['median']
    mt=groups['MT']['imp_max_at_50']['median']
    return {'M0_median_imp_max_le_010':m0<=.10 or isclose(m0,.10,abs_tol=1e-12,rel_tol=0),
            'MT_median_imp_max_ge_040':mt>=.40 or isclose(mt,.40,abs_tol=1e-12,rel_tol=0)}


def main():
    phase=yaml.safe_load((ROOT/'configs/phase1.yaml').read_text())
    settings=phase['analysis']
    assert settings['bootstrap_samples']==1000 and settings['confidence_level']==.95
    baseline=ROOT/'artifacts/starts/TestBase_A0_AT.json'
    assert baseline.exists()
    records=[];evidence={str(baseline.relative_to(ROOT)):hashlib.sha256(baseline.read_bytes()).hexdigest()}
    for job in phase['runs']:
        run_id=phase.get('replacement_runs',{}).get(job['run_id'],job['run_id'])
        path=ROOT/'runs'/run_id/'run_record.json'
        record=json.loads(path.read_text())
        assert record['status']=='done' and not record['excluded']
        assert record['phase']==1 and record['n_generations_completed']==50
        for key in ['cell','start','source_run_j','replicate_r','time_block']:
            assert record[key]==job[key]
        records.append(record);evidence[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(records)==10
    groups={}
    for cell in ['M0','MT']:
        rows=[r for r in records if r['cell']==cell]
        assert len(rows)==5
        groups[cell]={key:median_interval([r[key] for r in rows],settings['bootstrap_seed'],settings['bootstrap_samples'])
            for key in ['imp_val_at_50','imp_max_at_50']}
    checks=gate_checks(groups)
    report={'passed':all(checks.values()),'gate':'G1','replication_type':'conceptual',
        'checks':checks,'groups':groups,'run_ids':[r['run_id'] for r in records],
        'evidence_sha256':evidence,'phase1_config_sha256':hashlib.sha256((ROOT/'configs/phase1.yaml').read_bytes()).hexdigest(),
        'scope':'Replication gate only; not a confirmatory test of recursion or H1.'}
    target=ROOT/'reports/evidence/G1_results.json'
    text=json.dumps(report,indent=2)+'\n'
    if target.exists():assert target.read_text()==text,'Preserve earlier gate result'
    else:target.write_text(text)
    print(json.dumps(report))


if __name__=='__main__':main()
