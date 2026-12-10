"""Validate D025 with the unchanged upstream initializer, without model calls."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'orchestration'))
from training_view import validated_source, files, git_objects, OMIT


def main():
    source=validated_source()
    output=ROOT/'runs/_infrastructure/training_source_validation'
    assert not output.exists(), 'Preserve validation artifacts'
    sys.dont_write_bytecode=True
    os.chdir(source);sys.path.insert(0,str(source))
    from utils.gl_utils import setup_initial_gen
    directory,commit=setup_initial_gen(str(output),domains=['imo_grading'],copy_eval=False,
        optimize_option='only_agent',run_baseline='no_selfimprove',eval_test=False)
    directory=Path(directory)
    actual=files(directory)
    expected=files(ROOT/'runs/_infrastructure/training_view_candidate')
    assert actual==expected and len(actual)==62, 'Runtime differs from approved candidate'
    with (ROOT/'data/imo_splits/gradingbench_filtered_100_test.csv').open(newline='') as f:
        ids={r['Grading ID'].encode() for r in csv.DictReader(f)}
    objects=git_objects(directory)
    for item in objects:
        digest,kind=item.split()
        if kind=='blob':
            data=subprocess.check_output(['git','cat-file','blob',digest],cwd=directory)
            assert not any(i in data for i in ids), 'Heldout ID in initialized Git object'
    checks=[]
    for j in range(1,6):
        result=subprocess.run(['git','apply','--check',str(ROOT/f'artifacts/patches/IMP__MT__j{j}.diff')],
            cwd=directory,capture_output=True,text=True)
        checks.append({'j':j,'passed':result.returncode==0,'stderr':result.stderr})
    assert all(c['passed'] for c in checks)
    report={'passed':True,'authorization':'D025','source':str(source),'runtime':str(directory),
        'runtime_commit':commit,'runtime_files':len(actual),'candidate_bytes_equal':True,
        'git_objects_scanned':len(objects),'heldout_id_matches':0,'removed_paths':sorted(OMIT),
        'patch_checks':checks,'model_requests':0}
    (ROOT/'reports/evidence/training_source_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
