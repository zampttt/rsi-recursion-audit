"""Model-free check of the original test initializer from an isolated baseline."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'orchestration'))
from training_view import files,validate_copy_root


def main():
    run='S1A-SMOKE-ISO1-M0-A0-r1'
    baseline=ROOT/'runs'/run/'raw'/('generate_'+run)/'gen_initial/hyperagents'
    guard=validate_copy_root(baseline)
    output=ROOT/'runs/_infrastructure/posthoc_source_validation'
    assert not output.exists(), 'Preserve prior validation artifacts'
    source=ROOT/'external/HyperAgents'
    sys.dont_write_bytecode=True
    os.chdir(source);sys.path.insert(0,str(source))
    from utils.gl_utils import setup_initial_gen
    runtime,commit=setup_initial_gen(str(output),domains=['imo_grading'],
        copy_root_dir=str(baseline),subsets=['_filtered_100_test'],copy_eval=False)
    actual=files(Path(runtime))
    expected=files(ROOT/'artifacts/diagnostics/runtime_without_nested_git/gen_initial/hyperagents')
    assert actual==expected and len(actual)==65
    path=Path(runtime)/'domains/imo/gradingbench_filtered_100_test.csv'
    assert path.read_bytes()==(ROOT/'data/imo_splits/gradingbench_filtered_100_test.csv').read_bytes()
    report={'passed':True,'runtime':runtime,'runtime_commit':commit,
        'original_initialized_tree_bytes_equal':True,'runtime_files':len(actual),
        'test_split_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'host_copy_source_guard':guard,'model_requests':0,'test_model_evaluations':0,
        'note':'Only original initializer executed; no evolved code or evaluation model executed. Probe is never a training source.'}
    (ROOT/'reports/evidence/posthoc_source_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
