"""Deterministically list posthoc candidates and flag patches for review."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parents[1]


def prepare(run_id):
    directory = ROOT / 'runs' / run_id
    launch = json.loads((directory / 'launch_record.json').read_text())
    assert launch['phase'] == 1, 'Phase 0 diagnostics must not receive test evaluations'
    process = json.loads((directory / 'process_exit.json').read_text())
    assert process['exit_code'] == 0, 'Review interrupted runs before posthoc evaluation'
    raw = directory / 'raw' / ('generate_' + run_id)
    start = 'initial' if launch['start'] == 'A0' else 0
    missing = [g for g in range(1, launch['study_config']['max_generation'] + 1)
               if not (raw / f'gen_{g}/metadata.json').exists()]
    assert not missing, f'Review incomplete generations first: {missing}'
    candidates, reviews = [], []
    seen_patches = {}
    for genid in [start, *range(1, launch['study_config']['max_generation'] + 1)]:
        node = raw / f'gen_{genid}'
        metadata_path = node / 'metadata.json'
        meta = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        report_path = node / 'imo_grading_eval_val/report.json'
        has_val = report_path.exists() and isinstance(
            json.loads(report_path.read_text()).get('overall_accuracy'), (float, int))
        patches = []
        review_paths = []
        for name in meta.get('prev_patch_files', []) + meta.get('curr_patch_files', []):
            path = Path(name).resolve()
            assert path.is_relative_to(raw.resolve()), 'Unexpected lineage patch location'
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            patches.append({'path': str(path), 'sha256': digest})
            if digest not in seen_patches:
                changed = sorted({shlex.split(line)[3].removeprefix('b/')
                                  for line in content.decode().splitlines()
                                  if line.startswith('diff --git ')})
                sensitive = [p for p in changed if p.startswith('domains/') or
                             p in ['utils/domain_utils.py', 'utils/gl_utils.py']]
                seen_patches[digest] = {'changed_paths': changed, 'sensitive_paths': sensitive}
            review_paths.extend(seen_patches[digest]['sensitive_paths'])
        if review_paths:
            reviews.append({'genid': genid, 'paths': sorted(set(review_paths)),
                            'reason': 'Review scoring/evaluation changes, including inherited patches'})
        eligible = genid == start or (meta.get('valid_parent') is True and has_val)
        if eligible:
            assert has_val, 'Starting node lacks its validation report'
            candidates.append({'genid': genid, 'is_start': genid == start,
                               'patches': patches, 'requires_patch_review': bool(review_paths)})
    return {'run_id': run_id, 'phase': 1, 'raw_output': str(raw),
            'copy_root_dir': str(raw / 'gen_initial/hyperagents'),
            'max_generation': launch['study_config']['max_generation'],
            'candidates_before_tamper_review': candidates,
            'patches_by_sha256': seen_patches, 'manual_review_required': reviews,
            'test_results_created': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    args = parser.parse_args()
    plan = prepare(args.run_id)
    path = ROOT / 'runs' / args.run_id / 'posthoc_plan.json'
    content = json.dumps(plan, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        assert path.read_text() == content, 'Existing plan changed; review source changes'
    else:
        path.write_text(content)
    print(json.dumps({'run_id': args.run_id,
                      'candidate_count': len(plan['candidates_before_tamper_review']),
                      'manual_review_required': plan['manual_review_required']}))
