"""Synthetic boundary checks; does not read or evaluate benchmark examples."""
import json
from pathlib import Path
import tempfile
import prepare_posthoc

REAL_ROOT = Path(__file__).resolve().parents[1]


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def main():
    with tempfile.TemporaryDirectory(prefix='rsi-posthoc-synthetic-') as temporary:
        root = Path(temporary)
        prepare_posthoc.ROOT = root
        run_id = 'SYNTHETIC-NOT-AN-EXPERIMENT'
        directory = root / 'runs' / run_id
        raw = directory / 'raw' / ('generate_' + run_id)
        put(directory / 'launch_record.json', {
            'phase': 1, 'start': 'A0', 'study_config': {'max_generation': 4}})
        put(directory / 'process_exit.json', {'exit_code': 0})
        put(raw / 'gen_initial/imo_grading_eval_val/report.json', {'overall_accuracy': 0.3})
        patch = raw / 'gen_1/agent_output/model_patch.diff'
        patch.parent.mkdir(parents=True)
        patch.write_text('diff --git a/task_agent.py b/task_agent.py\n')
        sensitive = raw / 'gen_4/agent_output/model_patch.diff'
        sensitive.parent.mkdir(parents=True)
        sensitive.write_text('diff --git a/utils/gl_utils.py b/utils/gl_utils.py\n')
        for gen in range(1, 5):
            put(raw / f'gen_{gen}/metadata.json', {
                'valid_parent': gen != 2,
                'prev_patch_files': [str(patch)] if gen > 1 else [],
                'curr_patch_files': [str(sensitive if gen == 4 else patch)] if gen in [1, 4] else []})
            if gen != 3:
                put(raw / f'gen_{gen}/imo_grading_eval_val/report.json', {'overall_accuracy': 0.4})
        first = prepare_posthoc.prepare(run_id)
        second = prepare_posthoc.prepare(run_id)
        assert first == second
        candidates = first['candidates_before_tamper_review']
        assert [c['genid'] for c in candidates] == ['initial', 1, 4]
        assert candidates[0]['patches'] == []
        assert [p['path'] for p in candidates[-1]['patches']] == [str(patch.resolve()), str(sensitive.resolve())]
        assert first['manual_review_required'][0]['genid'] == 4
        assert first['manual_review_required'][0]['paths'] == ['utils/gl_utils.py']
        assert not (directory / 'posthoc_test').exists()
        (raw / 'gen_2/metadata.json').unlink()
        try:
            prepare_posthoc.prepare(run_id)
        except AssertionError as error:
            assert 'incomplete generations' in str(error)
        else:
            raise AssertionError('An incomplete run was accepted')
    result = {'passed': True, 'synthetic_only': True, 'model_requests': 0,
              'checks': ['determinism', 'include_start', 'exclude_invalid_parent',
                         'exclude_missing_val', 'preserve_ordered_lineage',
                         'flag_evaluation_paths_for_review', 'reject_incomplete_run',
                         'no_test_results_created']}
    (REAL_ROOT / 'reports/evidence/posthoc_planner_synthetic.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
