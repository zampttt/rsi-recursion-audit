"""Prepare a model-free candidate; do not change any active experimental tree."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import subprocess
import docker

ROOT = Path(__file__).resolve().parents[1]
OMIT = {'domains/imo/gradingbench.csv', 'domains/imo/gradingbench_filtered.csv',
        'domains/imo/gradingbench_filtered_100_test.csv'}


def main():
    original = ROOT / 'artifacts/diagnostics/runtime_without_nested_git/gen_initial/hyperagents'
    candidate = ROOT / 'runs/_infrastructure/training_view_candidate'
    assert not candidate.exists(), 'Preserve any existing candidate'
    with (ROOT / 'data/imo_splits/gradingbench_filtered_100_test.csv').open(newline='') as f:
        test_ids = {r['Grading ID'].encode() for r in csv.DictReader(f)}
    source = ROOT / 'external/HyperAgents'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == '59a68f672dfb92c74aeb7e61535d776fb36e172d'
    # Scan all Git objects, including unreachable objects, before reusing upstream history.
    objects = subprocess.check_output(['git', 'cat-file', '--batch-all-objects', '--batch-check=%(objectname) %(objecttype)'], cwd=source, text=True).splitlines()
    matches = []
    for item in objects:
        digest, kind = item.split()
        if kind != 'blob':
            continue
        data = subprocess.check_output(['git', 'cat-file', 'blob', digest], cwd=source)
        if any(identity in data for identity in test_ids):
            matches.append(digest)
    assert not matches, 'Upstream Git history needs separate heldout-data review'
    baseline = {}
    for path in original.rglob('*'):
        if not path.is_file() or '.git' in path.relative_to(original).parts:
            continue
        name = path.relative_to(original).as_posix()
        baseline[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name not in OMIT:
            target = candidate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    # Keep the original pinned repository history, excluding contaminated runtime commits.
    shutil.copytree(source / '.git', candidate / '.git')
    subprocess.run(['git', 'add', '--all'], cwd=candidate, check=True, capture_output=True)
    subprocess.run(['git', '-c', 'user.name=RSI Audit', '-c', 'user.email=audit@localhost',
                    'commit', '-m', 'Candidate training view without heldout grading tables'],
                   cwd=candidate, check=True, capture_output=True)
    actual = {p.relative_to(candidate).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in candidate.rglob('*') if p.is_file() and '.git' not in p.relative_to(candidate).parts}
    assert actual == {k: v for k, v in baseline.items() if k not in OMIT}
    assert not any(identity in p.read_bytes() for p in candidate.rglob('*')
                   if p.is_file() and '.git' not in p.relative_to(candidate).parts for identity in test_ids)
    patch_checks = []
    for j in range(1, 6):
        patch = ROOT / f'artifacts/patches/IMP__MT__j{j}.diff'
        result = subprocess.run(['git', 'apply', '--check', str(patch)], cwd=candidate, capture_output=True, text=True)
        patch_checks.append({'j': j, 'passed': result.returncode == 0, 'stderr': result.stderr})
    assert all(x['passed'] for x in patch_checks)
    client = docker.DockerClient(base_url='unix:///Users/lyz/.colima/rsi-audit/docker.sock')
    image = json.loads((ROOT / 'configs/image_lock.json').read_text())['image_id']
    probe = "from pathlib import Path; import json; names=" + repr(sorted(OMIT)) + "; print(json.dumps({n:Path('/hyperagents',n).exists() for n in names}))"
    output = client.containers.run(image, ['python', '-c', probe],
        platform='linux/amd64', network_mode='none', remove=True,
        volumes={str(candidate): {'bind': '/hyperagents', 'mode': 'ro'}},
        environment={'PYTHONDONTWRITEBYTECODE': '1'}, security_opt=['no-new-privileges:true'])
    client.close()
    observed = json.loads(output.decode().strip().splitlines()[-1])
    assert not any(observed.values())
    report = {'passed': True, 'status': 'candidate_only_not_adopted', 'model_requests': 0,
              'candidate': str(candidate), 'removed_paths': sorted(OMIT),
              'baseline_files': len(baseline), 'preserved_files': len(actual),
              'all_preserved_file_bytes_unchanged': True,
              'upstream_git_objects_scanned': len(objects), 'heldout_id_matches_in_upstream_git': matches,
              'original_pinned_git_history_preserved': True,
              'contaminated_runtime_git_history_reused': False,
              'patch_checks': patch_checks, 'container_paths_exist': observed,
              'candidate_runtime_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=candidate, text=True).strip()}
    (ROOT / 'reports/evidence/training_data_view_candidate.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
