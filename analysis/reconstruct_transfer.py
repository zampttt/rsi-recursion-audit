"""Merge complete published chains on the approved, upstream-initialized base.

Only reviewed pinned setup code runs on the host. Reconstructed code is data.
GNU patch behavior is preserved, including any backup files it creates.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
PIN = '59a68f672dfb92c74aeb7e61535d776fb36e172d'
ENV = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null',
           PYTHONDONTWRITEBYTECODE='1')


def run(argv, cwd, **kw):
    return subprocess.run(argv, cwd=cwd, env=ENV, check=True, capture_output=True, **kw)


def tree(directory):
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob('*')) if p.is_file()
            and '.git' not in p.relative_to(directory).parts}


def main():
    work = ROOT/'artifacts/reconstructed/approved_runtime'
    work.mkdir(exist_ok=False)
    source = work/'pinned_source'
    source.mkdir()
    archive = run(['git', 'archive', PIN], ROOT/'external/HyperAgents').stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter='data')
    run(['git', 'init', '-q'], source)
    # Execute the exact pinned setup, with its native domain filtering and README.
    setup = ('from utils.gl_utils import setup_initial_gen; '
             'print(setup_initial_gen(' + repr(str(work/'base')) +
             ', ["imo_grading"], copy_eval=False, optimize_option="only_agent", '
             'run_baseline="no_selfimprove", eval_test=False, edit_select_parent=False))')
    result = run([sys.executable, '-c', setup], source)
    (work/'setup.log').write_bytes(result.stdout + result.stderr)
    base = work/'base/gen_initial/hyperagents'
    base_tree = tree(base)
    (work/'base_tree.json').write_text(json.dumps(base_tree, indent=2)+'\n')
    logroot = ROOT/'data/transfer_logs/home/jennyzzt/naturalizingAI/outputs_os/exps_transfer'
    output = ROOT/'artifacts/patches'
    output.mkdir(exist_ok=True)
    records = []
    hashes = []
    for j in range(1, 6):
        destination = work/f'MT_j{j}'
        shutil.copytree(base, destination)
        meta = json.loads((logroot/f'hyp_wo_selfimp_transfer_{j}/gen_0/metadata.json').read_text())
        paths = [logroot/f'hyp_wo_selfimp_transfer_{j}/meta_patch_files'/Path(p).name
                 for p in meta['prev_patch_files'] + meta['curr_patch_files']]
        record = {'j': j, 'base_commit': PIN, 'baseline': 'upstream_setup_initial_gen',
                  'patch_program': run(['gpatch', '--version'], ROOT).stdout.decode().splitlines()[0],
                  'chain': []}
        for path in paths:
            applied = run(['gpatch', '-p1', '-i', str(path)], destination)
            record['chain'].append({'path': str(path.relative_to(ROOT)),
                'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'stdout': applied.stdout.decode(), 'stderr': applied.stderr.decode()})
        run(['git', 'add', '--all'], destination)
        merged = run(['git', 'diff', '--cached', '--binary', 'HEAD'], destination).stdout
        if not merged:
            raise RuntimeError(f'Empty merged patch j={j}')
        sha = hashlib.sha256(merged).hexdigest()
        for label in [f'IMP__MT__j{j}.diff', f'START__AT__j{j}.diff']:
            with (output/label).open('xb') as f:
                f.write(merged)
            hashes.append(f'{sha}  {label}\n')
        # Independent replay verifies merged patch includes every added file.
        replay = work/f'replay_j{j}'
        shutil.copytree(base, replay)
        replay_result = run(['gpatch', '-p1', '-i', str(output/f'IMP__MT__j{j}.diff')], replay)
        assert tree(replay) == tree(destination), f'Replay tree mismatch j={j}'
        record.update(merged_sha256=sha, merged_replay_tree_equal=True,
                      files_changed=[p for p in sorted(set(base_tree)|set(tree(destination)))
                                     if base_tree.get(p) != tree(destination).get(p)],
                      backup_files=[p for p in tree(destination) if p.endswith('.orig')])
        records.append(record)
        print(json.dumps({'j':j, 'patches':len(paths), 'sha256':sha,
                          'backup_files':record['backup_files'], 'replay_equal':True}), flush=True)
    (output/'SHA256SUMS').write_text(''.join(hashes))
    (ROOT/'reports/evidence/reconstruction_approved_runtime.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
