"""Approved D025 training-only source; posthoc evaluation keeps original data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'external/HyperAgents'
DESTINATION = ROOT / 'runs/_infrastructure/training_source_v1'
MANIFEST = ROOT / 'configs/training_view.json'
OMIT = {'domains/imo/gradingbench.csv', 'domains/imo/gradingbench_filtered.csv',
        'domains/imo/gradingbench_filtered_100_test.csv'}


def files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and
            '.git' not in p.relative_to(root).parts and '__pycache__' not in p.relative_to(root).parts}


def git_objects(root):
    return subprocess.check_output(['git', 'cat-file', '--batch-all-objects',
                                    '--batch-check=%(objectname) %(objecttype)'], cwd=root, text=True).splitlines()


def prepare():
    assert not DESTINATION.exists() and not MANIFEST.exists(), 'Preserve existing versioned source view'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SOURCE, text=True).strip() == '59a68f672dfb92c74aeb7e61535d776fb36e172d'
    with (ROOT / 'data/imo_splits/gradingbench_filtered_100_test.csv').open(newline='') as f:
        ids = {r['Grading ID'].encode() for r in csv.DictReader(f)}
    objects = git_objects(SOURCE)
    for item in objects:
        digest, kind = item.split()
        if kind == 'blob':
            blob = subprocess.check_output(['git', 'cat-file', 'blob', digest], cwd=SOURCE)
            assert not any(i in blob for i in ids), 'Heldout ID in upstream Git object'
    original = files(SOURCE)
    def ignore(directory, names):
        relative = Path(directory).relative_to(SOURCE)
        return [n for n in names if n == '__pycache__' or (relative / n).as_posix() in OMIT]
    shutil.copytree(SOURCE, DESTINATION, ignore=ignore)
    actual = files(DESTINATION)
    assert actual == {k: v for k, v in original.items() if k not in OMIT}
    assert git_objects(DESTINATION) == objects
    # Includes Python sources, data, initial train/val outputs, and all other copied files.
    for path in actual:
        assert not any(i in (DESTINATION / path).read_bytes() for i in ids), 'Heldout ID in training source'
    manifest = {'authorization': 'D025', 'version': 'isolated_v1', 'source': str(DESTINATION),
                'original_source': str(SOURCE), 'removed_paths': sorted(OMIT),
                'original_file_count': len(original), 'preserved_file_count': len(actual),
                'preserved_files_sha256': actual, 'upstream_git_objects': objects,
                'original_commit': '59a68f672dfb92c74aeb7e61535d776fb36e172d',
                'branch': 'audit/pinned-59a68f6', 'heldout_id_scan_passed': True}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'source': str(DESTINATION), 'preserved_files': len(actual),
                      'removed_paths': sorted(OMIT), 'git_objects': len(objects)}))


def validated_source():
    manifest = json.loads(MANIFEST.read_text())
    source = Path(manifest['source'])
    assert manifest['authorization'] == 'D025' and manifest['heldout_id_scan_passed']
    assert files(source) == manifest['preserved_files_sha256'], 'Training view content changed'
    assert git_objects(source) == manifest['upstream_git_objects'], 'Training view Git history changed'
    assert all(not (source / p).exists() for p in OMIT)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == manifest['original_commit']
    assert subprocess.check_output(['git', 'symbolic-ref', '--short', 'HEAD'], cwd=source, text=True).strip() == manifest['branch']
    return source


def validate_copy_root(root):
    """Check the initial baseline before the upstream host helper copies its Git metadata."""
    root=Path(root)
    expected=ROOT/'runs/_infrastructure/training_source_validation/gen_initial/hyperagents'
    assert root.is_relative_to(ROOT/'runs') and root.name=='hyperagents'
    assert not any(p.is_symlink() for p in root.rglob('*')), 'Review symlinks before host-side copying'
    assert files(root)==files(expected), 'Initial baseline bytes changed; review before posthoc copying'
    def git_settings(base):
        selected=[]
        for name in ['config','config.worktree','commondir','shallow','objects/info/alternates']:
            p=base/'.git'/name
            if p.exists():selected.append(p)
        for name in ['hooks','info']:
            selected.extend(p for p in (base/'.git'/name).rglob('*') if p.is_file())
        return {p.relative_to(base/'.git').as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in selected}
    assert git_settings(root)==git_settings(expected), 'Initial Git execution settings changed'
    return {'root':str(root),'baseline_files_equal':True,'git_execution_settings_equal':True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'check'])
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        print(json.dumps({'validated_source': str(validated_source())}))
