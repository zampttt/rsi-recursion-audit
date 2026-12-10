"""Check published transfer chains against the protocol's unmodified pin.

Only applies patches as data; never runs reconstructed agent code.
Retains failed checks and never silently repairs or filters patches.
"""
import hashlib
import argparse
import ast
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = '59a68f672dfb92c74aeb7e61535d776fb36e172d'
ENV = dict(os.environ, GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-readme-diagnostic', action='store_true',
                        help='Diagnostic only: apply upstream setup_initial_gen README transformation')
    args = parser.parse_args()
    kind = 'runtime_readme_diagnostic' if args.runtime_readme_diagnostic else 'pinned_check'
    archive = subprocess.check_output(['git', 'archive', PIN], cwd=ROOT/'external/HyperAgents', env=ENV)
    logroot = ROOT/'data/transfer_logs/home/jennyzzt/naturalizingAI/outputs_os/exps_transfer'
    records = []
    for j in range(1, 6):
        destination = ROOT/f'artifacts/reconstructed/{kind}_j{j}'
        destination.mkdir(parents=True, exist_ok=False)
        with tarfile.open(fileobj=io.BytesIO(archive), mode='r:') as tar:
            tar.extractall(destination, filter='data')
        if args.runtime_readme_diagnostic:
            # This is an isolated function from the reviewed pinned upstream code,
            # never a function from downloaded patches or reconstructed agents.
            upstream = subprocess.check_output(['git', 'show', f'{PIN}:utils/gl_utils.py'],
                                               cwd=ROOT/'external/HyperAgents', env=ENV).decode()
            tree = ast.parse(upstream)
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_readme_description')
            namespace = {}
            exec(compile(ast.Module(body=[function], type_ignores=[]), 'pinned_get_readme_description', 'exec'), namespace)
            (destination/'README.md').write_text(namespace['get_readme_description']())
        subprocess.run(['git', 'init', '-q'], cwd=destination, env=ENV, check=True)
        metadata = json.loads((logroot/f'hyp_wo_selfimp_transfer_{j}/gen_0/metadata.json').read_text())
        patch_files = [logroot/f'hyp_wo_selfimp_transfer_{j}/meta_patch_files'/Path(p).name
                       for p in metadata['prev_patch_files'] + metadata['curr_patch_files']]
        item = {'source_run_j': j, 'base_commit': PIN,
                'base_kind': 'pinned_plus_upstream_runtime_readme_diagnostic_only' if args.runtime_readme_diagnostic else 'unmodified_pinned_commit',
                'method': 'system patch dry-run, then apply without filtering', 'checks': [], 'passed': True}
        for path in patch_files:
            check = subprocess.run(['patch', '-C', '-f', '-p1', '-i', str(path)], cwd=destination,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            info = {'patch': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'exit_code': check.returncode, 'output': check.stdout}
            item['checks'].append(info)
            if check.returncode:
                item['passed'] = False
                break
            applied = subprocess.run(['patch', '-f', '-p1', '-i', str(path)], cwd=destination,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            info['apply_exit_code'] = applied.returncode
            info['apply_output'] = applied.stdout
            if applied.returncode:
                item['passed'] = False
                break
        records.append(item)
        print(json.dumps({'j': j, 'passed': item['passed'], 'checked_patches': len(item['checks']),
                          'failed_patch': item['checks'][-1]['patch'] if not item['passed'] else None}), flush=True)
    out = ROOT/f'reports/evidence/reconstruction_{kind}.json'
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
