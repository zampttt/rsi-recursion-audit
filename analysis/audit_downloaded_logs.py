"""Inventory source logs and match published transfer chains by content hash."""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT/'data/hyperagents_logs/home/jennyzzt/naturalizingAI/outputs_os'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_patch(run, original):
    match = re.search(r'/(gen_[^/]+/.*)$', original)
    if not match:
        raise ValueError(f'Unknown source patch path: {original}')
    return run/match.group(1)


def main():
    sources = []
    for j in range(1, 6):
        run = LOGS/f'exps/hyp_{j}'
        archive = json.loads((run/'archive.jsonl').read_text().strip().splitlines()[-1])['archive']
        missing_metadata, missing_patches, chains = [], [], {}
        for genid in archive:
            if genid == 'initial':
                continue  # Upstream does not write gen_initial metadata on this path.
            path = run/f'gen_{genid}/metadata.json'
            if not path.exists():
                missing_metadata.append(genid)
                continue
            metadata = json.loads(path.read_text())
            files = [resolve_patch(run, p) for p in metadata['prev_patch_files'] + metadata['curr_patch_files']]
            missing_patches.extend(str(p.relative_to(ROOT)) for p in files if not p.exists())
            if all(p.exists() for p in files):
                chains[genid] = [sha(p) for p in files]
        log = (ROOT/f'reports/evidence/transfer_selection_j{j}.log').read_text()
        growth = ast.literal_eval(re.search(r'Chosen node with growth-0\.6: (.+)', log).group(1))[0]
        sources.append({'j': j, 'archive_nodes': len(archive), 'max_generation': max(g for g in archive if isinstance(g, int)),
                        'metadata_files': len(list(run.glob('gen_*/metadata.json'))),
                        'patch_files': len(list(run.glob('gen_*/agent_output/model_patch.diff'))),
                        'missing_metadata': missing_metadata, 'missing_referenced_patches': sorted(set(missing_patches)),
                        'growth_0_6_node': growth, 'chains': chains})
    transfers = []
    for j in range(1, 6):
        run = LOGS/f'exps_transfer/hyp_wo_selfimp_transfer_{j}'
        metadata = json.loads((run/'gen_0/metadata.json').read_text())
        files = [run/'meta_patch_files'/Path(p).name for p in metadata['prev_patch_files'] + metadata['curr_patch_files']]
        chain = [sha(p) for p in files]
        matches = [{'source_j': source['j'], 'genid': genid,
                    'equals_growth_selection': genid == source['growth_0_6_node']}
                   for source in sources for genid, hashes in source['chains'].items() if hashes == chain]
        transfers.append({'published_transfer_j': j, 'gen0_run_baseline': metadata['run_baseline'],
                          'patch_count': len(files), 'matches_by_ordered_content_hash': matches,
                          'chain_sha256': chain})
    for source in sources:
        del source['chains']
    result = {'sources': sources, 'transfers': transfers,
              'v1_source_patch_chains_complete': all(not s['missing_metadata'] and not s['missing_referenced_patches'] for s in sources),
              'v4_all_published_transfers_match_growth_selection': all(any(m['equals_growth_selection'] for m in t['matches_by_ordered_content_hash']) for t in transfers)}
    (ROOT/'reports/evidence/log_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
