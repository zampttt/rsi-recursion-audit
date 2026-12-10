"""Extract selected, CRC-verified zip members via validated HTTP ranges.

The full central-directory inventory is produced by remote_logs.py first.
No downloaded code is executed. Output files are append-only on restart.
"""
import argparse
import bz2
import concurrent.futures
import hashlib
import json
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests
from remote_logs import safe_target


def fetch_group(group, archive, output):
    start = group[0]['offset']
    end = max(e['offset'] + e['span'] for e in group) - 1
    expected = f'bytes {start}-{end}/{archive["archive_size_bytes"]}'
    remaining = []
    records = []
    for entry in group:
        target = safe_target(output, entry['path'])
        if target.exists():
            data = target.read_bytes()
            if len(data) != entry['size'] or f'{zlib.crc32(data):08x}' != entry['crc32']:
                raise RuntimeError(f'Existing file differs: {entry["path"]}')
            records.append((entry['path'], hashlib.sha256(data).hexdigest()))
        else:
            remaining.append(entry)
    if not remaining:
        return records
    for attempt in range(4):
        try:
            with requests.get(archive['url'], headers={'Range': f'bytes={start}-{end}'}, timeout=90, stream=True) as response:
                if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                    raise RuntimeError(f'Invalid range response: {response.status_code}')
                block = response.raw.read(end - start + 2)
                if len(block) != end - start + 1:
                    raise RuntimeError('Incomplete range')
            break
        except (requests.RequestException, RuntimeError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    for entry in remaining:
        relative = entry['offset'] - start
        fields = struct.unpack_from('<4s5H3I2H', block, relative)
        signature, _, flags, method, _, _, _, _, _, name_len, extra_len = fields
        if signature != b'PK\x03\x04' or flags & 1:
            raise RuntimeError('Unsupported or invalid local zip header')
        filename = block[relative + 30:relative + 30 + name_len].decode('utf-8' if flags & 2048 else 'cp437')
        if filename != entry['path']:
            raise RuntimeError('Archive path/offset mismatch')
        payload_start = relative + 30 + name_len + extra_len
        payload = block[payload_start:payload_start + entry['compressed_size']]
        if len(payload) != entry['compressed_size']:
            raise RuntimeError('Insufficient range for compressed member')
        if method == 0:
            data = payload
        elif method == 8:
            data = zlib.decompress(payload, -15)
        elif method == 12:
            data = bz2.decompress(payload)
        elif method == 14:
            data = zipfile.LZMADecompressor().decompress(payload)
        else:
            raise RuntimeError(f'Unsupported compression: {method}')
        if len(data) != entry['size'] or f'{zlib.crc32(data):08x}' != entry['crc32']:
            raise RuntimeError(f'CRC/size mismatch: {entry["path"]}')
        target = safe_target(output, entry['path'])
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as f:
            f.write(data)
        records.append((entry['path'], hashlib.sha256(data).hexdigest()))
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--files', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    archive = json.loads(args.index.read_text())
    entries = sorted(archive['entries'], key=lambda e: e['offset'])
    requested = set(json.loads(args.files.read_text()))
    chosen = []
    for i, entry in enumerate(entries):
        if entry['path'] not in requested:
            continue
        next_offset = entries[i + 1]['offset'] if i + 1 < len(entries) else archive['archive_size_bytes']
        entry['span'] = min(next_offset - entry['offset'], 30 + len(entry['path'].encode('utf-8')) + 65535 + entry['compressed_size'])
        chosen.append(entry)
    if set(e['path'] for e in chosen) != requested:
        raise RuntimeError('Requested files missing from central directory')
    groups = []
    for entry in chosen:
        if groups and entry['offset'] - (groups[-1][-1]['offset'] + groups[-1][-1]['span']) < 32768 and entry['offset'] + entry['span'] - groups[-1][0]['offset'] < 2 * 1024 * 1024:
            groups[-1].append(entry)
        else:
            groups.append([entry])
    print(json.dumps({'files': len(chosen), 'range_groups': len(groups), 'expected_download_bytes': sum(max(e['offset'] + e['span'] for e in g) - g[0]['offset'] for g in groups)}), flush=True)
    records, errors = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fetch_group, group, archive, args.output): group for group in groups}
        for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                records.extend(future.result())
            except Exception as exc:
                errors.append({'paths': [e['path'] for e in futures[future]], 'error': str(exc)})
            if count % 20 == 0 or count == len(groups):
                print(json.dumps({'completed_groups': count, 'total_groups': len(groups), 'verified_files': len(records), 'failed_groups': len(errors)}), flush=True)
    (args.output / 'MANIFEST.sha256').write_text(''.join(f'{digest}  {filename}\n' for filename, digest in sorted(records)))
    (args.output / 'extraction_status.json').write_text(json.dumps({'requested_files': len(chosen), 'verified_files': len(records), 'errors': errors, 'index_sha256': hashlib.sha256(args.index.read_bytes()).hexdigest()}, indent=2) + '\n')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
