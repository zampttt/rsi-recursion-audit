"""Read the public source archive without requiring a second full local copy.

This only handles data. It never imports or executes downloaded agent code.
Each HTTP range is validated; extracted files retain the published zip bytes.
"""
import argparse
import hashlib
import io
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath

import requests

URL = 'https://drive.usercontent.google.com/download?id=1AgknV7MmrzoCfqiUyNN9nCwqpC2vPPf_&export=download&confirm=t'


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url=URL):
        self.url = url
        self.session = requests.Session()
        self.pos = 0
        with self.session.get(url, headers={'Range': 'bytes=0-0'}, timeout=60, stream=True) as response:
            if response.status_code != 206:
                raise RuntimeError(f'Range request failed: HTTP {response.status_code}')
            content_range = response.headers['Content-Range']
            if not content_range.startswith('bytes 0-0/'):
                raise RuntimeError(f'Wrong range: {content_range}')
            self.size = int(content_range.rsplit('/', 1)[1])
        self.transferred_bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        target = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        if target < 0:
            raise ValueError('negative seek')
        self.pos = target
        return self.pos

    def read(self, length=-1):
        if length < 0:
            length = self.size - self.pos
        length = min(length, self.size - self.pos)
        if length <= 0:
            return b''
        if length > 256 * 1024 * 1024:
            raise ValueError('Refusing a range larger than 256 MiB')
        start, end = self.pos, self.pos + length - 1
        expected_range = f'bytes {start}-{end}/{self.size}'
        response = self.session.get(self.url, headers={'Range': f'bytes={start}-{end}'}, timeout=120, stream=True)
        try:
            if response.status_code != 206 or response.headers.get('Content-Range') != expected_range:
                raise RuntimeError(f'Wrong range response: HTTP {response.status_code}, {response.headers.get("Content-Range")}')
            data = response.raw.read(length + 1)
            if len(data) != length:
                raise RuntimeError(f'Short/long range: {len(data)} != {length}')
        finally:
            response.close()
        self.pos += length
        self.transferred_bytes += length
        return data


def safe_target(root, filename):
    member = PurePosixPath(filename)
    if member.is_absolute() or '..' in member.parts or '\\' in filename:
        raise ValueError(f'Unsafe archive path: {filename}')
    target = root.joinpath(*member.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Escaping archive path: {filename}')
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--extract-list', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    remote = HTTPRangeReader()
    with zipfile.ZipFile(remote) as archive:
        infos = archive.infolist()
        index = {'url': URL, 'archive_size_bytes': remote.size, 'entries': [
            {'path': info.filename, 'size': info.file_size, 'compressed_size': info.compress_size,
             'crc32': f'{info.CRC:08x}', 'offset': info.header_offset, 'is_directory': info.is_dir()}
            for info in infos
        ]}
        args.index.parent.mkdir(parents=True, exist_ok=True)
        args.index.write_text(json.dumps(index, indent=2) + '\n')
        print(json.dumps({'entries': len(infos), 'archive_bytes': remote.size,
                          'uncompressed_bytes': sum(x.file_size for x in infos),
                          'index_transfer_bytes': remote.transferred_bytes}), flush=True)
        if args.extract_list:
            if args.output is None:
                parser.error('--output required with --extract-list')
            requested = json.loads(args.extract_list.read_text())
            records = []
            for filename in requested:
                info = archive.getinfo(filename)
                if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f'Expected regular file: {filename}')
                target = safe_target(args.output, filename)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    existing = target.read_bytes()
                    import zlib
                    if len(existing) == info.file_size and zlib.crc32(existing) == info.CRC:
                        data = existing
                    else:
                        raise ValueError(f'Existing file differs: {target}')
                else:
                    data = archive.read(info)  # zipfile validates the original CRC
                    target.write_bytes(data)
                records.append(f'{hashlib.sha256(data).hexdigest()}  {filename}\n')
                print(json.dumps({'extracted': filename, 'bytes': len(data)}), flush=True)
            (args.output / 'MANIFEST.sha256').write_text(''.join(records))


if __name__ == '__main__':
    main()
