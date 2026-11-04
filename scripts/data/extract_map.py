"""Extract an SC2 MPQ map without changing the original archive."""
import argparse
import hashlib
import json
from pathlib import Path

from mpyq import MPQArchive

# mpyq cannot decompress some image entries ("Unsupported compression type").
# Rules never read media, so those are recorded in the manifest but do not fail
# the extraction; any other unreadable entry still does.
MEDIA = {'.png', '.dds', '.tga', '.jpg', '.jpeg', '.blp', '.m3', '.m3a', '.ogg', '.wav', '.mp3', '.ogv'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('map', type=Path)
    parser.add_argument('--output', type=Path, default=Path('extracted'))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    archive = MPQArchive(str(args.map), listfile=False)
    records = []
    try:
        listing = archive.read_file('(listfile)')
        if listing is None:
            raise RuntimeError('Archive has no listfile; complete enumeration is unavailable.')
        names = list(dict.fromkeys(listing.splitlines() + [b'(listfile)']))
        for raw_name in names:
            name = raw_name.decode('utf-8')
            record = {'path': name.replace('\\', '/')}
            try:
                target = (root / record['path']).resolve()
                if root not in target.parents:
                    raise ValueError('Unsafe archive path')
                data = archive.read_file(raw_name)
                if data is None:
                    raise ValueError('Listed entry could not be read')
                entry = archive.get_hash_table_entry(raw_name)
                expected = archive.block_table[entry.block_table_index].size
                if len(data) != expected:
                    raise ValueError('Decompressed size mismatch: {} != {}'.format(len(data), expected))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                record.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
            except Exception as exc:
                record['error'] = '{}: {}'.format(type(exc).__name__, exc)
            records.append(record)
    finally:
        archive.file.close()
    manifest = {'source': str(args.map), 'source_sha256': hashlib.sha256(args.map.read_bytes()).hexdigest(), 'files': records}
    (root / 'extraction_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    unreadable = [r for r in records if 'error' in r]
    failures = [r for r in unreadable if Path(r['path']).suffix.lower() not in MEDIA]
    print('Extracted {} / {} files to {}'.format(len(records)-len(unreadable), len(records), root))
    for record in unreadable:
        print(('FAILED ' if record in failures else 'skipped media ') + json.dumps(record, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
