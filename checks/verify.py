"""Verify the standalone research release."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
NAME = 'trajectory_returns'

def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()

def verify(stream, expected, label):
    if digest(stream) != expected:
        raise SystemExit(f'Checksum mismatch for {label}')

def main():
    filename = NAME + '.zip'
    expected, relative = (HERE / (filename + '.sha256')).read_text().rstrip().split('  ', 1)
    if relative != filename:
        raise SystemExit('The checksum must name the research ZIP.')
    with (HERE / filename).open('rb') as stream:
        verify(stream, expected, relative)
    print('Research ZIP matches its SHA-256 checksum.')
    with ZipFile(HERE / (NAME + '.zip')) as archive:
        manifest = NAME + '/SHA256SUMS'
        lines = archive.read(manifest).decode().splitlines()
        expected_files = {manifest}
        for line in lines:
            expected, relative = line.split('  ', 1)
            path = NAME + '/' + relative
            if path in expected_files:
                raise SystemExit(f'Duplicate manifest entry for {path}')
            expected_files.add(path)
            with archive.open(path) as stream:
                verify(stream, expected, path)
        if sorted(archive.namelist()) != sorted(expected_files):
            raise SystemExit('ZIP entries differ from the manifest.')
        for name in expected_files:
            if '/paper/' in name.lower() or name.lower().endswith(('.tex','.pdf','.bib','.zip','.sty','.cls')):
                raise SystemExit('Unexpected document in research archive: '+name)
        # Check the study plans and code independently of the archive manifest.
        records = [
            ('provenance/supervised/pre-training.sha256', '', 4),
            ('provenance/LOCK.sha256', 'provenance/', 3),
            ('provenance/noise/SHA256SUMS', 'provenance/noise/', 2),
            ('momentum/frozen.sha256', 'momentum/', 7),
            ('step_size/frozen.sha256', 'step_size/', 8),
            ('step_size/analysis.sha256', 'step_size/', 3),
            ('followup/frozen.sha256', 'followup/', 11),
            ('followup/SHA256SUMS', 'followup/', 417),
        ]
        for record, base, count in records:
            targets = set()
            for row in archive.read(NAME + '/' + record).decode().splitlines():
                expected, relative = row.split('  ', 1)
                if relative in targets:
                    raise SystemExit(f'Duplicate entry in {record} for {relative}')
                targets.add(relative)
                with archive.open(NAME + '/' + base + relative) as stream:
                    verify(stream, expected, f'{base}{relative} ({record})')
            if len(targets) != count:
                raise SystemExit(f'Expected {count} entries in {record}.')
            print(f'{record} verified ({count} entries).')
        print(f'Verified all {len(lines)} research files. No manuscript files or nested ZIPs found.')

if __name__ == '__main__':
    main()
