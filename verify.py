"""Verify the standalone research release."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
NAME = 'trajectory_returns_2026-12-25'

def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()

def verify(stream, expected, label):
    if digest(stream) != expected:
        raise SystemExit(f'Checksum mismatch for {label}')

def main():
    for filename in (NAME + '.zip.sha256',):
        for line in (HERE / filename).read_text().splitlines():
            expected, relative = line.split('  ', 1)
            with (HERE / relative).open('rb') as stream:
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
        # This record predates the release manifest. Check it independently
        # so a later documentation edit cannot silently invalidate a frozen file.
        record = NAME + '/provenance/supervised/pre-training.sha256'
        frozen = archive.read(record).decode().splitlines()
        targets = set()
        for line in frozen:
            expected, relative = line.split()
            if relative in targets:
                raise SystemExit(f'Duplicate pre-training entry for {relative}')
            targets.add(relative)
            with archive.open(NAME + '/' + relative) as stream:
                verify(stream, expected, f'{relative} (pre-training record)')
        if len(targets) != 4:
            raise SystemExit('Expected four pre-training checksums.')
        print('All four files match the pre-training record.')
        print(f'All {len(lines)} research files verified. No manuscript or source archive included.')

if __name__ == '__main__':
    main()
