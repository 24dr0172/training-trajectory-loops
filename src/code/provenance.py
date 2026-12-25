"""Validate local design records, training draws and run metadata without PyTorch."""
from datetime import datetime
import hashlib
import json
import math
import numpy as np
from metrics import PROJECT, DATA, rows


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify():
    source = PROJECT / 'provenance'
    locked = {}
    for line in (source/'LOCK.sha256').read_text().splitlines():
        expected, path = line.split('  ')
        f = source/path
        assert digest(f) == expected, path
        locked[f.name] = expected
    assert 'resnet20_protocol.md' in locked
    for line in (source/'noise/SHA256SUMS').read_text().splitlines():
        expected, path = line.split('  ')
        assert digest(source/'noise'/path)==expected,path
    recorded = datetime.fromisoformat((source/'LOCK.time').read_text().strip())
    for seed in (19001, 19002, 19003):
        folder = DATA/'resnet20'/str(seed)
        start, logs, end = [json.loads((folder/f'{key}.json').read_text())
                            for key in ('start','epochs','complete')]
        assert start['lock'] == end['lock'] == locked
        assert recorded <= datetime.fromisoformat(start['start']) < datetime.fromisoformat(end['end'])
        assert start['seed'] == end['seed'] == seed
        assert sum(math.prod(shape) for _,shape in start['parameters']) == start['weights'] == 269722
        assert sum(math.prod(shape) for _,shape in start['named_buffers']) == start['buffers'] == 1395
        assert digest(folder/'epochs.json') == end['epochs_sha256']
        assert len(logs) == end['epoch_count'] == 200
        for epoch, row in enumerate(logs, 1):
            rng = np.random.default_rng([seed, epoch])
            plan = np.vstack([rng.permutation(50000), rng.integers(9,size=(2,50000)),
                              rng.integers(2,size=50000)]).astype('<i8')
            assert epoch == row['epoch']
            assert hashlib.sha256(plan.tobytes()).hexdigest() == row['order_and_crop_sha256']
            assert abs(row['rate']-.0005*(1+math.cos(math.pi*(epoch-1)/200))) < 1e-14
    checks = rows(source/'accuracy_checks.csv')
    assert len(checks)==5 and all(abs(int(row['strict'])) in (2,3) for row in checks)
    assert {row['run'] for row in checks} <= {row['run'] for row in rows(DATA/'cohort/recipes.csv')}
    print('Verified local design files and 600 training plans. Checked five accuracy differences.')


if __name__ == '__main__':
    verify()
