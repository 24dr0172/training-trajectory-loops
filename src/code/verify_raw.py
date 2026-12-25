"""Optional check against the separately held trajectories directory."""
import argparse
import json
from pathlib import Path
import numpy as np
from metrics import DATA, anchored
from generation.compact import step_gram, rebuild
from provenance import digest, verify


def check(raw):
    verify()
    files = sorted(f for f in (raw/'cohort').glob('*.npy') if not f.stem.endswith('__metrics'))
    assert len(files) == 30
    for f in files:
        weights = np.load(f, mmap_mode='r')
        assert weights.shape[0] == 200 and weights.dtype == np.float32
        gram = np.load(DATA/'cohort'/(f.stem+'__stepgram.npy'))
        np.testing.assert_allclose(anchored(step_gram(weights)), anchored(gram), atol=1e-10, rtol=1e-8)
    print('Verified 30 epoch-end records', flush=True)
    for seed in ('19001','19002','19003'):
        root = raw/'resnet20'/seed
        meta = DATA/'resnet20'/seed
        done = json.loads((meta/'complete.json').read_text())
        for key in ('weights','buffers'):
            assert digest(root/(key+'.npy')) == done[key+'_sha256']
        weights = np.load(root/'weights.npy', mmap_mode='r')
        assert weights.shape == (2000,269722) and weights.dtype == np.float32
        np.testing.assert_allclose(rebuild(weights), np.load(meta/'distances.npy'), atol=1e-10, rtol=1e-8)
        print('Verified ResNet-20',seed,flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without Python optimization.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectories', type=Path)
    check(parser.parse_args().trajectories)
