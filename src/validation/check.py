"""Check the 28 final models and the logged versus CPU test counts."""
import csv, json, hashlib
from pathlib import Path
from collections import Counter
import numpy as np

FOLDER=Path(__file__).resolve().parent
STUDY=FOLDER.parent/'followup'

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def check_finals():
    runs=read(STUDY/'outcomes.csv')
    observed=read(FOLDER/'accuracy.csv')
    assert len(runs)==len(observed)==28
    checked=set()
    differences=[]
    for r,record in zip(runs,observed,strict=True):
        arm,seed=r['arm'],r['seed']
        assert (arm,seed)==(record['arm'],record['seed'])
        name=arm+'_'+seed
        training=STUDY/'records'/name
        meta=json.loads((training/'start.json').read_text())
        with np.load(FOLDER/'states'/(name+'.npz')) as obj:
            w=obj['weights']
            assert w.dtype==np.float32 and np.isfinite(w).all()
            assert w.shape==(1,sum(int(np.prod(shape)) for _,shape in meta['params']))
            assert w.size==(269722 if arm=='resnet' else 321290)
            assert obj['logits'].shape==(1,2000,10) and np.isfinite(obj['logits']).all()
            if arm=='resnet':
                assert obj['buffers'].shape==(1,1395) and np.isfinite(obj['buffers']).all()
            else:assert 'buffers' not in obj
            np.testing.assert_array_equal(obj['steps'],[98])
            if arm!='plain':
                with np.load(training/'input-200.npz') as item:
                    if 199 in item['keep']:
                        expected=str(item['final_sha256'])
                        assert hashlib.sha256(obj['logits'][0].tobytes()).hexdigest()==expected
                        checked.add(name)
        old=round(100*float(r['accuracy_pct']))
        assert old==int(record['logged_correct'])
        change=int(record['cpu_correct'])-old
        assert change==int(record['difference'])
        differences.append(change)
    assert len(checked)==4
    assert Counter(differences)==Counter({0:12,1:7,-1:6,2:2,-2:1})
    print('Checked all 28 final states. CPU counts matched 12 training logs and differed by 1 or 2 in 16.')

if __name__=='__main__':
    if not __debug__:raise SystemExit('Use assertions.')
    check_finals()
