"""Optional check with the five complete CNN training records in OUT."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from scipy.spatial.distance import squareform
from metrics import DATA, PROJECT, OUT
from supervised import COHORT1

def alternate_matrix(w):
    # Accumulate contributions to each new endpoint along columns of the
    # increment Gram matrix. This uses a different block size and summation
    # order from the release's distance function.
    n = len(w)-1
    g = np.zeros((n,n),dtype=np.float64)
    for j in range(0,w.shape[1],4096):
        v = np.diff(np.asarray(w[:,j:j+4096],dtype=np.float64),axis=0)
        g += v @ v.T
    sq = np.zeros((n+1,n+1),dtype=np.longdouble)
    for k in range(n):
        sq[:k+1,k+1] = sq[:k+1,k]+g[k,k]
        sq[:k,k+1] += 2*np.cumsum(g[k-1::-1,k] if k else [],dtype=np.longdouble)[::-1]
    assert sq.min()>=0
    return squareform(np.asarray(np.sqrt(sq+sq.T),dtype=float))

def check(folder,cache):
    name=folder.name
    assert name in COHORT1
    meta = json.loads((folder/'dense.json').read_text())
    assert meta['seed']==int(name[-6:]) and len(meta['epochs'])==200
    with np.load(folder/'panel.npz') as p:
        steps = list(p['steps'])
        labels = p['labels']
        assert steps==meta['steps']
        with np.load(PROJECT/'training/e3/out/smallcnn_cifar10_panelA.npz') as reference:
            for column in ('labels','ids'):
                np.testing.assert_array_equal(p[column],reference[column])
    w = np.load(folder/'weights.npy', mmap_mode='r')
    assert w.shape==(2001,321290)
    logits = np.load(folder/'logits.npy', mmap_mode='r')
    assert logits.shape==(2000,2000,10) and np.isfinite(logits).all()
    with np.load(folder/'dense_steps.npz') as stepslog:
        norms = stepslog['norms']
        losses = stepslog['losses']
    assert np.isfinite(norms).all() and np.isfinite(losses).all()
    for j,record in enumerate(meta['epochs']):
        assert float(losses[j].mean())==record['mean_loss']
        assert float(np.mean(logits[10*j+9].argmax(1)==labels))==record['panel_accuracy']
    print(name,'checking all pairs',flush=True)
    triangle = alternate_matrix(w)
    d = squareform(triangle)
    with np.load(DATA/'windows'/f"{meta['seed']}.npz") as saved:
        assert list(saved['epochs']) == meta['targets']
        triangles = saved['distances']
    for j,e in enumerate(meta['targets']):
        s=10*(e-1)
        with np.load(folder/f'epoch{e}.npz') as win:
            np.testing.assert_array_equal(win['logits'][steps],logits[s:s+10])
            np.testing.assert_array_equal(squareform(win['weight']),triangles[j])
            np.testing.assert_allclose(np.diag(win['weight'],1),norms[e-1],atol=1e-7,rtol=5e-5)
            np.testing.assert_allclose(win['weight'][np.ix_([0]+steps,[0]+steps)],
                                       d[s:s+11,s:s+11],atol=2e-10,rtol=1e-8)
    if cache:
        cache.mkdir(exist_ok=True,parents=True)
        np.save(cache/(name+'.npy'),triangle)
    else:
        np.testing.assert_allclose(triangle,np.load(DATA/'dense'/(name+'.npy')),atol=1e-11,rtol=1e-9)
    print(name,'verified all epochs and 41 windows,',len(triangle),'distances',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,action='append')
    p.add_argument('--cache',type=Path,help='save independently computed distances for comparison with the reference')
    args=p.parse_args()
    for name in COHORT1:
        if not args.seed or int(name[-6:]) in args.seed:
            check(args.out/name,args.cache)
