"""Reconstruct coordinates by Cholesky factorisation and check degree-one diagrams in weight space for all 45 epoch-end paths."""
from metrics import DATA, TABLES, rows
if not __debug__:
    raise SystemExit("Run without optimization.")
from ripser import ripser
import numpy as np
from scipy.spatial.distance import squareform,pdist
runs={r['name']:float(r['best_full']) for r in rows(TABLES/'intervals.csv') if r['method']=='PC12'}
assert len(runs)==45
diff=[]
psd=[]
for name,expected in runs.items():
    if name.isdigit():
        d=squareform(np.load(DATA/'resnet20'/name/'distances.npy'))[9::10,9::10]
    else:
        G=np.load(DATA/'cohort'/(name+'__stepgram.npy'))
        # Construct coordinates via Cholesky and sum successive steps.
        C=np.linalg.cholesky(G)
        X=np.vstack([np.zeros(199),np.cumsum(C,axis=0)])
        d=squareform(pdist(X))
        psd.append(float(np.linalg.eigvalsh(G)[0]))
    best=0
    for i in range(199):
        peak=0
        for k in range(i+1,200):
            peak=max(peak,d[i,k])
            best=max(best,1-d[i,k]/peak)
    diff.append(abs(best-expected))
    alt=ripser(d/d.max(),distance_matrix=True,coeff=2,maxdim=1)['dgms'][1]
    assert len(alt)==0, (name,alt)
print('Independent diagrams empty:',len(diff),'Largest direct error:',max(diff),'Smallest Gram eigenvalue:',min(psd))
assert max(diff)<1e-10
