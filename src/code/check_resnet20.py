"""Independent check without edge collapse, using dense Rips and classical scaling.

This optional, slower check uses only the compact data and compares the two
planes, original diagrams, interval searches and flags against the CSV.
"""
import argparse

import numpy as np
from scipy.spatial.distance import pdist, squareform

from metrics import DATA, TABLES, rows as read, bars as h1


def verify_space(d, row, prefix, slots):
    bars=h1(d)
    assert len(bars)==int(row[prefix+'bars'])
    ratios=[t/b for b,t in bars if b>0]
    ratio=max(ratios,default=1.)
    np.testing.assert_allclose(ratio,float(row[prefix+'q']),rtol=2e-7,atol=1e-9)
    peak=np.maximum.accumulate(np.triu(d),axis=1)
    best=1-np.min(np.divide(d,peak,where=peak>0,out=np.ones_like(d)))
    i,k=[int(np.flatnonzero(slots==int(row[prefix+f]))[0]) for f in ('start','end')]
    assert i<k and peak[i,k]>0
    np.testing.assert_allclose([best,1-d[i,k]/peak[i,k]],float(row[prefix+'best']),atol=1e-8,rtol=1e-7)
    return len(bars),ratio,best


def verify(seed, table):
    d=squareform(np.load(DATA/'resnet20'/str(seed)/'distances.npy'))
    rows=[x for x in read(table) if int(x['seed'])==seed]
    assert len(rows)==8
    flags=[]
    for r in (1,2,5,10):
        slots=np.arange(10//r,2001,10//r)
        s=d[np.ix_(slots-1,slots-1)]
        # Compute the full eigensystem rather than requesting leading eigenpairs.
        a=-.5*s**2
        a-=a.mean(0)
        a-=a.mean(1)[:,None]
        lam,u=np.linalg.eigh(a)
        y=u[:,-3:][:,::-1]*np.sqrt(lam[-3:][::-1])
        pair=[x for x in rows if int(x['per_epoch'])==r]
        assert len(pair)==2
        nf,_,rf=verify_space(s,pair[0],'full_',slots)
        for j,name in enumerate(('PC1-PC2','PC2-PC3')):
            row,=[x for x in pair if x['plane']==name]
            assert all(row[k]==pair[0][k] for k in row if k.startswith('full_'))
            p=squareform(pdist(y[:,j:j+2]))
            np_,q,rp=verify_space(p,row,'plot_',slots)
            assert int(row['n'])==len(slots)
            np.testing.assert_allclose(float(row['variance']),lam[::-1][j:j+2].sum()/lam.sum())
            gap=1-1/q-rf
            np.testing.assert_allclose([100*gap,100*(rp-rf)], [float(row['gap_pp']),float(row['direct_pp'])],
                                       rtol=1e-7,atol=1e-6)
            assert int(row['only_in_projection'])==int(nf==0 and np_>0)
            assert int(row['flag'])==int(gap>1e-6)
            if j==0:
                flags.append(gap>1e-6)
        print(seed,r,'per epoch, both planes verified without simplification',flush=True)
    return all(flags)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,choices=(19001,19002,19003))
    args=p.parse_args()
    seeds=(args.seed,) if args.seed else (19001,19002,19003)
    for s in seeds:
        success=verify(s,TABLES/'resnet20.csv')
        row,=[x for x in read(TABLES/'resnet20_seeds.csv') if int(x['seed'])==s]
        assert int(row['primary_all_rates'])==int(success)
