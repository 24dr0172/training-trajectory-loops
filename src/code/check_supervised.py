"""Optional cross-check of the complete filtration and the four spacing rules."""
import argparse
from scipy.spatial.distance import squareform
import numpy as np
from metrics import DATA, TABLES, bars, rows
from supervised import PILOTS, COHORT1

def check(names):
    reference=rows(TABLES/'supervised_grid.csv')
    for name in names:
        paths=[r for r in reference if r['run']==name]
        assert len(paths)==4
        a=squareform(np.load(DATA/'dense'/(name+'.npy')))
        for r in paths:
            rate=int(r['rate'])
            step=10//rate
            d=a[step::step,step::step]
            assert d.shape==(200*rate,200*rate)
            z=bars(d)
            z=z[z[:,1]>z[:,0]]
            assert len(z)==int(r['bars'])
            b,t=max(z,key=lambda a:(1-a[0]/a[1],-a[0]),default=(0.,0.))
            B=1-b/t if t else 0.
            peak=np.maximum.accumulate(np.triu(d),axis=1)
            R=1-np.min(np.divide(d,peak,where=peak>0,out=np.ones_like(peak)))
            np.testing.assert_allclose([b,t,B,R,d.max()],
                [float(r[k]) for k in ('birth','death','B','R','diameter')],atol=1e-12,rtol=1e-12)
            print(name,rate,'saves per epoch. All edges retained. Verified',len(z),'bars and direct maximum.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-only',action='store_true')
    check(PILOTS if parser.parse_args().archive_only else PILOTS+COHORT1)
