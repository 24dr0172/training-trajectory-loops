"""Finite regression checks for the constructions. They do not replace the proofs."""
from itertools import permutations
import numpy as np
from scipy.linalg import block_diag
from ripser import ripser
from metrics import OUT, bars, dist, write
from check_intervals import intervals



def block(b, d, cross):
    m = int((d/b)**2)
    lam = (d/b)**2 - m
    n = 3*m + 2
    diff = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
    points = np.c_[b*np.sqrt((1-lam)/2)*(diff<m),
                   b*np.sqrt(lam/2)*(diff<=m),
                   np.full(n,np.sqrt((cross**2-d**2)/2))]
    np.testing.assert_allclose(dist(points)**2, np.minimum(np.minimum(diff,n-diff)*b**2,d**2),atol=1e-12)
    return points


def expected_diagram(x, expected):
    # Ignore only near-diagonal numerical artifacts and check multiplicities.
    for raw in (bars(x),ripser(x,distance_matrix=True,coeff=2,maxdim=1)['dgms'][1]):
        actual=sorted((float(b),float(d)) for b,d in raw if d-b>1e-6)
        np.testing.assert_allclose(actual,sorted(expected),rtol=1e-6,atol=1e-6)


def checks():
    for case,p in [('empty',[]),('single',[(1,1.5)]),('integer',[(1,2)]),
                   ('mixed',[(.8,1.25),(1,2),(1,2),(3,3.5)])]:
        c=5.
        base=block_diag(*(block(b,d,c) for b,d in p)) if p else np.array([[c/np.sqrt(2)]])
        target=max((1-b/d for b,d in p),default=0.)
        if case=='single':
            original=dist(base)
            for order in permutations(range(len(base))):
                d=original[np.ix_(order,order)]
                np.testing.assert_allclose(intervals(d)[1].max(),target,atol=1e-12)
        for t in [target, (1+target)/2, .99, 1.]:
            angle=2*np.arcsin((1-t)/np.sqrt(2))
            pair=c/np.sqrt(2)*np.array([[1.,0.],[np.cos(angle),np.sin(angle)]])
            # Two orders of the same cloud, first adjacent then separated.
            together=dist(block_diag(pair,base))
            ix=[0,*range(2,len(together)),1]
            apart=together[np.ix_(ix,ix)]
            for mat,best in [(together,target),(apart,t)]:
                expected_diagram(mat,p)
                np.testing.assert_allclose(intervals(mat)[1].max(),best,atol=1e-12)
            yield dict(case=case,n=len(apart),bars=len(p),B=target,adjacent=intervals(together)[1].max(),
                       separated=intervals(apart)[1].max(),target=t)


def pca_example(n=2000,m=8):
    # Theorem 3, with n points on the flat semicircle and m on the rising arc.
    t=np.r_[np.linspace(0,np.pi,n), np.pi+np.pi*np.arange(1,m+1)/(m+1)]
    x=np.c_[np.cos(t),np.sin(t),np.maximum(0,t-np.pi)]
    original=dist(x)
    assert all(np.all(np.diff(row[i:])>0) for i,row in enumerate(original))
    assert intervals(original)[1].max()==0
    centered=x-x.mean(0)
    left,s,_=np.linalg.svd(centered,full_matrices=False)
    plot=dist(left[:,:2]*s[:2])
    values,vectors=np.linalg.eigh(centered.T@centered)
    np.testing.assert_allclose(plot,dist(centered@vectors[:,1:]),atol=1e-12)
    np.testing.assert_allclose(s**2,values[::-1])
    b,d=max(bars(plot),key=lambda pair:1-pair[0]/pair[1])
    assert d*d-b*b <= 2*s[2]**2
    return dict(flat=n,rising=m,variance=(s[:2]@s[:2])/(s@s),
                B=1-b/d,full_best=0,birth=b,death=d,plot_diameter=plot.max(),
                relative_death=d/plot.max(),squared_gap=d*d-b*b,
                twice_discarded_scatter=2*s[2]**2)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    write(OUT/'barcode_checks.csv',checks())
    write(OUT/'pca_check.csv',[pca_example()])
    print('PCA and all 40320 orders checked.')
