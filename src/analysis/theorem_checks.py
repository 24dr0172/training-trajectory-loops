"""Numerical checks of Theorem 2 and of the example before Theorem 3 (no input files)."""
import sys
import numpy as np, gudhi
from scipy.spatial.distance import pdist, squareform
def dist(x): return squareform(pdist(x))
def scan(d):
    a=np.maximum.accumulate(np.triu(d),axis=1)
    return a,np.triu(1-np.divide(d,a,out=np.ones_like(d),where=a>0),1)
def loops(d):
    # Lemma 2: no loop dies above the largest peak that is followed by a fall.
    a=np.maximum.accumulate(np.triu(d),axis=1); top=a[a>d].max(initial=0.)
    if top==0: return np.empty((0,2))
    if len(d)>150:
        from gudhi._ripser_ext import _full
        z=_full(np.ascontiguousarray((d+d.T)/2),1,np.inf,2)[1]; return z[z[:,1]-z[:,0]>1e-9]
    t=gudhi.SimplexTree.create_from_array(d,max_filtration=d.max())
    t.expansion(2); t.compute_persistence(homology_coeff_field=2)
    z=t.persistence_intervals_in_dimension(1); return z[z[:,1]-z[:,0]>1e-9] if len(z) else z
def construct(b,d,eps):
    q2=(d/b)**2; m=int(np.floor(q2+1e-12)); lam=max(q2-m,0); n=3*m+2
    block=lambda i,l: np.isin(np.arange(n),[(i+t)%n for t in range(l)]).astype(float)
    x=b*np.array([np.r_[np.sqrt((1-lam)/2)*block(i,m),np.sqrt(lam/2)*block(i,m+1)] for i in range(n)])
    z=np.zeros(n)
    for r in range(1,m+1): z[2*m+1+r]=np.sqrt(max(0,eps**2-b*b*(m-r)))
    return x,z
def equality():
    rng=np.random.default_rng(0)
    cases=[(1,1.5,np.sqrt(1.25))]+[(b,b*q,e*b*q) for b in (.3,1,2) for q in (1.01,1.2,2**.5,1.7,2,2.5,3,3.9) for e in (0,.05,.3,.6,.8,.95,1,1.3,3)]
    for _ in range(400):
        b=rng.uniform(.1,3); cases.append((b,b*rng.uniform(1.001,4),rng.uniform(0,10)))
    worst=0
    for b,d,e in cases:
        x,z=construct(b,d,e); P=dist(x); D=dist(np.c_[x,z]); A,_=scan(P); _,W=scan(D)
        Q=np.argwhere(np.triu((P<=b+1e-9)&(A>=d-1e-9),1))
        assert Q.tolist()==[[0,len(x)-1]]
        assert abs(np.sqrt(max(0,D[0,-1]**2-P[0,-1]**2))-e)<1e-6
        worst=max(worst,abs(W.max()-max(0,1-np.hypot(b,e)/d)))
        if len(x)<40:
            L=loops(P); assert len(L)==1 and np.allclose(L[0],(b,d),atol=1e-6)
    print(len(cases),'constructions: one loop, one qualifying segment, largest error in R* =',worst)

def lower_bound():
    rng=np.random.default_rng(1)
    tested=0
    for s in range(3000):
        n,k=rng.integers(5,13),rng.integers(3,6)
        X=rng.standard_normal((n,k)).cumsum(0) if s%2 else rng.standard_normal((n,k)); P,D=dist(X[:,:2]),dist(X); A,_=scan(P); _,W=scan(D)
        for b,d in loops(P):
            Q=np.triu((P<=b+1e-12)&(A>=d-1e-12),1); assert Q.any()
            res=np.sqrt(np.maximum(0,D[Q]**2-P[Q]**2)); assert (W[Q]>=1-np.hypot(b,res)/d-1e-9).all() and (W[Q]>=1-D[Q]/A[Q]-1e-9).all(); tested+=1
    print(tested,'random planar loops: every qualifying segment satisfies the lower bound')

def semicircle():
    t=np.r_[np.pi*np.arange(2000)/1999,np.pi+np.pi*np.arange(1,9)/9]
    X=np.c_[np.cos(t),np.sin(t),np.maximum(t-np.pi,0)]; Y=X-X.mean(0); U,S,V=np.linalg.svd(Y,full_matrices=False)
    P,D=dist(Y@V[:2].T),dist(X); A,_=scan(P); _,W=scan(D); L=loops(P); b,d=max(L,key=lambda z:z[1]/z[0])
    Q=np.triu((P<=b)&(A>=d),1); res=np.sqrt(np.maximum(0,D[Q]**2-P[Q]**2))
    print('variance',(S[:2]**2).sum()/(S**2).sum(),'loop',b,d,1-b/d,'death/diam',d/P.max(),'R* weights',W.max(),'segments',Q.sum(),'smallest residual',res.min(),'threshold',np.sqrt(d*d-b*b),'plot max',scan(P)[1].max())

if __name__=='__main__':
    for name in sys.argv[1:] or ['equality','lower_bound','semicircle']: globals()[name]()
