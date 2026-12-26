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
def construct(b, d, eps, rng=None):
    """Append the two points from Appendix A.3 and project by centred SVD."""
    radius = d/np.sqrt(3)
    turn = 2*np.pi/3
    beta = 2*np.arcsin(b/(2*radius))
    angles = [0.,turn,beta,2*turn]
    for start, stop in ((beta,turn),(turn,2*turn),(2*turn,2*np.pi)):
        count = int(np.ceil((stop-start)/beta))
        angles.extend(np.linspace(start,stop,count+1)[1:-1])
    if rng is not None:
        angles[3:] = rng.permutation(angles[3:])
    x = np.column_stack((radius*np.cos(angles),radius*np.sin(angles)))
    height = eps + max(2*radius,eps)*np.arange(len(x)-2)
    y = np.column_stack((x,np.r_[0.,0.,height]))
    centered = y-y.mean(axis=0)
    scatter = centered.T@centered
    c = scatter[:2,2]
    v = scatter[2,2]
    T = 2*max(1.,np.sqrt(v),np.sqrt(np.linalg.norm(c)))
    assert T*T/2 > v + 2*(c@c)/(T*T)
    for j in (0,1):
        n = len(y)
        diameter = dist(y).max()
        length = 1.15*max(2*diameter,T)
        w = np.array([0.,0.,-(n+1)*c[j]/(n*length)])
        w[j] = length
        y = np.vstack((y,y.mean(axis=0)+w))
        assert dist(y[:,:2])[-1,:-1].min() > diameter
    centered = y-y.mean(axis=0)
    _,values,axes = np.linalg.svd(centered,full_matrices=False)
    assert values[1]>values[2] and np.linalg.norm(axes[:2,2])<1e-10
    return y,centered@axes[:2].T,centered@axes[2]

def equality():
    """Check the unique leading PCA plane, its bar and the minimum residual."""
    from itertools import product
    rng = np.random.default_rng(13179)
    errors = []
    for ratio,scale,shuffle in product((1.001,1.05,1.25,2**.5,1.5,2.,3.,5.,8.,12.),
                                       (0,.25,.75,.99,1,1.05,2.,5.),(False,True)):
        d = 1.
        b = d/ratio
        eps = scale*np.sqrt(d*d-b*b)
        y,x,z = construct(b,d,eps,rng if shuffle else None)
        P = dist(x)
        tree = gudhi.RipsComplex(distance_matrix=P).create_simplex_tree(max_dimension=2)
        tree.persistence(homology_coeff_field=2,min_persistence=1e-8)
        diagram = tree.persistence_intervals_in_dimension(1)
        assert diagram.shape==(1,2)
        np.testing.assert_allclose(diagram[0],(b,d),rtol=0,atol=1e-8)
        peak,_ = scan(P)
        i,k = np.where(np.triu((P<=b+1e-8)&(peak>=d-1e-8),1))
        assert (0,2) in set(zip(i,k))
        assert abs(abs(z[i]-z[k]).min()-eps)<1e-8
        observed = scan(dist(y))[1].max()
        errors.append(abs(observed-max(0.,1-np.hypot(b,eps)/d)))
    assert max(errors)<1e-8
    print(len(errors),'leading-plane equality checks. Largest error:',max(errors))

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
