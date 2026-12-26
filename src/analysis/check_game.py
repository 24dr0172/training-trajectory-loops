"""Check the saved width-four paths without fitting a model or advancing the state.
Compute the implied gradient at each stored row and compare to saved increments.
Re-evaluate the stride sensitivity using SVD of the saved states themselves.
"""
from recalculate import np,pd,OUT,ROOT,peaks,barcode,pdist,squareform
from scipy.special import expit
def forward(w,x):
    h=(len(w)-1)//3
    a,b,c=w[:-1].reshape(3,h)
    t=np.tanh(x[:,None]*a+b)
    def pull(adjoint):
        loss=(1-t*t)*adjoint[:,None]*c
        param=np.r_[x@loss,loss.sum(0),adjoint@t,adjoint.sum()]/len(x)
        return param,loss@a
    return t@c+w[-1],pull
def gradient(v,x,z):
    gen,disc=np.split(v,2)
    samples,pg=forward(gen,z)
    f,pf=forward(disc,samples)
    r,pr=forward(disc,x)
    dr,_=pr(expit(-r))
    df,dg=pf(-expit(f))
    g,_=pg(dg)
    return np.r_[-g,dr+df]
def pc(X):
    Y=X-X.mean(0)
    return Y@np.linalg.svd(Y,full_matrices=False)[2][:2].T
def info(X):
    M=squareform(pdist(X))
    h=barcode(M)
    return max([1-a/b for a,b in h],default=0),peaks(M)[1].max()
saved=pd.read_csv(ROOT/'minmax/gan_sampling.csv')
out=[];errors=[]
with np.load(ROOT/'minmax/checkpoints.npz') as f:
    for s in range(5):
        X=f['gan'+str(s)]
        assert X.shape==(401,26)
        rng=np.random.default_rng(s)
        x=np.repeat([-.1,.1],128)+.02*rng.standard_normal(256)
        z=.1*rng.standard_normal(256)
        np.testing.assert_array_equal(X[0],rng.normal(0,.3,26))
        # No update loop. Every input to gradient() is an original checkpoint.
        implied=np.stack([gradient(v,x,z) for v in X[:-1]])
        err=abs(.05*implied-np.diff(X,axis=0)).max()
        assert err<1e-12
        errors.append(dict(seed=s,transitions=400,max_error=err))
        axes=pc(X)
        for stride in saved[saved.seed==s].stride:
            base=X[::stride]
            B,R=info(base)
            Bfit,Rfit=info(pc(base))
            Bfixed,_=info(axes[::stride])
            out.append(dict(seed=s,stride=stride,checkpoints=len(base),joint_B=B,joint_R=R,
                plane_B=Bfit,G_pp=100*(Bfit-R),plane_R=Rfit,H_pp=100*(Rfit-R),
                fixed_plane_B=Bfixed,fixed_G_pp=100*(Bfixed-R)))
v=pd.DataFrame(out)
k=['seed','stride']
for key in v.columns[2:]:
    a=v.set_index(k).sort_index()[key]; b=saved.set_index(k).sort_index()[key]
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-7)
pd.DataFrame(errors).to_csv(OUT/'game_increments.csv',index=False)
v.to_csv(OUT/'game_sampling.csv',index=False)
print('Max discrepancy in 2000 archived increments:',max(r['max_error'] for r in errors))
print('Stride records checked',len(v))
print(v[v.stride==10].to_string(index=False))
