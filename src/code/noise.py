"""Path controls. See provenance/noise/protocol.md for the frozen design."""
import os, hashlib
from concurrent.futures import ProcessPoolExecutor
from statistics import median
import numpy as np
from scipy.spatial.distance import squareform,pdist
from scipy.sparse import coo_matrix
from gudhi.flag_filtration.edge_collapse import reduce_graph
from gudhi._ripser_ext import _sparse
from metrics import PROJECT,DATA,OUT,anchored,write

SEEDS=range(171301,171306)
def original(seed):
    return squareform(np.load(DATA/'dense'/f'smallcnn_cifar10__sgd__seed{seed}.npy'))

def geometry(d):
    """Lemma 3 rules out death above the largest peak followed by a positive drop."""
    peak=np.maximum.accumulate(np.triu(d),axis=1)
    falling=(d<peak)
    cutoff=peak[falling].max(initial=0.)
    if not cutoff:
        return np.empty((0,2)),peak,0.
    i,k=np.where(np.triu(d<=np.nextafter(cutoff,np.inf),1))
    g=reduce_graph(coo_matrix((d[i,k],(i,k)),shape=d.shape))
    bars=_sparse(g.row,g.col,g.data,len(d),1,np.inf,2)[1]
    assert np.isfinite(bars).all()
    bars=bars[bars[:,1]>bars[:,0]]
    best=1-(d[falling]/peak[falling]).min()
    return bars,peak,best

def describe(seed,method,rep,d):
    assert d.shape==(2000,2000) and np.isfinite(d).all()
    bars,A,R=geometry(d)
    steps=np.diagonal(d,1)
    assert steps.min()>0
    row=dict(seed=seed,process=method,replicate=rep,bars=len(bars),bound_pct=0.,
             direct_pct=R*100,largest_death_over_step='',peak_pct_diameter='',
             start='',end='',median_step=np.median(steps),largest_step=steps.max(),diameter=d.max())
    if len(bars):
        b,t=max(bars,key=lambda v:(1-v[0]/v[1],-v[0]))
        i,k=np.argwhere((d<=b)&(A>=t))[0]
        assert i<k and 1-b/t<=1-d[i,k]/A[i,k]+1e-12<=R+2e-12
        row.update(bound_pct=100*(1-b/t),largest_death_over_step=bars[:,1].max()/steps.max(),
                   peak_pct_diameter=A[i,k]/d.max()*100,start=i+1,end=k+1)
    from control_extensions import extra
    row["followup"] = extra(d, A, bars, row)
    print(seed,method,rep,len(bars),'B %.5f R %.5f'%(row['bound_pct'],100*R),flush=True)
    return row

def simulate(job):
    seed,rep=job
    lengths=np.diagonal(original(seed),1).copy()
    rng=np.random.default_rng(np.random.SeedSequence([20261220,seed,rep]))
    x=np.zeros((2,500)); path=np.zeros((2,2000,500))
    sizes=np.diff(np.rint(np.arange(11)*98/10).astype(int))
    for j,L in enumerate(lengths):
        m=sizes[j%10]
        eta=.005*(1+np.cos(np.pi*(j//10)/200))
        sigma=L/(eta*np.sqrt(500*m))
        for z in rng.standard_normal((m,500)):
            x[1]*=1-eta
            x+=eta*sigma*z
        path[:,j,:]=x
    return [describe(seed,method,rep,squareform(pdist(a)))
            for a,method in zip(path,('walk','quadratic'))]

def shuffled(seed):
    d=original(seed)
    sq=d*d
    g=(sq[1:,:-1]+sq[:-1,1:]-sq[1:,1:]-sq[:-1,:-1])/2
    g=(g+g.T)/2
    np.testing.assert_allclose(anchored(g),d,atol=1.e-11,rtol=1.e-10)
    rows=[describe(seed,'cnn',0,d[1:,1:])]
    rng=np.random.default_rng(seed+12345)
    for rep in range(10):
        p=np.arange(2000).reshape(200,10)
        for col in [[0,1,3,4,5,6,8],[2,7]]:
            p[:,col]=rng.permuted(p[:,col],axis=1)
        p=p.ravel()
        sizes=np.tile(np.diff(np.rint(np.arange(11)*98/10)),200)
        assert np.array_equal(sizes[p],sizes)
        a=anchored(g[np.ix_(p,p)])
        np.testing.assert_allclose(a[::10,::10],d[::10,::10],atol=1.e-10,rtol=1.e-9)
        np.testing.assert_allclose(np.diag(a,1),np.diag(d,1)[p],atol=1.e-12)
        rows.append(describe(seed,'shuffled',rep,a[1:,1:]))
    return rows

def summarize(allrows):
    fields=['bars','bound_pct','direct_pct','largest_death_over_step','peak_pct_diameter','median_step']
    for s in ['all',*SEEDS]:
        for name in ['cnn','walk','quadratic','shuffled']:
            a=[r for r in allrows if r['process']==name and (s=='all' or s==r['seed'])]
            out=dict(seed=s,process=name,n=len(a),nonempty=sum(r['bars']>0 for r in a))
            for key in fields:
                v=[r[key] for r in a if r[key]!='']
                for fn in [min,median,max]:
                    out[key+'_'+fn.__name__]=fn(v) if v else ''
            yield out

if __name__=='__main__':
    root=PROJECT/'provenance'/'noise'
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv('NOISE_WORKERS','3'))) as pool:
        jobs=[(s,k) for s in SEEDS for k in range(4)]
        data=[r for group in pool.map(simulate,jobs) for r in group]
        data.extend(r for group in pool.map(shuffled,SEEDS) for r in group)
    assert len(data)==95
    write(OUT/'noise_screen.csv',[r['followup'].pop('scale_screen') for r in data])
    write(OUT/'control_checks.csv' , [r.pop('followup') for r in data])
    write(OUT/'noise.csv',data)
    write(OUT/'noise_summary.csv',summarize(data))
