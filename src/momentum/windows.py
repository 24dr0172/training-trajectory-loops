"""Compare matched windows and simulate controls using the step lengths and other observed characteristics of each window."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import csv,sys,json,hashlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.spatial.distance import squareform,pdist
from scipy.sparse.csgraph import connected_components
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'window_checks'),str(ROOT/'code')]
from check_windows import project,representative,scan
from metrics import bars
OUT=ROOT/'work/momentum'
EPS=1e-6
EPOCHS=list(range(55,76))+list(range(91,111))
DIM=321290
REPS=20
def write(p,rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def matched(seed):
    orig=ROOT/f'followup/records/plain_{seed}'
    here=HERE/f'records/{seed}'
    load=lambda path:json.loads(path.read_text())
    a,b=[load(q/'start.json') for q in [orig,here]]
    assert a['initial_hash']==b['initial_hash'] and (a['momentum'],b['momentum'])==(0,.9)
    assert b['code_sha256']==hashlib.sha256((HERE/'train.py').read_bytes()).hexdigest()
    x,y=[load(q/'epochs.json') for q in [orig,here]]
    assert len(x)==len(y)==200
    for i,(l,r) in enumerate(zip(x,y),1):
        assert l['epoch']==r['epoch']==i
        assert all(l[k]==r[k] for k in ['order','augmentation','rate'])
    assert load(here/'trained.json')['epochs']==200
    return y[-1]['accuracy_pct']
def data(group):
    for seed in (range(171301,171306) if group=='original' else range(221401,221406)):
        if group=='plain':
            for ep in EPOCHS:
                with np.load(ROOT/f'followup/records/plain_{seed}/input-{ep}.npz') as f:
                    yield group,seed,ep,f['D']
        else:
            src=ROOT/'data/windows'/f'{seed}.npz' if group=='original' else HERE/f'records/{seed}/windows.npz'
            if group=='cos90':matched(seed)
            with np.load(src) as f:
                assert list(f['epochs'])==EPOCHS
                for ep,tri in zip(EPOCHS,f['distances'],strict=True):
                    yield group,seed,ep,squareform(tri)
def measure(d,detail=False):
    p=project(d)
    g=bars(p)
    a,w=scan(d)
    c,v=scan(p)
    wm,vm=w.max(),v.max()
    scale=p.max()
    wn=w[a>=.01*d.max()].max()
    vn=v[c>=.01*scale].max()
    row=dict(variance=(p*p).sum()/(d*d).sum(),weight=wm,plot=vm,weight1=wn,plot1=vn)
    for cut,tag in [(0,''),(.01,'1')]:
        h=g[g[:,1]>=cut*scale]
        r=dict(bar=int(len(h)>0),short=0,miss=0,death=0.,bound=0.,weight_Q=0.,miss_peak=0)
        if len(h):
            b,t=max(h,key=lambda z:(1-z[0]/z[1],-z[0]))
            B=1-b/t
            q=np.triu((p<=b)&(c>=t),1)
            assert q.any() and v[q].min()+1e-10>=B
            M=w[q].max()
            short=B-M>EPS
            r.update(short=int(short),miss=int(short and max(B,vm)-wm<=EPS),
                death=t/scale,bound=B,weight_Q=M,miss_peak=int(short and max(B,vn)-wn<=EPS))
        row.update({k+tag:x for k,x in r.items()})
        if detail and cut==0:
            row.update(component=0,cycle=0,reverse=0,pairs=0,outside=0,prop5=0.,prop6=0.,residual_ratio=0.,positive_peak=0)
            if not len(h):continue
            i,k=np.where(np.triu(p==b,1))
            assert len(i)==1
            labels=connected_components(p<=b,directed=False)[1]
            inside=q & (labels[:,None]==labels[i[0]])
            factors=p[d>0]/d[d>0]
            rad=np.sqrt(np.maximum(0,d[q]**2-p[q]**2))
            row.update(component=int(B-w[inside].max()>EPS),pairs=q.sum(),outside=q.sum()-inside.sum(),
                prop5=max(0,1-b*factors.max()/(t*factors.min())) if factors.min()>0 else 0.,
                prop6=max(0,1-np.hypot(b,rad.min())/t),residual_ratio=rad.min()/np.sqrt(t*t-b*b),
                positive_peak=int((d[q]<c[q]).any()))
            for rev,key in enumerate(['cycle','reverse']):
                support,_=representative(p,b,t,bool(rev))
                keep=[w[i,k] for i,k in support if q[i,k]]
                assert keep and max(keep)<=M
                row[key]=int(B-max(keep)>EPS)
    return row
def increments(d):
    G=-.5*np.diff(np.diff(d*d,axis=0),axis=1)
    L=np.sqrt(G.diagonal())
    rho=np.mean(G.diagonal(1)/(L[1:]*L[:-1]))
    assert abs(rho)<1
    return G,L,rho
def walk(G,L,rho,kind,rng):
    m=len(L)
    if kind=='shuffle':
        order=rng.permutation(m)
        K=G[np.ix_(order,order)]
    else:
        # Bartlett factor of an m by m Wishart with DIM degrees of freedom.
        # Has the Gram law of m independent DIM-dimensional Gaussian rows.
        T=np.tril(rng.standard_normal((m,m)),-1)
        np.fill_diagonal(T,np.sqrt(rng.chisquare(DIM-np.arange(m))))
        if kind=='rank':
            width=max(2,round(np.trace(G)**2/(G*G).sum()))
            T=rng.standard_normal((m,width))
        if kind in ('lag','rank'):
            from scipy.signal import lfilter
            T[1:]*=np.sqrt(1-rho*rho)
            T=lfilter([1.],[1.,-rho],T,axis=0)
        T*= (L/np.linalg.norm(T,axis=1))[:,None]
        K=T@T.T
    H=np.pad(K.cumsum(0).cumsum(1),((1,0),(1,0)))
    s=H.diagonal()
    D=np.sqrt(np.maximum(s[:,None]+s[None,:]-(H+H.T),0))
    np.fill_diagonal(D,0.)
    np.testing.assert_allclose(D.diagonal(1),L[order] if kind=='shuffle' else L,rtol=1e-7,atol=1e-10)
    if kind=='shuffle':np.testing.assert_allclose(H[-1,-1],G.sum(),rtol=1e-8)
    return D
def job(arg):
    group,seed,ep,d=arg
    G,L,rho=increments(d)
    meta=dict(group=group,seed=seed,epoch=ep)
    result=dict(**meta,lag=rho,width=max(2,round(np.trace(G)**2/(G*G).sum())),**measure(d,True))
    if group=='original' and result['bar']:
        ref=next(x for x in read(ROOT/'window_checks/expected/window_audit.csv') if int(x['seed'])==seed and int(x['epoch'])==ep)
        for a,b in zip(['short','component','cycle','reverse','outside'],['shortfall','component_shortfall','cycle_shortfall','reverse_cycle_shortfall','outside']):
            assert result[a]==int(ref[b])
    records=[]
    for rep in range(REPS):
        for k,kind in enumerate(['iid','lag','shuffle','rank']):
            rng=np.random.default_rng([90261222,seed,ep,rep,k])
            sim=walk(G,L,rho,kind,rng)
            records.append(dict(**meta,kind=kind,rep=rep,**measure(sim)))
    return result,records
def analyse(group):
    with Pool(int(os.getenv('WINDOW_WORKERS','3'))) as pool:
        allrows=list(pool.imap(job,data(group),chunksize=1))
    observed=[r for r,_ in allrows]
    controls=[r for _,rr in allrows for r in rr]
    assert len(observed)==205 and len(controls)==205*4*REPS
    write(OUT/f'{group}.csv',observed)
    write(OUT/f'{group}_controls.csv',controls)
    keys=['bar','short','miss','bar1','short1','miss1','miss_peak1','component','cycle','reverse']
    print(group,{k:sum(x[k] for x in observed) for k in keys},flush=True)
    for kind in ['iid','lag','shuffle','rank']:
        print(kind,[sum(x[k] for x in controls if x['kind']==kind) for k in keys[:7]],flush=True)
if __name__=='__main__':
    for group in sys.argv[1:] or ['original','plain','cos90']:analyse(group)
