"""Calculate the two PCA views, qualifying segments and interval comparisons.
Run with the extracted package and the output directory as arguments.
The reference measurements enter only in validate().
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import sys, json, math, hashlib, csv, gzip
from collections import Counter
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from gudhi._ripser_ext import _full, _sparse
from gudhi.flag_filtration.edge_collapse import reduce_graph
ROOT=Path(sys.argv[1]).resolve()
OUT=Path(sys.argv[2] if len(sys.argv)>2 else 'results').resolve()
OUT.mkdir(exist_ok=True,parents=True)
E=1.e-6
EPOCHS=list(range(55,76))+list(range(91,111))
FIRST,PLAIN,MOM='single epoch, unmatched plain','single epoch, matched plain','single epoch, momentum 0.90'
P12,P23='PC1-PC2','PC2-PC3'
MS=[2,3,5,10,20,40,80,98]
def filehash(path):
    with path.open('rb') as io: return hashlib.file_digest(io,'sha256').hexdigest()
manifest=(ROOT/'SHA256SUMS').read_text().splitlines()
for line in manifest:
    h,p=line.split('  ',1)
    assert filehash(ROOT/p)==h, p
print('Manifest passed:',len(manifest),flush=True)
def coord(D):
    # Double centring, using the full symmetric eigenproblem for all 99-state windows.
    Z=np.square(D); mu=Z.mean(axis=1)
    G=0.5*(np.add.outer(mu,mu)-Z-mu.mean())
    if len(D)>405: lam,U=eigh(G,subset_by_index=[len(D)-4,len(D)-1])
    else: lam,U=np.linalg.eigh(G)
    lam,U=lam[::-1],U[:,::-1]
    assert min(lam[:3]-lam[1:4])>1.e-12*lam[0]
    return U*np.sqrt(lam.clip(0)),lam.clip(0)/np.trace(G)
def data():
    for s in range(171301,171306):
        with np.load(ROOT/f'data/windows/{s}.npz',allow_pickle=False) as f:
            assert f['epochs'].tolist()==EPOCHS
            for e,d in zip(EPOCHS,f['distances'],strict=True):
                yield FIRST,str(s),e,'all',squareform(d)
    matched=[]
    for s in range(221401,221406):
        left=ROOT/f'followup/records/plain_{s}'
        right=ROOT/f'momentum/records/{s}'
        j=lambda p:json.loads(p.read_text())
        a,b=[j(x/'start.json') for x in [left,right]]
        assert a['initial_hash']==b['initial_hash'] and a['momentum']==0 and b['momentum']==.90
        ll,rr=[j(x/'epochs.json') for x in [left,right]]
        assert len(ll)==len(rr)==200
        for t,(u,v) in enumerate(zip(ll,rr),1):
            assert u['epoch']==v['epoch']==t
            assert all(u[k]==v[k] for k in ['augmentation','order','rate'])
        matched.append([s,a['initial_hash'],len(rr),ll[-1]['accuracy_pct'],rr[-1]['accuracy_pct']])
        with np.load(right/'windows.npz',allow_pickle=False) as f:
            assert f['epochs'].tolist()==EPOCHS
            for e,d in zip(EPOCHS,f['distances'],strict=True):
                with np.load(left/f'input-{e}.npz',allow_pickle=False) as h:
                    yield PLAIN,str(s),e,'all',h['D']
                yield MOM,str(s),e,'all',squareform(d)
    pd.DataFrame(matched,columns=['seed','common_init_hash','matched_epochs','acc_plain_pct','acc_momentum_pct']).to_csv(OUT/'pair_checks.csv',index=False)
    with np.load(ROOT/'minmax/checkpoints.npz',allow_pickle=False) as f:
        for s in range(5):
            yield 'game',str(s),'','all',squareform(pdist(f['gan'+str(s)]))
    for file in sorted((ROOT/'data/cohort').glob('*__stepgram.npy')):
        # Prefix Gram: summed displacement inner products, independent of anchored().
        H=np.load(file,allow_pickle=False).astype(np.longdouble)
        S=np.pad(np.cumsum(np.cumsum(H,0),1),((1,0),(1,0)))
        D=np.sqrt((np.add.outer(S.diagonal(),S.diagonal())-S-S.T).clip(0)).astype(float)
        np.fill_diagonal(D,0)
        D=(D+D.T)/2
        yield 'epoch ends',file.name.split('__stepgram')[0],'',1,D
    for file in sorted((ROOT/'followup/records').glob('*/input-200.npz')):
        arm,s=file.parent.name.split('_')
        with np.load(file,allow_pickle=False) as h:
            yield {'m90':'constant 0.90','m99':'constant 0.99','resnet':'ResNet-20 SGD'}[arm],s,'',1,h['D']
    for s in range(19001,19004):
        dd=squareform(np.load(ROOT/f'data/resnet20/{s}/distances.npy',allow_pickle=False))
        for rate in (1,2,5,10):
            step=10//rate
            yield 'epoch ends' if rate==1 else 'ResNet-20 dense',str(s),'',rate,dd[step-1::step,step-1::step].copy()
    for s in range(171301,171306):
        dd=squareform(np.load(ROOT/f'data/dense/smallcnn_cifar10__sgd__seed{s}.npy',allow_pickle=False))
        yield 'CNN dense',str(s),'',10,dd[1:,1:].copy()
def barcode(P):
    if len(P)<=405:
        h=_full(np.ascontiguousarray(P),1,np.inf,2)[1]
    else:
        # Cut off at the last possible H1 death by Lemma 2 and reduce flag edges.
        last=0.
        for i in range(len(P)-1):
            row=P[i,i+1:]; past=np.maximum.accumulate(row)
            last=max(last,past[past>row].max(initial=0.))
        if last==0: return np.empty((0,2))
        I,J=np.nonzero(np.triu(P<=np.nextafter(last,np.inf),1))
        red=reduce_graph(coo_matrix((P[I,J],(I,J)),shape=P.shape))
        h=_sparse(red.row,red.col,red.data,len(P),1,np.inf,2)[1]
    assert np.isfinite(h).all()
    return h
def peaks(D):
    a=np.zeros_like(D); r=np.zeros_like(D)
    for i in range(len(D)-1):
        row=D[i,i+1:]; p=np.maximum.accumulate(row)
        a[i,i+1:]=p
        r[i,i+1:]=1-np.divide(row,p,out=np.ones_like(p),where=p>0)
    return a,r
def baseline(W,counts,B):
    # Condition on each window's observed returns. Ordinary placements may include Q.
    def calc(test):
        fail_wo=fail_w=1.
        for l,n in counts.items():
            z=test(np.diag(W,l)); N=len(z); K=int(z.sum())
            fail_wo*=math.comb(N-K,n)/math.comb(N,n)
            fail_w*=(1-K/N)**n
        return 1-fail_wo,1-fail_w
    return *calc(lambda a:a>E), *calc(lambda a:a>=B-E)
def segment_values(D,W,A,p,pr,I,J,b,d):
    L=J-I
    end=D[I,J]; resid2=end**2-p[I,J]**2
    assert min(resid2)>-1e-9
    eps=np.sqrt(resid2.clip(0))
    C=(1-np.hypot(b,eps)/d).clip(0)
    peak=1-end/A[I,J]
    R=W[I,J]
    assert min(pr[I,J])>=1-b/d-1e-9
    assert max(C-peak.clip(0))<=1.e-9 and max(peak.clip(0)-R)<=1.e-9
    at=np.array([i+p[i,i:k+1].argmax() for i,k in zip(I,J)])
    full=np.array([i+D[i,i:k+1].argmax() for i,k in zip(I,J)])
    def witness(idx):
        return (1-end/D[I,idx]).clip(0)
    return dict(start=I,end=J,length=L,projected_peak_at=at,full_peak_at=full,
       plotted_end=p[I,J],plotted_peak=A[I,J],weight_end=end,weight_peak=D[I,full],
       plot_return=pr[I,J],residual=eps,rho=eps/np.sqrt(d*d-b*b),C=C,P=peak.clip(0),R=R,
       extra_peak=witness(at),mid_floor=witness((I+J)//2),mid_ceil=witness((I+J+1)//2))
def nested(X,var,D,I,J,S):
    # Endpoints in weight space stay fixed. No new selection or persistence.
    acc=np.zeros((len(I),len(D)))
    old=np.zeros(len(I)); cols={}
    for k in range(1,99):
        acc+=np.square(X[I,k-1,None]-X[None,:,k-1])
        if k in MS:
            peak=np.sqrt(np.array([a[i:j+1].max() for a,i,j in zip(acc,I,J)]))
            value=(1-D[I,J]/peak).clip(0)
            assert np.max(old-value)<1e-9 and np.max(value-S['R'])<1e-8
            if k==2: assert np.allclose(value,S['P'],atol=1e-10,rtol=1e-9)
            old=cols['P'+str(k)]=value
    assert np.allclose(old,S['R'],atol=1e-8,rtol=1e-9)
    return cols
def run():
    plots=[]; seg=[]; example=[]; pcrecords=[]; matchchecks=[]
    for num,(group,run,epoch,rate,D) in enumerate(data()):
        win=epoch!=''; n=len(D)
        assert np.allclose(D,D.T) and D.min()>=0 and np.all(np.diag(D)==0)
        X,v=coord(D)
        if win: assert n==99
        _,W=peaks(D)
        for plane,ix in [(P12,[0,1]),(P23,[1,2])]:
            if group=='game' and plane==P23: continue
            key=dict(setting=group,run=run,epoch=epoch,plane=plane,rate=str(rate))
            P=squareform(pdist(X[:,ix])); A,pr=peaks(P)
            h=barcode(P)
            rows=[(l,u) for l,u in h if 1-l/u>E]
            p=dict(**key,states=n,variance=v[ix].sum(),weight_max=W.max(),plot_max=pr.max(),
                bars=len(rows),discarded=len(h)-len(rows),bound=0.,pairs=0,below=0,peak_condition=0,
                max_step=P.diagonal(1).max(),diameter=P.max(),all_return=int(W.max()>E))
            if win:
                p.update(total_intervals=(n-1)*(n-2)//2,ordinary_returns=int((np.triu(W,2)>E).sum()))
            plots.append(p)
            if not rows: continue
            # Both conditions for every retained bar, not only the strongest.
            met=[]
            for l,u in rows:
                q=np.triu((P<=l)&(A>=u),1); assert q.any()
                eps2=(D[q]**2-P[q]**2).clip(0).min()
                met.append((1-np.sqrt(l*l+eps2)/u>E,(1-D[q]/A[q]).max()>E))
            p.update(any_certified=int(any(t[0] for t in met)),any_peak=int(any(t[1] for t in met)))
            b,d=max(rows,key=lambda lu:(lu[1]/lu[0],-lu[0]))
            B=1-b/d
            I,J=np.nonzero(np.triu((P<=b)&(A>=d),1)); assert len(I)>0
            S=segment_values(D,W,A,P,pr,I,J,b,d)
            R=S['R']; C=S['C']; L=S['length']; ratio=S['rho']; eps=S['residual']
            p.update(birth=b,death=d,bound=B,death_share=d/P.max(),pairs=len(I),ratio=ratio.min(),
               residual=eps.min(),below=int((C>E).sum()),peak_condition=int((S['P']>E).sum()),
               peak_bound=(1-D[I,J]/A[I,J]).max(),q_min=R.min(),q_max=R.max(),
               shortest=L.min(),longest=L.max(),median_length=np.median(L),max_rho=ratio.max(),
               Cmax=C.max(),Cmin=C.min(),Pmax=S['P'].max(),R_minrho=R[ratio.argmin()],
               actual=int(R.max()>E),reached=int(R.max()>=B-E),all_reach=int(R.min()>=B-E),
               certified=int(C.max()>E),subthreshold=int(ratio.min()<1),peak=int(S['P'].max()>E),
               step_case=int(d<=p['max_step']),extra_peak=int(S['extra_peak'].max()>E),
               mid_floor=int(S['mid_floor'].max()>E),mid_ceil=int(S['mid_ceil'].max()>E),
               missed=int(R.max()<B-E and W.max()>=pr.max()-E),
               observed_anywhere_B=int(W.max()>=B-E))
            if win:
                p['ref_R'],p['ref_R_wr'],p['ref_B'],p['ref_B_wr']=baseline(W,Counter(L),B)
                if plane==P12 and group in [FIRST,PLAIN]:
                    comp=connected_components(P<=b,directed=False)[1]
                    start=int(np.nonzero(np.triu(P==b,1))[0][0])
                    p['birth_component_reach']=int(R[comp[I]==comp[start]].max()>=B-E)
                    more=nested(X,v,D,I,J,S)
                    for m in MS:
                        hit=(more['P'+str(m)]>=.9*R)&(R>E)
                        pcrecords.append(dict(**key,m=m,variance=v[:m].sum(),segments=len(R),positive=int((R>E).sum()),
                                         recovered=int(hit.sum()),max_err=np.max(abs(more['P'+str(m)]-R))))
                    matchchecks.append(pd.DataFrame(dict(**key,start=I,end=J,R=R,**more)))
                if plane==P23 and group in [PLAIN,MOM] and run=='221401' and epoch==100:
                    z=int(pr[I,J].argmax());a,k=I[z],J[z]
                    for j in range(n):
                        example.append(dict(arm=group,seed=run,epoch=epoch,step=j,pc2=X[j,1],pc3=X[j,2],
                          start=a,end=k,plot_distance=P[a,j],weight_distance=D[a,j],b=b,d=d,B=B,
                          R=R[z],P=S['P'][z],rho=ratio[z],projected_return=pr[a,k]))
            seg.append(pd.DataFrame(dict(**key,birth=b,death=d,B=B,**S)))
        if num%100==0 or num>=685: print(num,group,run,epoch,rate,flush=True)
    df=pd.DataFrame(plots)
    df.to_csv(OUT/'plots.csv',index=False)
    check_all_bars(df)
    pd.concat(seg,ignore_index=True).to_csv(OUT/'qualifying_segments.csv.gz',index=False)
    pd.DataFrame(example).to_csv(OUT/'illustration.csv',index=False)
    pd.DataFrame(pcrecords).to_csv(OUT/'nested_by_epoch.csv',index=False)
    pd.concat(matchchecks,ignore_index=True).to_csv(OUT/'nested_segments.csv.gz',index=False)
    validate(df)
def check_all_bars(df):
    # The control at rate 0.10 is added in step_size/verify.py.
    z=df[df.bars>0]; game=z.setting=='game'; c=z[~game]
    assert (z.any_certified>=z.certified).all() and (z.any_peak>=z.peak).all()
    assert len(z[game])==5 and (z[game].any_certified==1).all() and (z[game].any_peak==1).all()
    found=(int((df.setting!='game').sum()),len(c),int(c.bars.sum()),int(c.any_certified.sum()),int(c.any_peak.sum()),int(c.peak.sum()))
    print('Classifier plots, with a loop, retained loops, residual and peak guarantees from any loop, peak from the strongest:',found,flush=True)
    assert found[3:]==(0,135,135)
    assert set(c[c.any_peak==1].setting)=={FIRST,PLAIN} and set(c[c.any_peak==1].plane)=={P23}
def validate(df):
    idx=['setting','run','epoch','plane','rate']
    ref=pd.read_csv(ROOT/'analysis/residual_threshold.csv',keep_default_na=False,dtype=str).set_index(idx).sort_index()
    comp=df.copy()
    for k in idx: comp[k]=comp[k].astype(str)
    comp=comp.set_index(idx).sort_index()
    assert comp.index.equals(ref.index) and len(df)==1399 and len(ref)==1399 and comp.index.is_unique
    checks=[]
    for col in ref:
        a=pd.to_numeric(ref[col],errors='coerce').to_numpy()
        b=comp[col].to_numpy(dtype=float)
        ok=np.isclose(b,a,rtol=1e-7,atol=1e-8,equal_nan=True)
        checks.append([col,int(np.isfinite(a).sum()),int((~ok).sum()),np.nanmax(np.abs(a-b))])
        if not ok.all(): print('Mismatch',col,list(zip(ref.index[~ok],a[~ok],b[~ok]))[:4])
    pd.DataFrame(checks,columns=['field','nonmissing','differences','max_absolute_error']).to_csv(OUT/'comparison.csv',index=False)
    assert all(c[2]==0 for c in checks)
    # Preserve the enumeration order shared with the figure and table exporters.
    order=pd.read_csv(ROOT/'analysis/residual_threshold.csv',keep_default_na=False,dtype=str).set_index(idx).index
    ordered=comp.reindex(order)[ref.columns].reset_index()
    for col in ('states','bars','pairs','below','peak_condition'):
        ordered[col]=ordered[col].astype(int)
    ordered.to_csv(OUT/'residual_threshold.csv',index=False)
    print('Verified 1399 plots across all 17 numerical fields.',flush=True)
if __name__=='__main__': run()
