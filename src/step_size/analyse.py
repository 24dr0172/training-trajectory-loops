"""Measure every recorded epoch in the three matched conditions. Reads raw files, writes results/epochs.csv.

usage: python -B analyse.py [condition ...]   (default: all three)
Definitions follow the paper. Diagrams come from GUDHI and are compared with Ripser.
"""
import csv, json, sys
from pathlib import Path
import numpy as np, gudhi
from ripser import ripser
HERE=Path(__file__).resolve().parent
ARMS={'plain_0.01':HERE.parent/'28_CIFAR10_runs/runs/plain_','momentum_0.01':HERE.parent/'5_matched_CNNs/runs/cos90_','plain_0.10':HERE/'runs/plain10_'}
SEEDS,EPOCHS,TOL=range(221401,221406),[*range(55,76),*range(91,111)],1e-6
LABEL=np.load(HERE/'panel.npz')['labels']
UP=np.triu(np.ones((99,99),bool),1)

def peaks(D):
    A=np.zeros_like(D)
    for i in range(len(D)): A[i,i:]=np.maximum.accumulate(D[i,i:])
    return A
def drawdown(D):
    A=peaks(D); up=np.triu(np.ones(D.shape,bool),1)
    return np.where(up&(A>0),1-D/np.where(A>0,A,1),0.),A
def dist(S):
    q=(S**2).sum(1); D=np.sqrt(np.clip(np.add.outer(q,q)-2*S@S.T,0,None)); np.fill_diagonal(D,0); return (D+D.T)/2
def pca(D):
    Z=D**2; m=Z.mean(0); w,v=np.linalg.eigh((np.add.outer(m,m)-Z-m.mean())/2); w=w[::-1].clip(0)
    return v[:,::-1]*np.sqrt(w),w/w.sum()
def bars(D):
    st=gudhi.RipsComplex(distance_matrix=D,max_edge_length=np.inf).create_simplex_tree(max_dimension=1)
    st.collapse_edges(); st.expansion(2); st.compute_persistence(homology_coeff_field=2,min_persistence=0)
    out=sorted(((b,d) for b,d in st.persistence_intervals_in_dimension(1) if d-b>1e-9 and 1-b/d>TOL),key=lambda x:(x[0]/x[1],x[0]))
    r=ripser(D,distance_matrix=True,maxdim=1,coeff=2)['dgms'][1]
    best=max([1-b/d for b,d in r if d>b],default=0.)
    assert abs((1-out[0][0]/out[0][1] if out else 0.)-(best if best>TOL else 0.))<2e-6,(out[:1],best)
    return out
def test(D,Dp,bar):
    """Residual guarantee, peak guarantee, largest weight drawdown and size of Q for one bar."""
    b,d=bar; dd,_=drawdown(D); Ap=peaks(Dp); Q=UP&(Dp<=b+1e-12)&(Ap>=d-1e-12); assert Q.any()
    res=np.clip(D[Q]**2-Dp[Q]**2,0,None).min()
    return max(0.,1-np.sqrt(b*b+res)/d),max(0.,(1-D[Q]/Ap[Q]).max()),dd[Q].max(),int(Q.sum()),np.sqrt(res/(d*d-b*b))
def loss(z):
    z=z.astype(float); m=z.max(-1,keepdims=True); lp=z-m-np.log(np.exp(z-m).sum(-1,keepdims=True))
    return -lp[:,np.arange(2000),LABEL].mean(1)
def measure(D,L):
    D=(D+D.T)/2; dd,_=drawdown(D); i,k=np.unravel_index(dd.argmax(),dd.shape); S,w=pca(D)
    s1,s2=np.diag(D,1),np.diag(D,2); dL=np.diff(L)
    row=dict(weight_max=dd.max(),weight_length=int(k-i) if dd.max()>TOL else 0,
             cosine=((s2**2-s1[:-1]**2-s1[1:]**2)/(2*s1[:-1]*s1[1:])).mean(),net_over_path=D[0,-1]/s1.sum(),
             loss_lag=np.corrcoef(dL[:-1],dL[1:])[0,1],panel_loss=L.mean())
    m=int(np.searchsorted(np.cumsum(w),.95))+1; row['components95']=m
    for name,cols in (('12',slice(0,2)),('23',slice(1,3)),('95',slice(0,m)),('all',None)):
        Dp=D if cols is None else dist(S[:,cols]); B=bars(Dp)
        r=test(D,Dp,B[0]) if B else ('','','',0,'')
        row|={f'variance_{name}':1. if cols is None else w[cols].sum(),f'bars_{name}':len(B),f'bound_{name}':1-B[0][0]/B[0][1] if B else 0.,
              f'death_share_{name}':B[0][1]/Dp.max() if B else '',f'residual_{name}':r[0],f'peak_{name}':r[1],f'q_max_{name}':r[2],f'pairs_{name}':r[3],f'ratio_{name}':r[4],
              f'any_residual_{name}':int(any(test(D,Dp,x)[0]>TOL for x in B))}
    return row

def main():
    arms=sys.argv[1:] or list(ARMS); (HERE/'results').mkdir(exist_ok=True)
    for arm in arms:
        rows=[]
        for seed in SEEDS:
            folder=Path(f'{ARMS[arm]}{seed}'); assert (folder/'trained.json').exists(),folder
            log,ref=json.loads((folder/'epochs.json').read_text()),json.loads(Path(f"{ARMS['plain_0.01']}{seed}/epochs.json").read_text())
            start,first=(json.loads(Path(f'{p}/start.json').read_text()) for p in (folder,f"{ARMS['plain_0.01']}{seed}"))
            assert start['initial_hash']==first['initial_hash'] and all(a['order']==b['order'] and a['augmentation']==b['augmentation'] for a,b in zip(log,ref,strict=True))
            for e in EPOCHS:
                with np.load(folder/f'epoch{e:03d}.npz') as f: D,L=f['distances'],loss(f['logits'])
                rows.append(dict(condition=arm,seed=seed,epoch=e,rate=log[e-1]['rate'],**measure(D,L),final_accuracy=log[-1]['accuracy_pct'],final_loss=log[-1]['training_loss']))
        with (HERE/f'results/{arm}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
        print(arm,len(rows),'epochs. Initial weights, order and augmentation match.')
if __name__=='__main__': main()
