"""List qualifying endpoint pairs without assigning a unique start or end to a persistence bar."""
import numpy as np
from metrics import DATA,OUT,rows,write
from scipy.spatial.distance import squareform
from noise import original,geometry,SEEDS

def archived_cycle():
    d=squareform(np.load(DATA/'dense'/'smallcnn_cifar10__sgd.npy'))[1:,1:]
    b=d[354,355]; death=d[353,354]
    leading,=[r for r in rows(OUT/'supervised_grid.csv') if r['run']=='smallcnn_cifar10__sgd' and r['rate']=='10']
    assert (b,death)==(float(leading['birth']),float(leading['death']))
    ring=[352,353,355,356,354,352]
    edges={tuple(sorted((i,k))) for i,k in zip(ring[:-1],ring[1:])}
    assert max(d[i-1,k-1] for i,k in edges)==b
    # Before death, an edge from 354 into the right link occurs once in
    # this cycle but an even number of times in every triangle boundary.
    link=set(np.flatnonzero((d[353]<death)&(d[353]>0))+1)
    left,right={352,353},{356,357}
    assert link==left|right and all(d[i-1,k-1]>=death for i in left for k in right)
    assert sum((354,j) in edges for j in right)==1
    # The new edge 355--356 cannot be part of a triangle at birth.
    assert not np.any((d[354]<=b)&(d[355]<=b)&(d[354]>0)&(d[355]>0))
    boundary=set()
    for a,h,c in [(352,353,354),(353,354,355),(354,355,356)]:
        for i,k in ((a,h),(h,c),(a,c)):
            assert d[i-1,k-1]<=death
            boundary.symmetric_difference_update([(i,k)])
    assert boundary==edges
    print('Archived five-vertex representative verified')

def enumerate_pairs():
    updates=np.array([98*e+round(98*q/10) for e in range(200) for q in range(1,11)])
    details=[]; summaries=[]
    for seed in SEEDS:
        d=original(seed)[1:,1:]
        bars,A,maximum=geometry(d)
        q,=[r for r in rows(OUT/'cnn_scales.csv') if int(r['seed'])==seed]
        assert len(bars)==int(q['count']) and abs(100*maximum-float(q['free_R_pct']))<1e-8
        assert (d[A>=.03*d.max()]==A[A>=.03*d.max()]).all()
        ix,kx=np.where((d<=bars[:,0].max())&(A>=bars[:,1].min())&(d<A))
        pairbars={}; ns=[]
        for no,(b,t) in enumerate(sorted(bars.tolist(),key=lambda z:(z[0]/z[1],z[0])),1):
            selected=np.flatnonzero((d[ix,kx]<=b)&(A[ix,kx]>=t))
            assert len(selected)
            durations=updates[kx[selected]]-updates[ix[selected]]
            for l in selected: pairbars.setdefault((ix[l],kx[l]),[]).append(str(no))
            ns.append(max(durations))
            summaries.append(dict(seed=seed,bar=no,birth=b,death=t,B_pct=100*(1-b/t),
                pairs=len(selected),min_updates=min(durations),max_updates=max(durations)))
        leading={(int(x['start']),int(x['end'])) for x in rows(OUT/'cnn_pairs.csv') if int(x['seed'])==seed}
        assert leading=={(i+1,k+1) for (i,k),hits in pairbars.items() if '1' in hits}
        for (i,k),hits in sorted(pairbars.items()):
            j=i+np.argmax(d[i,i:k+1])
            details.append(dict(seed=seed,start=i+1,peak=j+1,end=k+1,updates=updates[k]-updates[i],
              drawdown_pct=100*(1-d[i,k]/A[i,k]),peak_pct_diameter=100*A[i,k]/d.max(),
              bars=' '.join(hits)))
    assert len(summaries)==122 and sum(x['max_updates']>30 for x in summaries)==87
    assert len(details)==975 and max(x['updates'] for x in details)==441
    write(OUT/'weight_bars.csv',summaries)
    write(OUT/'weight_intervals.csv',details)

if __name__=='__main__':
    archived_cycle()
    enumerate_pairs()
