"""Sampling and drawdown checks for the four pilot runs and five unmatched plain SGD CNNs."""
import argparse
import hashlib
import json
import math
from statistics import median

import numpy as np
from scipy.spatial.distance import squareform
from scipy.special import softmax
from metrics import DATA, OUT, PROJECT, dist, write
from resnet20 import indices, best, collapsed_h1
from check_intervals import intervals

CNN = "smallcnn_cifar10__sgd"
PILOTS = ["mlp2_mnist__adamw", "mlp2_mnist__sgd", "smallcnn_cifar10__adamw", CNN]
COHORT1 = [CNN+"__seed"+str(k) for k in range(171301,171306)]
RATES = (1,2,5,10)
SCALES = (0,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2)


def validate_log(name):
    base=PROJECT/'provenance/supervised'
    info=json.loads((base/(name+'.json')).read_text())
    seed=int(name.split('__seed')[1])
    assert info['seed']==seed and info['optimizer']=='sgd'
    assert info['arch']=='smallcnn_cifar10' and info['parameters']==321290
    assert info['steps']==[round(98*j/10) for j in range(1,11)]
    assert info['targets']==list(range(55,76))+list(range(91,111))
    assert info['n']==98 and len(info['epochs'])==200
    with np.load(base/(name+'.npz')) as log:
        losses=log['losses']
        assert losses.shape==(200,98) and log['norms'].shape==losses.shape
        assert np.isfinite(losses).all() and np.isfinite(log['norms']).all()
        for j,x in enumerate(info['epochs']):
            assert x['epoch']==j+1
            assert abs(x['lr']-.005*(1+math.cos(math.pi*j/200)))<1e-13
            assert float(losses[j].mean())==x['mean_loss']
            for key in ('order','aug'):
                assert len(bytes.fromhex(x[key]))==32
    return info


def leading(z):
    b,d=max(z,key=lambda a:(1-a[0]/a[1],-a[0]),default=(0.,0.))
    return b,d,1-b/d if d else 0.


def grid(name,all_dist,rate):
    idx=indices(rate)
    d=all_dist[np.ix_(idx,idx)]
    assert len(d)==rate*200 and idx[-1]==1999
    z=collapsed_h1(d)
    b,t,B=leading(z)
    R,u,v=best(d)
    peak,draw=intervals(d)
    assert (u,v)==np.unravel_index(draw.argmax(),draw.shape)
    assert 0<=B<=R+1e-12
    j=u+d[u,u:v+1].argmax()
    rec=dict(run=name,study="followup" if name in COHORT1 else "archive",
             rate=rate, samples=len(d), bars=len(z), B=B, R=R,
             diameter=d.max(), birth=b, death=t, death_share=t/d.max(),
             largest_step=np.diagonal(d,1).max(), start=idx[u]+1, peak=idx[j]+1,
             end=idx[v]+1, peak_distance=d[u,j], final_distance=d[u,v],
             eligible=0, bar_start='',bar_peak='',bar_end='',bar_peak_distance='',
             bar_final_distance='',bar_R='')
    if len(z):
        pairs=np.argwhere(np.triu((d<=b)&(peak>=t),1))
        assert len(pairs) and np.min(draw[tuple(pairs.T)])>=B-1e-12
        i,k=pairs[0]
        m=i+d[i,i:k+1].argmax()
        assert i<m<k
        rec.update(eligible=len(pairs),bar_start=idx[i]+1,bar_peak=idx[m]+1,bar_end=idx[k]+1,
                   bar_peak_distance=d[i,m],bar_final_distance=d[i,k],bar_R=draw[i,k])
    return rec,z,peak,draw


def outcome(name,records):
    row=dict(run=name)
    for r in records:
        k=r['rate']
        row[f'B{k}_pct']=100*r['B']
        row[f'bars{k}']=r['bars']
        row[f'Rstar{k}_pct']=100*r['R']
    r=records[-1]
    assert r['rate']==10
    row.update(lead_birth10=r['birth'] if r['bars'] else '',
               lead_death10=r['death'] if r['bars'] else '',
               lead_death_share_of_diameter_pct=100*r['death_share'] if r['bars'] else '')
    row['primary_B10_minus_B1']=row['B10_pct']-row['B1_pct']
    return {k:row[k] for k in sorted(row, key=lambda k:(k!='run',k))}


def segments(d,peak,draw,z,r):
    # Recompute all distances on the two prediction intervals directly from archived logits.
    x=np.load(DATA/'dense'/'cnn_sgd_logits_351_356.npy')
    assert x.shape==(6,2000,10)
    p=dist(softmax(x.astype(float),axis=-1).reshape(6,-1))/math.sqrt(2000)
    predicted=np.load(DATA/'dense'/'cnn_sgd_panel_351_356.npy')
    np.testing.assert_allclose(p,predicted,rtol=1e-9,atol=1e-12)
    b,t,B=leading(z)
    assert d[354,355]==b and d[353,354]==t==np.diagonal(d,1).max()
    assert r['eligible']==1 and (r['bar_start'],r['bar_end'])==(354,356)
    for choice,i,k in [('leading',354,356),('peak_at_least_death',351,355),('direct',1969,1979)]:
        if choice!='leading':
            mask=(peak>=t) if choice=='peak_at_least_death' else peak>0
            u,v=np.unravel_index(np.where(mask,draw,-np.inf).argmax(),draw.shape)
            assert (u+1,v+1)==(i,k)
        j=i+d[i-1,i-1:k].argmax()
        a,final=peak[i-1,k-1],d[i-1,k-1]
        data=dict(choice=choice,start=i,peak=j,end=k,elapsed_saves=k-i,peak_distance=a,
                  peak_share=a/d.max(),final=final,R=1-final/a,panel_peak='',panel_final='',panel_R='')
        if k<=356:
            q=p[i-351,i-351:k-350]
            data.update(panel_peak=q.max(),panel_final=q[-1],panel_R=1-q[-1]/q.max())
        yield data


def compute(archive_only=False):
    hashes=(PROJECT/'provenance/supervised/pre-training.sha256').read_text().splitlines()
    assert len(hashes)==4
    for line in hashes:
        digest,path=line.split()
        assert hashlib.sha256((PROJECT/path).read_bytes()).hexdigest()==digest
    OUT.mkdir(exist_ok=True)
    grids,scales,replication=[],[],[]
    for name in PILOTS + ([] if archive_only else COHORT1):
        if name in COHORT1:
            validate_log(name)
        original=squareform(np.load(DATA/'dense'/(name+'.npy')))
        assert original.shape==(2001,2001) and np.isfinite(original).all()
        d=original[1:,1:]
        assert np.all(d[np.triu_indices(len(d),1)]>0)
        for rate in RATES:
            r,z,peak,draw=grid(name,d,rate)
            grids.append(r)
        # Exploratory check in the unmatched runs using cutoffs chosen after examining the pilot data.
        for share in SCALES:
            cutoff=share*d.max()
            keep=[x for x in z if x[1]>=cutoff]
            B=leading(keep)[2]
            R=np.where(peak>=cutoff,draw,-np.inf).max()
            assert 0<=B<=R+1e-12
            scales.append(dict(run=name,share_of_diameter=share,min_size=cutoff,
                               bars_kept=len(keep),bound_pct=B*100,direct_max_pct=R*100))
        if name==CNN:
            write(OUT/'supervised_segments.csv', list(segments(d,peak,draw,z,r)))
        if name==CNN or name in COHORT1:
            replication.append(outcome(name,grids[-4:]))
        print(name,'verified at all four rates',flush=True)
    write(OUT/'supervised_grid.csv',grids)
    write(OUT/'scale_curve.csv',scales)
    if not archive_only:
        assert len(replication)==6
        write(OUT/'seed_outcomes.csv',replication)
        fresh=replication[1:]
        print('Unmatched plain SGD. Median within-run difference B(10) minus B(1) in percentage points',
              median(x['primary_B10_minus_B1'] for x in fresh))
        print('Runs with a nonempty diagram at ten checkpoints per epoch',sum(x['bars10']>0 for x in fresh),'of 5')


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--archive-only',action='store_true',help='the four pilot runs only')
    compute(args.parse_args().archive_only)
