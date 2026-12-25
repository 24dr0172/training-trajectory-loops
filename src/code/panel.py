"""Extract prediction distances from raw histories, or reproduce the paired checks offline."""
import argparse
from pathlib import Path
import numpy as np
from metrics import DATA,OUT,TABLES,rows,write

def windows(seed,base):
    for rec in rows(base/'cnn_pairs.csv'):
        if rec['seed']!=seed: continue
        i,k=int(rec['start']),int(rec['end'])
        for h in [0,*range(-5,0),*range(1,6)]:
            yield ('lead' if h==0 else 'nearby',i+10*h,k+10*h,i,h)
    q,=[x for x in rows(base/'cnn_scales.csv') if x['seed']==seed]
    yield ('triple',int(q['three_start']),int(q['three_end']),0,0)

def selected_indices(seed, base):
    from scheduled_checks import distances, select
    ids = {j for _,i,k,_,_ in windows(str(seed),base) for j in range(i,k+1)}
    for r in select(seed, distances("smallcnn_cifar10__sgd__seed"+str(seed)), base):
        ids.update(range(r["start"],r["end"]+1))
    return sorted(ids)

def extract(raw):
    import sys
    sys.path.insert(0, str(DATA.parent/'followup'))
    from panel_distances import distances
    dest=DATA/'panels'
    dest.mkdir(exist_ok=True)
    pilot=raw/'historical_dense'/'smallcnn_cifar10__sgd'
    with np.load(pilot/'panel.npz') as u: panel={k:u[k] for k in u.files}
    np.testing.assert_array_equal(np.load(pilot/'logits.npy',mmap_mode='r')[350:356],
                                  np.load(DATA/'dense'/'cnn_sgd_logits_351_356.npy'))
    np.savez_compressed(dest/'panel.npz',**panel)
    for s in range(171301,171306):
        path=raw/'new_cnn'/f'smallcnn_cifar10__sgd__seed{s}'
        with np.load(path/'panel.npz') as u:
            for k in panel: np.testing.assert_array_equal(u[k],panel[k])
        ids=np.array(selected_indices(s,TABLES))
        logits=np.load(path/'logits.npy',mmap_mode='r',allow_pickle=False)
        assert logits.shape==(2000,2000,10)
        np.savez_compressed(dest/f'{s}.npz',saves=ids,panel=distances(logits[ids-1]))
        print(s,len(ids),flush=True)

def analyse():
    with np.load(DATA/'panels'/'panel.npz') as u:
        assert len(np.unique(u['ids']))==2000 and np.all(np.bincount(u['labels'])==200)
    stats=[]; detail=[]; matched=[]
    for s in range(171301,171306):
        with np.load(DATA/'panels'/f'{s}.npz') as u:
            ids=u['saves']; panel=u['panel']
        assert panel.shape==(len(ids),len(ids)) and np.isfinite(panel).all()
        assert (panel>=0).all() and (panel.diagonal()==0).all()
        np.testing.assert_array_equal(panel,panel.T)
        def curve(i,k):
            steps=np.arange(i,k+1)
            idx=np.searchsorted(ids,steps)
            np.testing.assert_array_equal(ids[idx],steps)
            return panel[idx[0],idx]
        requested=list(windows(str(s),OUT))
        assert selected_indices(s,OUT)==list(ids)
        for selection in rows(OUT/"matched_selection.csv"):
            if int(selection["seed"]) != s:
                continue
            i,k = int(selection["start"]),int(selection["end"])
            lengths = curve(i,k)
            matched.append(dict(**selection, peak=lengths.max(), final=lengths[-1],
                                prediction_pct=100*(1-lengths[-1]/lengths.max())))
        series={}; group={'lead':[],'nearby':[],'triple':[]}
        for kind,i,k,origin,offset in requested:
            d=curve(i,k)
            assert d.max()>0
            R=100*(1-d[-1]/d.max())
            group[kind].append(R)
            if kind!='triple': series.setdefault(origin,[]).append(R)
            detail.append(dict(seed=s,kind=kind,anchor_start=origin,offset_epochs=offset,
                start=i,peak=i+d.argmax(),end=k,peak_distance=d.max(),final_distance=d[-1],prediction_pct=R))
        assert all(len(g)==11 and g[0]>np.median(g[1:]) for g in series.values())
        stats.append(dict(seed=s,pairs=len(group['lead']),minimum=min(group['lead']),
            median=np.median(group['lead']),maximum=max(group['lead']),nearby=np.median(group['nearby']),
            triple=group['triple'][0]))
    assert [sum(x['kind']==k for x in detail) for k in ['lead','nearby','triple']]==[11,110,5]
    print('Seed medians',np.median([x['median'] for x in stats]),np.median([x['nearby'] for x in stats]))
    print('Pooled medians',[np.median([x['prediction_pct'] for x in detail if x['kind']==k]) for k in ('lead','nearby')])
    write(OUT/'panel_intervals.csv',detail)
    write(OUT/'panel_summary.csv',stats)
    write(OUT/'matched_predictions.csv',matched)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--extract',type=Path,help='path to optional Raw_trajectories folder')
    arg=ap.parse_args()
    if arg.extract: extract(arg.extract)
    else: analyse()
