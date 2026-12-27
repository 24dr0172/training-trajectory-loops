"""Compare the same segment in both spaces, select the maximum in each space and repeat after removing window endpoints."""
import csv, sys
from pathlib import Path
from collections import Counter
from statistics import median
import numpy as np
from scipy.spatial.distance import pdist, squareform
from check_windows import project, save
here=Path(__file__).resolve().parent
base=here.parent
sys.path.insert(0,str(base/'code'))
from check_intervals import intervals
from metrics import anchored
out=base/'work/window_checks'
ref=base/'tables'
def table(stem,folder=out):
    with (folder/(stem+'.csv')).open() as f:
        return list(csv.DictReader(f))
def key(r):
    return int(r['seed']),int(r['epoch'])
windows={key(r):r for r in table('window_audit')}
failed={k for k,r in windows.items() if int(r['shortfall'])}
assert len(windows)==175 and len(failed)==14
assert Counter(('none' if r['below']=='0' else 'all' if r['below']==r['pairs'] else 'mixed') for r in windows.values())=={'none':2,'all':14,'mixed':159}
assert [sum(int(r[f]) for r in windows.values()) for f in ('outside','component_shortfall','cycle_shortfall','reverse_cycle_shortfall','scan_in_Q')]==[1273,50,77,75,86]
assert sum(r['same_reverse']=='0' for r in windows.values())==59
assert sum(r['cycle_shortfall']!=r['reverse_cycle_shortfall'] for r in windows.values())==8
assert sum(float(r['H_pp'])>1e-4 for r in windows.values())==167
assert sorted(k for k in failed if float(windows[k]['H_pp'])<=1e-4)==[(171304,e) for e in (60,67,68)]
assert [sum(float(windows[k]['B_pct'])-float(windows[k]['M_pct'])>t for k in failed) for t in (1,5,10)]==[11,6,2]
assert all(float(r['G_pp'])<0 for r in windows.values())
with np.load(here/'panel_rows.npz') as a:
    x={tuple(k):i for i,k in enumerate(a['index'])}
    panel_distances=a['panel']
    assert len(x)==199 and panel_distances.shape==(199,199)
    assert np.isfinite(panel_distances).all() and (panel_distances>=0).all()
    np.testing.assert_array_equal(panel_distances,panel_distances.T)
    assert (panel_distances.diagonal()==0).all()
used=set()
panel=[]
for r in table('pair_audit'):
    if key(r) not in failed:continue
    keys=[(*key(r),j) for j in range(int(r['start']),int(r['end'])+1)]
    used.update(keys)
    ids=[x[k] for k in keys]
    d=panel_distances[ids[0],ids]
    assert d.max()>0
    draw=100*(1-d[-1]/d.max())
    panel.append(dict(**r,panel_peak=d.max(),panel_end=d[-1],panel_pct=draw,meets=int(float(r['B_pct'])-draw<=1e-4)))
assert used==set(x) and len(panel)==89 and sum(r['meets'] for r in panel)==46
assert {key(r) for r in panel if r['meets']}==failed
assert len({key(r) for r in panel if not r['meets']})==12
assert [round(r['panel_pct'],2) for r in panel if key(r)==(171304,67)]==[25.19,22.94]
save('panel_pairs.csv',panel)
source={key(r):r for r in table('per_update',ref) if r['plane']=='PC12'}
assert sum(int(r['coarse_bars'])>0 for r in source.values())==14
assert all(int(r['weight_bars'])>0 for r in source.values())
scan=[]
for seed in range(171301,171306):
    with np.load(base/f'data/windows/{seed}.npz') as a:
        for epoch,triangle in zip(a['epochs'],a['distances'],strict=True):
            k=(seed,epoch)
            d=squareform(triangle)
            p=project(d)
            w=intervals(d)[1]
            v=intervals(p)[1]
            i=np.unravel_index(w.argmax(),w.shape)
            j=np.unravel_index(v.argmax(),v.shape)
            assert i!=j and np.isfinite(v[i]) and np.isfinite(w[j])
            r=source[k]
            scan.append(dict(seed=seed,epoch=epoch,bar=int(k in windows),w_start=i[0],w_end=i[1],p_start=j[0],p_end=j[1],
                             W_pct=100*w[i],P_at_W_pct=100*v[i],P_pct=100*v[j],W_at_P_pct=100*w[j],
                             death_pct=100*float(r['death'])/p.max() if k in windows else '',
                             w_greater=int(w[i]-v[i]>1e-6),p_greater=int(v[j]-w[j]>1e-6),H_positive=int(v[j]-w[i]>1e-6)))
for flag,counts in [(1,[174,154,167]),(0,[30,29,29])]:
    assert [sum(r[f] for r in scan if r['bar']==flag) for f in ('p_greater','w_greater','H_positive')]==counts
values=[r['death_pct'] for r in scan if key(r) in failed]
assert [round(f(values),3) for f in (min,median,max)]==[.593,1.668,3.105]
save('direct_scans.csv',scan)
boundaries=table('boundary_audit')
summary=[]
for name in ('full','omit_first','omit_last','omit_both','scheduled'):
    subset=[r for r in boundaries if r['window']==name]
    assert len(subset)==205
    fail={key(r) for r in subset if r['shortfall']=='1'}
    summary.append(dict(variant=name,bars=sum(int(r['with_bar']) for r in subset),shortfalls=len(fail),
                        overlap=len(failed&fail),missed=sum(int(r['missed_by_both'] or 0) for r in subset)))
assert [list(r.values())[1:] for r in summary]==[[175,14,14,3],[175,14,5,1],[175,11,5,0],[181,18,7,4],[1,0,0,0]]
save('boundary_summary.csv',summary)
tex=base/'work/tex'
tex.mkdir(exist_ok=True)
with (tex/'boundary.tex').open('w') as f:
    for r,title in zip(summary,['0--98','1--98','0--97','1--97','0 and ten saves'],strict=True):
        print(' & '.join(map(str,[title,*list(r.values())[1:]]))+r' \\',file=f)
for q in sorted((here/'examples').glob('*.npz')):
    n=q.stem
    with np.load(q) as a:
        idx=a['ids']-1
        w=a['weights'].astype(float)
        if n=='19001':
            d=squareform(np.load(base/'data/resnet20/19001/distances.npy'))
            assert a['buffers'].shape==(len(idx),1395)
        elif n in ('171301','171304'):
            d=squareform(np.load(base/f'data/dense/smallcnn_cifar10__sgd__seed{n}.npy'))[1:,1:]
        else:
            d=anchored(np.load(base/f'data/cohort/{n}__stepgram.npy'))
        np.testing.assert_allclose(squareform(pdist(w)),d[np.ix_(idx,idx)],rtol=1e-8,atol=1e-10)
        if n=='171301':
            v=np.linalg.norm(w-w[0],axis=1)
            assert [round(v[1],5),round(v[2],5),round(100*(1-v[-1]/v.max()),2)]==[.04706,.04222,10.29]
print('Verified prediction distances for 199 panel states, 89 pairs, 205 direct scans, 1,025 window variants and seven checkpoint subsets.')

assert len(list((here/'examples').glob('*.npz')))==7
assert all(float(r['measured_best_pct'])==0 for r in table('endpoint_bounds',ref))
assert all(float(r['measured_pct'])==0 for r in table('update_pairs',ref) if r['plane']=='PC12')
summary=[]
for seed in range(171301,171306):
    subset=[v for k,v in windows.items() if k[0]==seed]
    remaining=[k for k in failed if k[0]!=seed]
    row={'seed':seed,'bars':len(subset)}
    for col in ['shortfall','component_shortfall','cycle_shortfall','reverse_cycle_shortfall']:
        row[col]=sum(int(r[col]) for r in subset)
    row.update(remaining_bars=len(windows)-len(subset),remaining_failures=len(remaining),
               remaining_missed=sum(float(windows[k]['H_pp'])<=1e-4 for k in remaining))
    summary.append(row)
assert [tuple(r.values())[1:6] for r in summary]==[(32,5,12,16,15),(34,2,9,12,14),(36,1,10,19,19),(34,4,11,18,16),(39,2,8,12,11)]
assert [r['remaining_missed'] for r in summary]==[3,3,3,0,3]
save('seed_audit.csv',summary)
