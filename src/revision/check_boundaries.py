"""Exploratory sensitivity to changing the window before refitting PC1-PC2.
Run with OPENBLAS_NUM_THREADS=1 python check_boundaries.py
"""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import squareform
from check_windows import scan,project,leading,save
root=Path(__file__).resolve().parents[1]
with (root/'tables/per_update.csv').open() as f:
    known={(int(r['seed']),int(r['epoch'])):r for r in csv.DictReader(f) if r['plane']=='PC12'}
records=[]
for seed in range(171301,171306):
    with np.load(root/f'data/windows/{seed}.npz') as z:
        epochs,mat=z['epochs'],z['distances']
    for e,a in zip(epochs,mat,strict=True):
        d=squareform(a)
        r=known[seed,e]
        for name,idx in [('full',np.arange(99)),('omit_first',np.arange(1,99)),('omit_last',np.arange(98)),
                         ('omit_both',np.arange(1,98)),('scheduled',np.rint(np.arange(11)*9.8).astype(int))]:
            x=d[np.ix_(idx,idx)]
            W=scan(x)[1]
            p=project(x)
            A,P=scan(p)
            b,t,B=leading(p)
            row=dict(seed=seed,epoch=e,window=name,with_bar=int(B>0),B_pct=B*100,M_pct='',shortfall='',
                     original_shortfall=int(r['all_below'] or 0),missed_by_both='')
            if B>0:
                m=W[np.triu((p<=b)&(A>=t),1)].max()
                fail=B-m>1e-6
                row.update(M_pct=100*m,shortfall=int(fail),missed_by_both=int(fail and P.max()-W.max()<=1e-6))
            if name=='full':
                assert row['original_shortfall']==(row['shortfall'] or 0)
                assert row['with_bar']==int(int(r['projected_bars'])>0)
            records.append(row)
save('boundary_audit.csv',records)
for name in dict.fromkeys(r['window'] for r in records):
    rows=[r for r in records if r['window']==name]
    print(name,'windows with a bar',sum(r['with_bar'] for r in rows),'shortfalls',sum(r['shortfall'] or 0 for r in rows),
          'full-window shortfalls still present',sum(r['original_shortfall'] and r['shortfall']==1 for r in rows),
          'full-window shortfalls that still have a bar',sum(r['original_shortfall']*r['with_bar'] for r in rows),
          'shortfalls missed when comparing maxima',[(r['seed'],int(r['epoch'])) for r in rows if r['missed_by_both']])
