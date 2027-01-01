"""Verify the 24 shortfalls using stored distances between prediction vectors."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def check(release, results):
    t = 1e-6
    keys = ['run','epoch']
    p = pd.read_csv(results/'plots.csv', dtype={'run':str})
    q = pd.read_csv(results/'qualifying_segments.csv.gz', dtype={'run':str})
    settings = ['single epoch, unmatched plain', 'single epoch, matched plain']
    plane = 'PC1-PC2'
    a = p[(p.plane==plane) & p.setting.isin(settings) & (p.bars>0)]
    assert len(a)==341
    short = a[a.q_max<a.bound-t].set_index(keys)
    assert len(short)==24
    with np.load(release/'window_checks/panel_rows.npz', allow_pickle=False) as data:
        index = {tuple(key):i for i,key in enumerate(data['index'])}
        panel = data['panel']
    for label, expected in zip(settings, [(14,89,46),(10,103,51)]):
        hits = count = good_epochs = 0
        for (run,epoch),row in short[short.setting==label].iterrows():
            seed,ep = int(run),int(epoch)
            group = q[(q.setting==label) & (q.plane==plane) & (q.run==run) & (q.epoch==ep)]
            assert len(group)==row.pairs and len(group)>0
            assert (group.R<group.B-t).all()
            if label==settings[0]:
                positions={step:i for (s,e,step),i in index.items() if s==seed and e==ep}
                d=panel
            else:
                with np.load(release/f'followup/records/plain_{seed}/input-{ep}.npz',allow_pickle=False) as data:
                    positions={k:i for i,k in enumerate(data['keep'])}
                    d=data['panel']
            ok=False
            for seg in group.itertuples():
                ids=[positions[j] for j in range(seg.start,seg.end+1)]
                curve=d[ids[0],ids]
                assert curve.max()>0
                hit=bool(1-curve[-1]/curve.max()>=seg.B-t)
                count+=1
                hits+=int(hit)
                ok=ok or hit
            good_epochs+=int(ok)
        assert (good_epochs,count,hits)==expected, (label,good_epochs,count,hits)
        print(f'{label}: predictions reached the plotted bound in {good_epochs} shortfall epochs, on {hits}/{count} segments.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O to keep assertions active.')
    check(Path(sys.argv[1]),Path(sys.argv[2]))
