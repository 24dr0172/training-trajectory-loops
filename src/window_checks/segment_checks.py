"""Check epoch segments and constant-rate runs for Section 5, Appendix D and the comparison in README.md.
Uses the same PCA plane and ordering conventions as check_windows.py.
Run from the package root with python -B window_checks/segment_checks.py.
"""
from pathlib import Path
import csv
import numpy as np
import gudhi
from scipy.spatial.distance import squareform
from check_windows import project, scan

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "work" / "segments"
RECORDS = ROOT / "followup" / "records"
EPS = 1e-6

def write(name, records):
    with (OUT/name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)

def score(d, p):
    tree = gudhi.RipsComplex(distance_matrix=p).create_simplex_tree(max_dimension=1)
    tree.collapse_edges(nb_iterations=2)
    tree.expansion(2)
    tree.compute_persistence(homology_coeff_field=2)
    bars = tree.persistence_intervals_in_dimension(1)
    b,t = max(bars, key=lambda row: (1-row[0]/row[1],-row[0]), default=(0.,0.))
    B = 1-b/t if t else 0.
    peak,w = scan(d)
    top,v = scan(p)
    # On ties use the first valid pair in row-major order.
    def best(r, a):
        return np.unravel_index(np.argmax(np.where(np.triu(a>0,1),r,-np.inf)),r.shape)
    i,j = best(v,top)
    u,k = best(w,peak)
    q = np.triu((p<=b)&(top>=t),1) if t else np.zeros_like(p,dtype=bool)
    assert bool(t)==bool(q.any())
    G,H = B-w.max(),v.max()-w.max()
    row = dict(B=B,G=G,H=H,bar=int(bool(t)),weight_max=w.max(),w_start=u,w_end=k,
               view_max=v.max(),p_start=i,p_end=j,weight_at_projected=w[i,j],
               over=int(v[i,j]-w[i,j]>EPS),pairs=int(q.sum()),
               maximiser_in_Q='',shortfall='',missed='')
    if t:
        short = B-w[q].max()>EPS
        row.update(maximiser_in_Q=int(q[i,j]),shortfall=int(short),
                   missed=int(short and G<=EPS and H<=EPS))
    return row, [(i,j,top[i,j],peak[i,j],v[i,j],w[i,j]) for i,j in zip(*np.where(q))]

def window_data():
    for seed in range(171301,171306):
        with np.load(ROOT/'data'/'windows'/f'{seed}.npz') as data:
            for e,a in zip(data['epochs'],data['distances'],strict=True):
                yield 'original',seed,int(e),squareform(a)
    for f in sorted(RECORDS.glob('plain_*/input-*.npz')):
        with np.load(f) as z:
            yield 'followup',int(f.parent.name.split('_')[1]),int(f.stem.split('-')[1]),z['D']

def windows():
    rows = []
    for group,seed,epoch,d in window_data():
        assert d.shape==(99,99)
        p = project(d)
        for removed,a in [('none',slice(None)),('0',slice(1,None)),('98',slice(None,-1))]:
            for plane in (['full'] if removed=='none' else ['fixed','refit']):
                y = project(d[a,a]) if plane=='refit' else p[a,a]
                item,pairs = score(d[a,a],y)
                for key in ['p_start','p_end','w_start','w_end']:
                    item[key] += int(removed=='0')
                rows.append(dict(group=group,seed=seed,epoch=epoch,removed=removed,plane=plane,**item))
                if (seed,epoch,removed)==(221402,58,'none'):
                    assert (item['p_start'],item['p_end'],item['w_start'],item['w_end'])==(3,5,79,81)
                    assert len(pairs)==1 and pairs[0][:2]==(1,4) and pairs[0][-1]==0
                    values=[item[k] for k in ['view_max','weight_at_projected','weight_max','B']]
                    assert [f'{100*x:.2f}' for x in values]==['44.91','26.87','57.43','17.17']
                    print('Seed 221402 epoch 58, qualifying segment i,j, peaks and drawdowns (plot, weights)',pairs[0])
    write('windows.csv',rows)
    for group,expected,overlap in [('original',(175,14,3,174,86,0),(13,5,14,5)),
                                    ('followup',(166,10,1,166,83,0),(5,3,10,4))]:
        def select(removed,plane):
            result=[r for r in rows if (r['group'],r['removed'],r['plane'])==(group,removed,plane)]
            assert len(result)==205
            return result
        def shortfalls(data):
            return {(r['seed'],r['epoch']) for r in data if r['shortfall']==1}
        ref = [r for r in select('none','full') if r['bar']]
        totals=(len(ref),*(sum(r[k] for r in ref) for k in ['shortfall','missed','over','maximiser_in_Q']),
                sum(r['maximiser_in_Q'] for r in ref if r['missed']))
        retained=tuple(len(shortfalls(ref)&shortfalls(select(i,m))) for i in ['0','98'] for m in ['fixed','refit'])
        print('Plain SGD, cohort', 1 if group=='original' else 2)
        for label, count in zip(('Windows with a bar', 'Shortfalls', 'Shortfalls missed when comparing maxima',
                                 'Projected drawdown larger on the selected segment',
                                 'Projected maximiser in Q', 'Projected maximiser in Q among missed shortfalls'), totals):
            print(' ',label,count)
        for (state,axes),count in zip([(i,m) for i in (0,98) for m in ('fixed','refitted')],retained):
            print('  Shortfalls retained after omitting state',state,'with',axes,'axes',count)
        assert totals==expected and retained==overlap

def momentum():
    rows,segments=[],[]
    stops=(180,185,190,195,198,199,200)
    for path in sorted(RECORDS.glob('m*/input-200.npz')):
        arm,seed=path.parent.name.split('_')
        with np.load(path) as f:
            d=f['D']
        assert d.shape==(200,200)
        for stop in stops:
            w=d[:stop,:stop]
            p=project(w)
            item,pairs=score(w,p)
            rows.append(dict(arm=arm,seed=seed,final_epoch=stop,B=item['B'],G=item['G'],H=item['H']))
            if stop==200:
                for i,j,pt,pw,v,r in pairs:
                    segments.append(dict(arm=arm,seed=seed,start_epoch=i+1,end_epoch=j+1,
                                         projected_peak_pct=100*pt/p.max(),weight_peak_pct=100*pw/w.max(),
                                         projected_drawdown=v,weight_drawdown=r))
    write('prefixes.csv',rows)
    write('matched_segments.csv',segments)
    for arm in ['m99','m90']:
        counts=[]
        for e in stops:
            sample=[r for r in rows if (r['arm'],r['final_epoch'])==(arm,e)]
            assert len(sample)==10
            counts.append(sum(int(r['G']>EPS) for r in sample))
        print(arm,'positive G after refitting through',stops,counts)
        assert counts==([5,3,5,4,4,5,7] if arm=='m99' else [0]*7)
    assert len(segments)==19 and min(r['start_epoch'] for r in segments)==187
    assert len(set(r['seed'] for r in segments))==7 and all(r['arm']=='m99' for r in segments)
    for k,n,ends in [('projected_peak_pct',3,('0.041','0.605')),('weight_peak_pct',2,('16.79','31.09'))]:
        values=[r[k] for r in segments]
        print('19 matched segments, starts from epoch 187,',k,min(values),max(values))
        assert tuple(f'{v:.{n}f}' for v in (min(values),max(values)))==ends

if __name__=='__main__':
    if not __debug__: raise SystemExit('Run with assertions enabled.')
    OUT.mkdir(parents=True,exist_ok=True)
    momentum()
    windows()
    print('Segment checks passed.')
