"""Recompute the control at learning rate 0.10 and its comparisons from the stored distances.

Checks the plan, the analysis code, the matched seeds, every reference row in expected/ and the
results in Section 5, Tables 1 and 3, Appendix D and the planned comparisons in README.md.
usage: python -B step_size/verify.py [output directory]     (default: work/step_size)
       python -B step_size/verify.py --write-reference      (rewrites the exploratory rows in expected/)
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(var,'1')
import csv, hashlib, json, math, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.distance import squareform
from analyse import SEEDS,EPOCHS,TOL,UP,bars,dist,drawdown,measure,pca,peaks,test as guarantees

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONDITIONS = ('plain_0.01','plain_0.10','momentum_0.01')
FOLDER = {'plain_0.01':ROOT/'followup/records','plain_0.10':HERE/'records','momentum_0.01':ROOT/'momentum/records'}

def folder(condition,seed):
    return FOLDER[condition]/(f'plain_{seed}' if condition=='plain_0.01' else str(seed))

def records(condition,seed):
    """Yield the 99 by 99 weight distances and the 99 panel losses of each epoch."""
    where = folder(condition,seed)
    if condition=='plain_0.10':
        with np.load(where/'windows.npz') as f:
            numbers,rows,losses = f['epochs'].tolist(),f['distances'],f['panel_loss']
    else:
        with np.load(HERE/'panel_loss.npz') as f:
            assert f['seeds'].tolist()==list(SEEDS)
            numbers,losses = f['epochs'].tolist(),f['plain' if condition=='plain_0.01' else 'momentum'][seed-SEEDS[0]]
        if condition=='momentum_0.01':
            with np.load(where/'windows.npz') as f:
                assert f['epochs'].tolist()==EPOCHS
                rows = f['distances']
        else:
            rows = []
            for e in EPOCHS:
                with np.load(where/f'input-{e}.npz') as f: rows.append(f['D'])
    assert numbers==EPOCHS and len(rows)==len(losses)==41
    for e,d,l in zip(EPOCHS,rows,losses,strict=True):
        d = squareform(d) if d.ndim==1 else d
        assert d.shape==(99,99) and l.shape==(99,)
        yield e,d,l

def steps(D):
    """Inner products of the updates."""
    Z = D**2
    return (Z[:-1,1:]+Z[1:,:-1]-Z[:-1,:-1]-Z[1:,1:])/2

def path(G):
    """Distances along the path whose updates have the inner products G."""
    n = len(G)
    L = np.vstack([np.zeros(n),np.tril(np.ones((n,n)))])
    K = L@G@L.T
    q = np.diag(K)
    D = np.sqrt(np.clip(np.add.outer(q,q)-2*K,0,None))
    np.fill_diagonal(D,0)
    return (D+D.T)/2

def bound(D,cols=slice(1,3)):
    B = bars(dist(pca(D)[0][:,cols]))
    return 1-B[0][0]/B[0][1] if B else 0.

def averaging(condition,D):
    """Average the plain updates with factor 0.9 and drop the first 29, or undo that sum with momentum."""
    G = steps(D)
    n = len(G)
    i = np.arange(n)
    if condition=='momentum_0.01':
        F = (np.eye(n)-.9*np.eye(n,k=-1))[1:]
        H = F@G@F.T
    else:
        F = np.where(i[:,None]>=i,.9**np.clip(i[:,None]-i,0,None),0.)
        H = (F@G@F.T)[29:,29:]
    changed,same = path(H),path(G[-len(H):,-len(H):])
    lengths = np.sqrt(np.diag(H))
    return dict(states=len(changed),averaging_weight_max=drawdown(changed)[0].max(),unchanged_weight_max=drawdown(same)[0].max(),
                averaging_cosine=(np.diag(H,1)/(lengths[1:]*lengths[:-1])).mean(),averaging_bound=bound(changed))

def projections(D):
    """The residual condition for the strongest loop in the components explaining 95% and 99% of the variance."""
    D = (D+D.T)/2
    S,w = pca(D)
    out = {}
    for share in (95,99):
        m = int(np.searchsorted(np.cumsum(w),share/100))+1
        P = dist(S[:,:m])
        B = bars(P)
        out |= {f'components_{share}':m,f'loop_{share}':int(bool(B)),f'guarantee_{share}':guarantees(D,P,B[0])[0] if B else 0.}
    return out

def reference(D):
    """Chance that random segments of the same lengths return at least once, for the strongest loop in each plane."""
    D = (D+D.T)/2
    S = pca(D)[0]
    returned = UP&(drawdown(D)[0]>TOL)
    out = {}
    for name,cols in (('leading',slice(0,2)),('later',slice(1,3))):
        chance,length = by_length(dist(S[:,cols]),returned)
        out |= {f'{name}_reference':chance,f'{name}_length':length}
    return out

def by_length(P,returned):
    B = bars(P)
    if not B: return '',''
    b,d = B[0]
    I,J = np.nonzero(UP&(P<=b+1e-12)&(peaks(P)>=d-1e-12))
    fail = 1.
    for n,m in Counter((J-I).tolist()).items():
        z = np.diag(returned,n)
        fail *= math.comb(len(z)-int(z.sum()),m)/math.comb(len(z),m)
    return 1-fail,float(np.median(J-I))

def any_peak(D):
    """Peak condition for every retained loop in each plane."""
    D = (D+D.T)/2
    S = pca(D)[0]
    out = {}
    for name,cols in (('12',slice(0,2)),('23',slice(1,3))):
        P = dist(S[:,cols])
        out[f'any_peak_{name}'] = int(any(guarantees(D,P,x)[1]>TOL for x in bars(P)))
    return out

def loss_return(D,L):
    """Return of the panel loss on the segment with the largest weight drawdown, and its mean over that length."""
    dd,_ = drawdown(D)
    if dd.max()<=TOL: return dict(loss_return='',loss_return_mean='')
    i,k = np.unravel_index(dd.argmax(),dd.shape)
    n = k-i
    change = [np.abs(L[q:q+n+1]-L[q]).max() for q in range(len(L)-n)]
    assert min(change)>1e-5
    r = [1-abs(L[q+n]-L[q])/change[q] for q in range(len(L)-n)]
    return dict(loss_return=r[i],loss_return_mean=np.mean(r))

def perpendicular(D):
    """PC2-PC3 and PC1-PC2 bounds when the updates keep their lengths but are mutually perpendicular."""
    total = np.r_[0.,np.cumsum(np.diag(D,1)**2)]
    P = np.sqrt(np.abs(np.subtract.outer(total,total)))
    return dict(perpendicular_bound=bound(P),perpendicular_leading_bound=bound(P,slice(0,2)))

def one_run(job):
    condition,seed = job
    planned,explored = [],[]
    if condition=='unmatched_0.01':
        with np.load(ROOT/f'data/windows/{seed}.npz') as f:
            assert f['epochs'].tolist()==EPOCHS
            return [],[dict(condition=condition,seed=seed,epoch=e,**projections(squareform(d))) for e,d in zip(EPOCHS,f['distances'],strict=True)]
    log = json.loads((folder(condition,seed)/'epochs.json').read_text())
    for e,D,L in records(condition,seed):
        name = dict(condition=condition,seed=seed,epoch=e)
        planned.append(dict(**name,rate=log[e-1]['rate'],**measure(D,L),final_accuracy=log[-1]['accuracy_pct'],final_loss=log[-1]['training_loss']))
        explored.append(dict(**name,**projections(D),**averaging(condition,D),**loss_return(D,L),**perpendicular(D),**reference(D),**any_peak(D)))
    return planned,explored

def frozen():
    for record,count in (('frozen.sha256',8),('analysis.sha256',3)):
        lines = (HERE/record).read_text().splitlines()
        assert len(lines)==count
        for line in lines:
            h,name = line.split('  ')
            assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==h,name
    code = hashlib.sha256((HERE/'train.py').read_bytes()).hexdigest()
    for seed in SEEDS:
        read = lambda c,name:json.loads((folder(c,seed)/name).read_text())
        starts,logs = [read(c,'start.json') for c in CONDITIONS],[read(c,'epochs.json') for c in CONDITIONS]
        assert len({s['initial_hash'] for s in starts})==1 and [s['momentum'] for s in starts]==[0,0,.9]
        assert starts[1]['code_sha256']==code and starts[1]['seed']==seed and not starts[1]['trial']
        assert all(len(l)==200 for l in logs)
        for row in zip(*logs,strict=True):
            assert len({r['order'] for r in row})==len({r['augmentation'] for r in row})==1
            assert math.isclose(row[1]['rate'],10*row[0]['rate'],rel_tol=1e-9) and row[0]['rate']==row[2]['rate']
    print('The plan and analysis code match their checksums. Initial weights, image order and augmentation match for all five seeds.')

def compare(name,rows):
    with (HERE/'expected'/name).open(newline='') as f:
        expected = list(csv.DictReader(f))
    assert len(expected)==len(rows),name
    for a,b in zip(expected,rows,strict=True):
        assert set(b)>=set(a),name
        for key,left in a.items():
            right = b[key]
            if left==str(right): continue
            assert left!='' and right!='' and math.isclose(float(left),float(right),rel_tol=1e-7,abs_tol=1e-8),(name,a['seed'],a['epoch'],key,left,right)
    print('Verified',len(rows),'rows of',name)

def write(where,rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with where.open('w',newline='') as f:
        w = csv.DictWriter(f,fields,restval='',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def quoted(planned,explored,out):
    """Compare the counts and rounded values printed in the paper."""
    P = {c:[r for r in planned if r['condition']==c] for c in CONDITIONS}
    X = {c:[r for r in explored if r['condition']==c] for c in (*CONDITIONS,'unmatched_0.01')}
    assert all(len(v)==205 for v in (*P.values(),*X.values()))
    col = lambda rows,key:np.array([float(r[key]) if r[key]!='' else 0. for r in rows])
    count = lambda rows,key,above=TOL:int((col(rows,key)>above).sum())
    each = lambda f:tuple(f(P[c]) for c in CONDITIONS)
    pct = lambda v:f'{100*v:.2f}'
    middle = lambda key:each(lambda r:pct(np.median(col(r,key))))
    seen = {}
    def check(label,found,expected):
        assert found==expected,(label,found,expected)
        seen[label] = found
    # The reading fixed in protocol.md before training.
    per_seed = [sum(float(r['weight_max'])>TOL for r in P['plain_0.10'] if r['seed']==s) for s in SEEDS]
    check('weight returns per seed at rate 0.10, out of 41',per_seed,[41]*5)
    assert all(n>=37 for n in per_seed)
    check('epochs with a weight return',each(lambda r:count(r,'weight_max')),(205,205,0))
    check('epochs with a weight return above 1%, per seed',each(lambda r:[count([x for x in r if x['seed']==s],'weight_max',.01) for s in SEEDS]),([41]*5,[41]*5,[0]*5))
    check('final training loss, smallest and largest',each(lambda r:(f"{col(r,'final_loss').min():.2f}",f"{col(r,'final_loss').max():.2f}")),(('1.08','1.10'),('0.28','0.30'),('0.27','0.29')))
    check('epochs with a PC1-PC2 loop',each(lambda r:count(r,'bars_12')),(166,34,0))
    check('PC1-PC2 loops without a weight return',each(lambda r:int(((col(r,'bars_12')>0)&(col(r,'weight_max')<=TOL)).sum())),(0,0,0))
    check('PC1-PC2 loops with a weight return on Q',each(lambda r:count(r,'q_max_12')),(164,3,0))
    check('the same per seed at rate 0.01',[(sum(x['bars_12']>0 for x in r),count(r,'q_max_12')) for r in ([x for x in P['plain_0.01'] if x['seed']==s] for s in SEEDS)],
          [(32,31),(35,34),(31,31),(34,34),(34,34)])
    check('expected from random segments of the same lengths',[f"{col(X[c],'leading_reference').sum():.1f}" for c in CONDITIONS[:2]],['162.7','3.6'])
    large = lambda r:[x for x in r if x['bars_12'] and float(x['death_share_12'])>=.01]
    check('PC1-PC2 loops dying at 1% of the diameter or later, and with a return on Q',each(lambda r:(len(large(r)),count(large(r),'q_max_12'))),((159,157),(3,1),(0,0)))
    check('median number and length of PC1-PC2 qualifying segments',[(float(np.median([x['pairs_12'] for x in P[c] if x['bars_12']])),float(np.median([x['leading_length'] for x in X[c] if x['leading_length']!='']))) for c in CONDITIONS[:2]],[(11.,4.),(1.,3.5)])
    check('epochs with a PC2-PC3 loop',each(lambda r:count(r,'bars_23')),(205,205,205))
    check('median largest weight drawdown (%)',middle('weight_max'),('52.78','13.13','0.00'))
    check('PC2-PC3 bounds (%)',each(lambda r:(pct(col(r,'bound_23').min()),pct(col(r,'bound_23').max()))),(('23.49','85.67'),('84.90','91.20'),('90.03','92.21')))
    check('median PC2-PC3 variance (%)',middle('variance_23'),('18.94','24.08','27.91'))
    check('median PC2-PC3 death scale (% of diameter)',middle('death_share_23'),('37.21','48.77','47.29'))
    check('residual guarantees on Q',each(lambda r:count(r,'residual_23')),(0,0,0))
    check('residual guarantees, any plane and loop',each(lambda r:count(r,'any_residual_12',0)+count(r,'any_residual_23',0)),(0,0,0))
    check('peak guarantees, any loop, PC1-PC2 and PC2-PC3',tuple((count(X[c],'any_peak_12',0),count(X[c],'any_peak_23',0)) for c in CONDITIONS),((0,67),(0,0),(0,0)))
    with (ROOT/'analysis/residual_threshold.csv').open(newline='') as f:
        others = [int(r['bars']) for r in csv.DictReader(f) if r['setting']!='game']
    every = others+[r[k] for r in P['plain_0.10'] for k in ('bars_12','bars_23')]
    check('classifier plots, with a loop, retained loops',(len(every),sum(n>0 for n in every),sum(every)),(1804,1283,5824))
    check('peak guarantees on Q',each(lambda r:count(r,'peak_23')),(67,0,0))
    check('returns on Q',each(lambda r:count(r,'q_max_23')),(205,130,0))
    check('the same per seed at rate 0.10',[count([x for x in P['plain_0.10'] if x['seed']==s],'q_max_23') for s in SEEDS],[26,25,21,30,28])
    check('expected in PC2-PC3 from random segments of the same lengths',[f"{col(X[c],'later_reference').sum():.1f}" for c in CONDITIONS],['205.0','142.7','0.0'])
    check('epochs reaching B on Q',each(lambda r:int((col(r,'q_max_23')>=col(r,'bound_23')-TOL).sum())),(66,0,0))
    check('median drawdown on Q (%)',middle('q_max_23'),('7.50','0.11','0.00'))
    check('largest drawdown on Q at rate 0.10 (%)',pct(col(P['plain_0.10'],'q_max_23').max()),'1.77')
    shares = col(P['plain_0.10'],'death_share_12')
    assert shares.max()<.0165
    check('mean cosine, median',each(lambda r:f"{np.median(col(r,'cosine')):.2f}"),('-0.52','-0.33','0.84'))
    check('epochs with a negative mean cosine',each(lambda r:int((col(r,'cosine')<0).sum())),(205,205,0))
    check('largest drawdown over two updates',each(lambda r:int((col(r,'weight_length')==2).sum())),(197,178,0))
    check('net displacement over path length, median (%)',middle('net_over_path'),('3.50','5.06','22.65'))
    check('epochs with negatively correlated loss changes',each(lambda r:int((col(r,'loss_lag')<0).sum())),(205,205,2))
    loss = [sum(r['loss_return']!='' and float(r['loss_return'])>float(r['loss_return_mean']) for r in X[c]) for c in CONDITIONS]
    check('loss returns above the mean for that length',loss[:2],[118,72])
    by_seed = lambda c,f:[int(sum(f(r) for r in X[c] if r['seed']==s)) for s in SEEDS]
    check('the same per seed',[by_seed(c,lambda r:r['loss_return']>r['loss_return_mean']) for c in CONDITIONS[:2]],[[22,21,25,34,16],[15,17,14,12,14]])
    check('no loss return on that segment, per seed',[by_seed(c,lambda r:r['loss_return']<=TOL) for c in CONDITIONS[:2]],[[12,14,13,5,19],[22,20,24,27,23]])
    check('returns after changing the averaging',tuple(count(X[c],'averaging_weight_max') for c in CONDITIONS),(0,0,205))
    check('returns over the same steps before',tuple(count(X[c],'unchanged_weight_max') for c in CONDITIONS),(205,205,0))
    check('median drawdown after undoing momentum (%)',pct(np.median(col(X['momentum_0.01'],'averaging_weight_max'))),'23.79')
    check('median PC2-PC3 bound after averaging (%)',[pct(np.median(col(X[c],'averaging_bound'))) for c in CONDITIONS[:2]],['87.55','88.23'])
    assert all(count(X[c],'averaging_bound')==205 for c in CONDITIONS[:2])
    v = col(X['plain_0.10'],'perpendicular_bound')
    check('perpendicular updates at rate 0.10 (%)',(pct(v.min()),pct(v.max()),count(X['plain_0.10'],'perpendicular_leading_bound')),('78.38','90.95',0))
    t = (np.arange(1,100)-.5)*np.pi/99
    curve = {k:dist(np.c_[np.cos(k*t)/k,np.cos((k+1)*t)/(k+1)]) for k in (1,2)}
    (b,d),*_ = bars(curve[2])
    check('limiting curve: PC1-PC2 loops, bound and death (%)',(len(bars(curve[1])),pct(1-b/d),pct(d/curve[2].max())),(0,'92.04','49.14'))
    # Rows of the two tables typeset directly in the article.
    control = []
    for s in SEEDS:
        r = [x for x in P['plain_0.10'] if x['seed']==s]
        control.append([str(s),f"{r[0]['final_accuracy']:.2f}",str(count(r,'weight_max')),pct(np.median(col(r,'weight_max'))),str(count(r,'bars_12')),str(count(r,'q_max_12')),
                        str(count(r,'bars_23')),pct(np.median(col(r,'bound_23'))),str(count(r,'q_max_23')),str(count(r,'residual_95'))])
    check('Control runs',control,[
        ['221401','82.38','41','15.19','8','0','41','88.94','26','10'],['221402','83.01','41','12.38','4','0','41','88.72','25','5'],
        ['221403','82.27','41','12.40','10','1','41','88.91','21','5'],['221404','82.77','41','12.81','2','1','41','89.33','30','6'],
        ['221405','82.56','41','16.11','10','1','41','89.21','28','5']])
    check('guarantees per seed at 99% of the variance, rate 0.10',by_seed('plain_0.10',lambda r:r['guarantee_99']>TOL),[28,29,27,31,30])
    larger = []
    for name in ('unmatched_0.01',*CONDITIONS):
        for share in (95,99):
            m = col(X[name],f'components_{share}').astype(int)
            larger.append([name,str(share),f'{m.min()}--{m.max()}',str(count(X[name],f'loop_{share}',0)),str(count(X[name],f'guarantee_{share}')),
                           pct(np.median(col(X[name],f'guarantee_{share}')))])
    check('Leading components at 95% and 99% explained variance',larger,[
        ['unmatched_0.01','95','18--22','205','204','14.24'],['unmatched_0.01','99','42--51','205','205','18.00'],
        ['plain_0.01','95','18--23','205','204','12.50'],['plain_0.01','99','41--52','205','205','17.59'],
        ['plain_0.10','95','25--29','205','31','0.00'],['plain_0.10','99','62--65','173','145','5.77'],
        ['momentum_0.01','95','5--6','0','0','0.00'],['momentum_0.01','99','11--14','0','0','0.00']])
    for label,value in seen.items():
        if not label.startswith('Table'): print(f'  {label}: {value}')
    (out/'control_rows.txt').write_text(''.join(' & '.join(r)+' \\\\\n' for r in control))
    (out/'projection_rows.txt').write_text(''.join(' & '.join(r[1:])+' \\\\\n' for r in larger))

def main():
    write_reference = sys.argv[1:]==['--write-reference']
    out = Path(sys.argv[1]).resolve() if len(sys.argv)>1 and not write_reference else ROOT/'work/step_size'
    out.mkdir(parents=True,exist_ok=True)
    frozen()
    jobs = [(c,s) for c in CONDITIONS for s in SEEDS]+[('unmatched_0.01',s) for s in range(171301,171306)]
    with ProcessPoolExecutor(max_workers=min(4,os.cpu_count() or 1)) as pool:
        results = list(pool.map(one_run,jobs))
    planned = [r for a,_ in results for r in a]
    explored = [r for _,b in results for r in b]
    write(out/'epochs.csv',planned)
    write(out/'exploratory.csv',explored)
    if write_reference: write(HERE/'expected/exploratory.csv',explored)
    for c in CONDITIONS: compare(f'{c}.csv',[r for r in planned if r['condition']==c])
    compare('exploratory.csv',[{k:r.get(k,'') for k in dict.fromkeys(k for x in explored for k in x)} for r in explored])
    quoted(planned,explored,out)
    print('Rule fixed before training: returns survive the change of step size (at least 37 of 41 epochs for every seed).')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without Python optimisation so all checks execute.')
    main()
