"""Exploratory checks on segment selection (Section 5, Appendix D and the planned comparison in README.md).

Uses only the stored distances in the extracted research package. Covers the 205 epochs of each
matched group and the 205 epochs of the unmatched plain runs, and stops if a number quoted in
the paper differs. Takes a few seconds.

    python -B comparisons/segment_checks.py path/to/trajectory_returns [--tables DIR]
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(var,'1')
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, ast
import numpy as np
from gudhi._ripser_ext import _full
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

TOL, N = 1e-6, 99
I, K = np.triu_indices(N,1)
SPAN = K-I
TWO_UPDATES = np.flatnonzero(SPAN == 2)
EPOCHS = [*range(55,76),*range(91,111)]

def peaks(d):
    """Largest distance from the start of each segment (i,k), over the pairs I,K."""
    a = np.zeros_like(d)
    for i in range(N):
        a[i,i:] = np.maximum.accumulate(d[i,i:])
    return a[I,K]

def drawdown(d):
    a = peaks(d)
    return np.where(a>0,1-d[I,K]/np.where(a>0,a,1),0.)

def plot(d,columns):
    """Distances in the plane of the given principal components."""
    z = d**2
    mean = z.mean(axis=0)
    value,vector = np.linalg.eigh((np.add.outer(mean,mean)-z-mean.mean())/2)
    x = (vector[:,::-1]*np.sqrt(value[::-1].clip(0)))[:,columns]
    p = np.sqrt(((x[:,None]-x[None])**2).sum(-1))
    return (p+p.T)/2

def loops(p):
    """Retained loops, strongest first."""
    bars = [(float(b),float(d)) for b,d in _full(np.ascontiguousarray(p),1,np.inf,2)[1] if d-b>1e-9 and 1-b/d>TOL]
    return sorted(bars,key=lambda bar:(bar[0]/bar[1],bar[0]))

def qualifying(p,bar):
    return (p[I,K]<=bar[0]+1e-12)&(peaks(p)>=bar[1]-1e-12)

def load_cycle(package):
    """The cycle reduction from the package, without running the rest of that script."""
    tree = ast.parse((package/'window_checks/check_windows.py').read_text())
    body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='representative']
    assert len(body)==1
    space = {'np':np,'connected_components':connected_components}
    exec(compile(ast.Module(body,[]),'check_windows.py','exec'),space)
    return space['representative']

def exact(p,value):
    """The entry of p that a scale stands for."""
    entries = p[I,K]
    return entries[np.abs(entries-value).argmin()]

def peak_selections(p, d, q):
    """Table D.2. Rank within each epoch before testing any endpoint distances."""
    # np.triu_indices enumerates the pairs in increasing start, then end, order.
    ranked = np.argsort(-drawdown(p), kind='stable')[:int(q.sum())]
    selected = (np.flatnonzero(q), ranked, TWO_UPDATES, np.arange(len(I)))
    a = peaks(p)
    g = np.zeros_like(a)
    valid = a > 0
    g[valid] = 1 - d[I[valid], K[valid]] / a[valid]
    g[g <= TOL] = 0
    assert np.all(g <= drawdown(d) + 1e-8)
    return [(len(s), np.count_nonzero(g[s]), g[s].max(initial=0)) for s in selected]

def selection_data(results, name):
    """Epoch by selection by statistic (segments, certified segments, largest peak bound)."""
    data = np.array([record for group, _, _, _, record in results if group == name])
    assert data.shape == (205, 4, 3)
    assert np.array_equal(data[:, 0, 0], data[:, 1, 0])
    assert np.all(data[:, 2, 0] == 97)
    assert np.all(data[:, 3, 0] == 4851)
    return data

def check_selections(results):
    data = selection_data(results, 'plain 0.01')
    qualifying_best, _, two_best, all_best = data[:, :, 2].T
    assert np.array_equal(qualifying_best > 0, all_best > 0)
    # Compare unrounded maxima within each epoch, including zeros where the condition fails.
    assert np.array_equal(two_best, all_best)
    # pool.map preserves jobs() order, with 41 consecutive plain records per seed.
    extra = (data[:, 1, 1] - data[:, 0, 1]).reshape(5, len(EPOCHS)).sum(axis=1)
    assert extra.tolist() == [19, 11, 23, 71, 30], extra
    rows = []
    labels = ('Qualifying segments', 'Largest plotted drawdowns', 'Two-update segments', 'All segments')
    for label, result in zip(labels, data.transpose(1, 0, 2), strict=True):
        count, positive, best = result.T
        rows.append(f'{label} & {int(count.sum()):,} & {int(positive.sum()):,} & '
                    f'{np.count_nonzero(best)} & {100 * best.mean():.2f}' + r'\\')
    assert np.array_equal(data[:,:,:2].sum(axis=0), [[19148,1016],[19148,1170],[19885,1267],[994455,6291]])
    assert list((data[:,:,2]>0).sum(axis=0)) == [67,66,67,67]
    assert (data[:,:,2].mean(axis=0)*100).round(2).tolist() == [14.27,14.84,15.36,15.36]
    print('Peak condition verified for 205 matched plain epochs.', *rows, sep='\n')
    print('Two-update and exhaustive maxima agree in all 205 matched plain epochs.')

    initial = selection_data(results, 'unmatched 0.01')
    qualifying_best, _, two_best, all_best = initial[:, :, 2].T
    assert np.count_nonzero(qualifying_best) == 68
    assert np.count_nonzero(all_best) == 70
    assert np.array_equal(two_best > 0, all_best > 0)
    assert np.count_nonzero(two_best == all_best) == 204
    assert np.count_nonzero((two_best == all_best) & (all_best > 0)) == 69
    print('First five plain runs: 68 qualifying, 70 two-update and 70 exhaustive epochs certified.')
    print('Two-update and exhaustive maxima agree in 204 of 205 epochs (69 of 70 positive).')
    return rows

def measure(job):
    group,seed,epoch,d,package = job
    comparison = None
    r, out, planes, margins = drawdown(d), Counter(), {}, None
    out['anywhere'] = r.max()>TOL
    for name,columns in (('12',[0,1]),('23',[1,2])):
        p = plot(d,columns)
        bars = loops(p)
        if not bars:
            continue
        q, bound = qualifying(p,bars[0]), 1-bars[0][0]/bars[0][1]
        reach = q&(r>=bound-TOL)
        planes[name] = bound
        out['loop '+name], out['returned '+name], out['reached '+name] = 1, (q&(r>TOL)).any(), reach.any()
        if name=='23':
            a = peaks(p)
            ii, kk = I[q], K[q]
            mid = np.arange(len(d))
            J = (ii[:,None]<mid) & (mid<kk[:,None]) & (p[ii]>=bars[0][1]-1e-12)
            assert J.any(axis=1).all()
            maximum = np.where(J,d[ii],0.).max(axis=1)
            out['some j'] = (1-d[ii,kk]/maximum>TOL).any()
            minimum = np.where(J,d[ii],np.inf).min(axis=1)
            out['every j'] = (1-d[ii,kk]/minimum>TOL).any()
            residual = np.sqrt((d[I,K]**2-p[I,K]**2).clip(0))
            out['residual condition'] = (q&(1-np.sqrt(bars[0][0]**2+residual**2)/bars[0][1]>TOL)).any()
            guarantee = np.where(a>0,1-d[I,K]/np.where(a>0,a,1),-np.inf)[q].max()
            out['peak condition'] = guarantee>TOL
            out['peak condition and reached'] = guarantee>TOL and reach.any()
            out['peak condition guarantees the bound'] = guarantee>=bound and reach.any()
            margins = guarantee,residual[q].min()/np.sqrt(bars[0][1]**2-bars[0][0]**2)
        if name=='23' and group in ('plain 0.01','unmatched 0.01'):
            comparison = peak_selections(p,d,q)
        if name=='23' and group=='plain 0.01':
            for least in (3,10):
                out[f'reached, {least} updates or more'] = (reach&(SPAN>=least)).any()
                out[f'returned, {least} updates or more'] = (q&(r>TOL)&(SPAN>=least)).any()
            out['reached, largest on two updates'] = reach.any() and SPAN[np.where(q,r,-1).argmax()]==2
            cycle = load_cycle(package)
            scales = [exact(p,s) for s in bars[0]]
            for order,reverse in (('first',False),('second',True)):
                edges = {tuple(sorted(e)) for e in cycle(p,*scales,reverse)[0]}
                out[f'reached on one cycle, {order} order'] = any((I[j],K[j]) in edges for j in np.flatnonzero(reach))
        if name=='12' and group=='plain 0.01':
            top, large = drawdown(p).max(), [bar for bar in bars if bar[1]>=.01*p.max()]
            for rule,bar in (('strongest first',bars[0] if bars[0] in large else None),('cutoff first',large[0] if large else None)):
                if bar:
                    fails = r[qualifying(p,bar)].max()<1-bar[0]/bar[1]-TOL
                    out[rule+', epochs'], out[rule+', fail'], out[rule+', missed'] = 1, fails, fails and r.max()>=top-TOL
    if len(planes)==2:
        out['both planes'] = 1
        if all(r.max()>=bound-TOL for bound in planes.values()):
            out['both bounds within reach'] = 1
            for name in planes:
                out['then reached '+name] = out['reached '+name]
    return group,{k:int(v) for k,v in out.items()},planes.get('23'),margins,comparison

def jobs(package):
    for seed in range(221401,221406):
        for group,path in (('momentum',package/f'momentum/records/{seed}/windows.npz'),
                           ('plain 0.10',package/f'step_size/records/{seed}/windows.npz')):
            with np.load(path,allow_pickle=False) as f:
                assert f['epochs'].tolist()==EPOCHS
                for epoch,row in zip(EPOCHS,f['distances'],strict=True):
                    yield group,seed,epoch,squareform(row),package
        for epoch in EPOCHS:
            with np.load(package/f'followup/records/plain_{seed}/input-{epoch}.npz',allow_pickle=False) as f:
                yield 'plain 0.01',seed,epoch,f['D'],package
    for seed in range(171301,171306):
        with np.load(package/f'data/windows/{seed}.npz',allow_pickle=False) as f:
            assert f['epochs'].tolist()==EPOCHS
            for epoch,row in zip(EPOCHS,f['distances'],strict=True):
                yield 'unmatched 0.01',seed,epoch,squareform(row),package

def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('extracted_package',type=Path)
    parser.add_argument('--tables', type=Path, metavar='DIR', help='export supporting segment counts and the rows of Table D.2')
    args = parser.parse_args()
    package = args.extracted_package.resolve()
    if not __debug__:
        raise SystemExit('Use Python without optimisation.')
    with ProcessPoolExecutor(min(6,os.cpu_count() or 1)) as pool:
        results = list(pool.map(measure,jobs(package),chunksize=8))
    total, bounds, margins, epochs = {}, {}, {}, Counter()
    for group,row,bound,margin,_ in results:
        margins.setdefault(group,[]).append(margin)
        epochs[group] += 1
        total.setdefault(group,Counter()).update(row)
        bounds.setdefault(group,[]).append(bound)
    assert dict(epochs)==dict.fromkeys(('plain 0.01','momentum','plain 0.10','unmatched 0.01'),205)
    names = {'plain 0.01':'Plain SGD, rate 0.01','momentum':'Momentum 0.90, rate 0.01','plain 0.10':'Plain SGD, rate 0.10'}
    rows = []
    for group,label in names.items():
        t, b = total[group], bounds[group]
        assert t['loop 23']==205
        counts = [t[k] for k in ('residual condition','peak condition','anywhere','returned 23','reached 23','some j','every j')]
        rows.append(' & '.join([label,f'{100*min(b):.2f}--{100*max(b):.2f}',*map(str,counts)])+' \\\\')
    print(*rows,sep='\n')
    assert [row.split(' & ')[1:] for row in map(lambda x: x.rstrip(' \\'), rows)] == [
        ['23.49--85.67','0','67','205','205','66','123','73'],
        ['90.03--92.21','0','0','0','0','0','0','0'],
        ['84.90--91.20','0','0','205','130','0','0','0']]
    selections = check_selections(results)
    plain = total['plain 0.01']
    pooled = plain+total['unmatched 0.01']
    quoted = [(plain,{'loop 12':166,'returned 12':164,'reached 12':156,'reached 23':66,
                      'reached, 3 updates or more':41,'reached, 10 updates or more':5,
                      'returned, 3 updates or more':205,'returned, 10 updates or more':205,
                      'reached, largest on two updates':64,
                      'peak condition and reached':64,'peak condition guarantees the bound':43,
                      'reached on one cycle, first order':21,'reached on one cycle, second order':22,
                      'strongest first, epochs':159,'strongest first, fail':10,'strongest first, missed':1,
                      'cutoff first, epochs':161,'cutoff first, fail':10,'cutoff first, missed':1}),
              (total['unmatched 0.01'],{'reached 23':68,'peak condition guarantees the bound':49}),
              (pooled,{'both planes':341,'both bounds within reach':131,'then reached 12':125,'then reached 23':122})]
    for counts,expected in quoted:
        for name,value in expected.items():
            assert counts[name]==value,(name,counts[name],value)
            print(f'{name:36s}{value:4d}')
    guarantee = np.array(margins['plain 0.01'])[:,0]
    median = f'{100*np.median(guarantee[guarantee>TOL]):.2f}'
    assert median=='45.04',median
    print(f'Median bound from the peak condition in certified epochs, percent {median}')
    for group,expected in (('plain 0.01','1.32--6.22'),('momentum','2.71--3.28')):
        ratio = np.array(margins[group])[:,1]
        text = f'{ratio.min():.2f}--{ratio.max():.2f}'
        assert text==expected,(group,text)
        print(f'residual over threshold, {group:11s}{text}')
    if args.tables:
        args.tables.mkdir(parents=True, exist_ok=True)
        (args.tables/'matched.tex').write_text('\n'.join(rows) + '\n')
        (args.tables/'selections.tex').write_text('\n'.join(selections) + '\n')
    print('Table D.2 and all checked counts agree with the stored distances.')

if __name__=='__main__':
    main()
