"""Directions of consecutive updates and paths with perpendicular updates (Appendix C.4).

Reads only the stored distances of the 205 matched epochs in each training condition.
Run without arguments to compare with the reference rows, or give an output directory.
"""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(var,'1')
from pathlib import Path
import csv, math, sys
import numpy as np
from gudhi._ripser_ext import _full
from scipy.spatial.distance import squareform
from theorem_checks import dist, scan

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/'analysis/update_directions.csv'
TOL = 1e-6
FIELDS = ['condition','run','epoch','mean_cosine','bound','perpendicular_bound',
          'perpendicular_leading_bound','perpendicular_weight_max','weight_max','weight_max_length',
          'q_max','q_max_length']

def epochs():
    """Yield the 99 by 99 distance array of each matched epoch."""
    for seed in range(221401,221406):
        with np.load(ROOT/f'extension/records/{seed}/windows.npz',allow_pickle=False) as f:
            numbers, momentum = f['epochs'].tolist(), f['distances']
        assert numbers==[*range(55,76),*range(91,111)]
        for epoch,row in zip(numbers,momentum,strict=True):
            with np.load(ROOT/f'followup/records/plain_{seed}/input-{epoch}.npz',allow_pickle=False) as f:
                plain = f['D']
            for condition,d in (('plain',plain),('momentum',squareform(row))):
                assert d.shape==(99,99) and np.allclose(d,d.T) and not np.diag(d).any()
                yield condition,seed,epoch,d

def cosines(d):
    """Cosine of the angle between updates j and j+1, from three distances."""
    step, two = np.diag(d,1), np.diag(d,2)
    return (two**2-step[:-1]**2-step[1:]**2)/(2*step[:-1]*step[1:])

def scores(d):
    """Unwhitened PCA scores by double centring."""
    z = d**2
    mean = z.mean(axis=0)
    value,vector = np.linalg.eigh((np.add.outer(mean,mean)-z-mean.mean())/2)
    return vector[:,::-1]*np.sqrt(value[::-1].clip(0))

def strongest(plot):
    """The retained bar with the largest death/birth ratio, smaller birth first on ties."""
    bars = _full(np.ascontiguousarray((plot+plot.T)/2),1,np.inf,2)[1]
    bars = [(float(b),float(e)) for b,e in bars if e-b>1e-9 and 1-b/e>TOL]
    return max(bars,key=lambda bar:(1-bar[0]/bar[1],-bar[0])) if bars else None

def bound(plot):
    bar = strongest(plot)
    return 1-bar[0]/bar[1] if bar else 0.

def largest(drawdown,allowed):
    """Largest drawdown and its length in updates, with the earliest start and end on ties."""
    values = np.where(allowed,drawdown,-1.)
    i,k = np.unravel_index(np.argmax(values),values.shape)
    return float(values[i,k]),int(k-i)

def measure(d):
    later = np.triu(np.ones(d.shape,bool),1)
    drawdown = scan(d)[1]
    plot = dist(scores(d)[:,1:3])
    b,e = strongest(plot)
    qualifies = later&(plot<=b+1e-12)&(scan(plot)[0]>=e-1e-12)
    # Perpendicular updates of the same lengths: squared distances add along the path.
    total = np.r_[0.,np.cumsum(np.diag(d,1)**2)]
    path = np.sqrt(np.abs(np.subtract.outer(total,total)))
    s = scores(path)
    weight,length = largest(drawdown,later)
    q,q_length = largest(drawdown,qualifies)
    return [float(cosines(d).mean()),1-b/e,bound(dist(s[:,1:3])),bound(dist(s[:,:2])),
            float(scan(path)[1].max()),weight,length if weight>TOL else 0,q,q_length if q>TOL else 0]

def compare(rows):
    with REFERENCE.open(newline='') as f:
        expected = list(csv.reader(f))
    assert expected[0]==FIELDS and len(expected)==len(rows)+1
    for left,right in zip(expected[1:],rows,strict=True):
        assert left[:3]==[str(v) for v in right[:3]]
        assert all(math.isclose(float(a),b,rel_tol=1e-7,abs_tol=1e-8) for a,b in zip(left[3:],right[3:],strict=True)),left[:3]

def check_bounds(rows):
    """The observed bounds must equal those of the main analysis."""
    names = {'plain':'single epoch, second five','momentum':'single epoch, momentum 0.90'}
    with (ROOT/'analysis/residual_threshold.csv').open(newline='') as f:
        known = {(r['setting'],r['run'],int(float(r['epoch']))):(float(r['bound']),float(r['weight_max']),float(r['q_max']))
                 for r in csv.DictReader(f) if r['setting'] in names.values() and r['plane']=='PC2-PC3'}
    for r in rows:
        row = dict(zip(FIELDS,r))
        np.testing.assert_allclose((row['bound'],row['weight_max'],row['q_max']),
                                   known[names[row['condition']],str(row['run']),row['epoch']],rtol=1e-6,atol=1e-8)

def report(rows):
    """Check the update cosines, drawdown durations and observed and perpendicular path bounds in Section 5.2 and Appendix C.4."""
    table = {c:{k:np.array([r[j] for r in rows if r[0]==c]) for j,k in enumerate(FIELDS) if j>2}
             for c in ('plain','momentum')}
    p,m = table['plain'],table['momentum']
    assert all(len(t['bound'])==205 for t in (p,m))
    assert (p['mean_cosine']<0).all() and (m['mean_cosine']>0).all()
    for t in (p,m):
        assert (t['perpendicular_bound']>TOL).all()
        assert not t['perpendicular_leading_bound'].any() and not t['perpendicular_weight_max'].any()
    assert not m['weight_max'].any()
    def summary(t,key,scale,digits):
        v = scale*t[key]
        return tuple(f'{x:.{digits}f}' for x in (np.median(v),v.min(),v.max()))
    quoted = {
        ('plain','mean_cosine'):('-0.523','-0.677','-0.360'),
        ('momentum','mean_cosine'):('0.842','0.810','0.864'),
        ('plain','perpendicular_bound'):('81.60','64.00','89.16'),
        ('momentum','perpendicular_bound'):('90.04','84.66','91.80'),
        ('plain','bound'):('71.85','23.49','85.67'),
        ('momentum','bound'):('91.51','90.03','92.21')}
    for (condition,key),values in quoted.items():
        unit = (1,3) if key=='mean_cosine' else (100,2)
        found = summary(table[condition],key,*unit)
        assert found==values,(condition,key,found)
        print(f'{condition:9s}{key:21s}median {found[0]}, range {found[1]} to {found[2]}')
    lengths = (int((p['weight_max_length']==2).sum()),int(np.median(p['q_max_length'])),int((p['q_max_length']<=4).sum()))
    assert lengths==(197,62,70),lengths
    print('Plain SGD: the largest weight drawdown spans two updates in %d of 205 epochs. On qualifying '
          'segments the median length is %d updates, with at most four in %d epochs.'%lengths)

def main():
    rows = [[condition,seed,epoch,*measure(d)] for condition,seed,epoch,d in epochs()]
    if len(sys.argv)>1:
        folder = Path(sys.argv[1])
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/'update_directions.csv').open('w',newline='') as f:
            csv.writer(f,lineterminator='\n').writerows([FIELDS,*rows])
    check_bounds(rows)
    report(rows)
    compare(rows)
    print('Update directions and perpendicular paths match the',len(rows),'reference rows.')

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without Python optimisation so all checks execute.')
    main()
