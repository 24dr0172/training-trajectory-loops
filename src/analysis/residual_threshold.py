"""Residual distance of the strongest loop in each plot against the threshold in Theorem 2.

usage: python -B residual_threshold.py ARCHIVE OUT.csv
ARCHIVE is the extracted folder trajectory_returns.

One row per plot. For the strongest loop [b, d) the script lists all qualifying
segments (plotted end distance <= b, plotted peak >= d), then records
  ratio      smallest residual distance over them, divided by sqrt(d^2 - b^2)
  below      number of them with a positive Theorem 2 bound above tolerance
  peak_condition  number of them whose weight distance is below their own plotted peak
             (Remark 2, positive lower bound above tolerance)
  q_min/max  smallest and largest drawdown in weight space on these segments
  weight_max largest drawdown in weight space over all segments
"""
import csv, os, sys
for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[k] = '1'
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial.distance import squareform

ROOT = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(ROOT/'code')]
from metrics import anchored, dist
from resnet20 import collapsed_h1, pca

AXES = {'PC1-PC2': slice(0, 2), 'PC2-PC3': slice(1, 3)}
TOL = 1e-6

def peaks(d):
    return np.maximum.accumulate(np.triu(d), axis=1)

def drawdown(d, a):
    return np.triu(1 - np.divide(d, a, out=np.ones_like(d), where=a > 0), 1)

def measure(job):
    setting, run, epoch, plane, rate, load, arg = job
    D = load(arg)
    X, var = pca(D)
    P = dist(X[:, AXES[plane]])
    A, W = peaks(P), drawdown(D, peaks(D))
    row = dict(setting=setting, run=run, epoch=epoch, plane=plane, rate=rate, states=len(D),
               variance=var[AXES[plane]].sum(), weight_max=W.max(), plot_max=drawdown(P, A).max(),
               bars=0, birth='', death='', bound=0., death_share='', pairs=0, ratio='', residual='',
               below=0, peak_condition=0, peak_bound='', q_min='', q_max='')
    z = collapsed_h1(P)
    z = z[1 - z[:, 0]/z[:, 1] > TOL] if len(z) else z
    if len(z):
        b, d = max(z, key=lambda t: (1 - t[0]/t[1], -t[0]))
        Q = np.triu((P <= b) & (A >= d), 1)
        assert Q.any()
        res = np.sqrt(np.maximum(0, D[Q]**2 - P[Q]**2))
        thr = np.sqrt(d*d - b*b)
        sure = 1 - np.sqrt(b*b + res**2)/d
        assert np.all(W[Q] + 1e-9 >= sure) and np.all(W[Q] + 1e-9 >= 1 - D[Q]/A[Q])
        row.update(bars=len(z), birth=b, death=d, bound=1 - b/d, death_share=d/P.max(), pairs=int(Q.sum()),
                   ratio=res.min()/thr, residual=res.min(), below=int((sure > TOL).sum()),
                   peak_condition=int((1 - D[Q]/A[Q] > TOL).sum()), peak_bound=(1 - D[Q]/A[Q]).max(),
                   q_min=W[Q].min(), q_max=W[Q].max())
    return row

def gram(p): return anchored(np.load(p))
def flat(p): return squareform(np.load(p))
def every(a):
    p, r, skip = a
    d = squareform(np.load(p))[skip:, skip:]
    i = np.arange(10//r - 1, 2000, 10//r)
    return d[np.ix_(i, i)]
def packed(a):
    with np.load(a[0]) as f: return squareform(f['distances'][a[1]])
def single(p):
    with np.load(p) as f: return f['D']
def game(a):
    with np.load(a[0]) as f: return dist(f[a[1]])

EPOCHS = list(range(55, 76)) + list(range(91, 111))

def jobs():
    both = ('PC1-PC2', 'PC2-PC3')
    for p in sorted((ROOT/'data/cohort').glob('*__stepgram.npy')):
        for v in both: yield 'epoch ends', p.name.split('__stepgram')[0], '', v, 1, gram, p
    for s in (19001, 19002, 19003):
        p = ROOT/f'data/resnet20/{s}/distances.npy'
        for r in (1, 2, 5, 10):
            for v in both: yield ('epoch ends' if r == 1 else 'ResNet-20 dense'), str(s), '', v, r, every, (p, r, 0)
    for p in sorted((ROOT/'followup/records').glob('*/input-200.npz')):
        arm, s = p.parent.name.split('_')
        for v in both: yield {'m99': 'constant 0.99', 'm90': 'constant 0.90', 'resnet': 'ResNet-20 SGD'}[arm], s, '', v, 1, single, p
    for s in range(171301, 171306):
        for v in both: yield 'CNN dense', str(s), '', v, 10, every, (ROOT/f'data/dense/smallcnn_cifar10__sgd__seed{s}.npy', 10, 1)
        for j, e in enumerate(EPOCHS):
            for v in both: yield 'single epoch, unmatched plain', str(s), e, v, 'all', packed, (ROOT/f'data/windows/{s}.npz', j)
    for s in range(221401, 221406):
        for e in EPOCHS:
            for v in both: yield 'single epoch, matched plain', str(s), e, v, 'all', single, ROOT/f'followup/records/plain_{s}/input-{e}.npz'
        for j, e in enumerate(EPOCHS):
            for v in both: yield 'single epoch, momentum 0.90', str(s), e, v, 'all', packed, (ROOT/f'momentum/records/{s}/windows.npz', j)
    for i in range(5): yield 'game', str(i), '', 'PC1-PC2', 'all', game, (ROOT/'minmax/checkpoints.npz', f'gan{i}')

if __name__ == '__main__':
    work = list(jobs())
    with Pool(int(os.environ.get('WORKERS', 3))) as pool:
        out = list(pool.imap(measure, work, chunksize=1))
    with open(sys.argv[2], 'w', newline='') as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    groups = {}
    for r in out: groups.setdefault((r['setting'], r['plane'], r['rate']), []).append(r)
    print(f"{'setting':32}{'plane':9}{'rate':5} plots loops below peak  min-ratio  max-ratio  reach   q_max range     weight_max range")
    for k, g in groups.items():
        L = [r for r in g if r['bars']]
        f = lambda v: f'{min(v):9.2f} {max(v):9.2f}' if v else ' '*19
        print(f'{k[0]:32}{k[1]:9}{k[2]!s:5}{len(g):6}{len(L):6}{sum(r["below"] > 0 for r in L):6}{sum(r["peak_condition"] > 0 for r in L):5}',
              f([r['ratio'] for r in L]), f'{sum(r["q_max"] >= r["bound"] - TOL for r in L):6}',
              f([100*r['q_max'] for r in L]), f([100*r['weight_max'] for r in g]))
