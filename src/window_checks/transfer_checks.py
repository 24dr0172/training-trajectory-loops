"""Check lower bounds on weight drawdown and compare returns on the same segments.
Run from the package root with python -B window_checks/transfer_checks.py [--check].
With --check the output must agree with window_checks/transfer_checks.txt.
"""
import csv, math, os, sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool
ROOT = Path(__file__).resolve().parents[1]
LINES = []
def emit(*a):
    LINES.append(' '.join(str(x) for x in a)); print(LINES[-1], flush=True)
def dist(X): return np.sqrt(np.maximum(((X[:, None] - X[None])**2).sum(2), 0))
def peaks(D): return np.array([np.r_[np.zeros(i), np.maximum.accumulate(D[i, i:])] for i in range(len(D))])
def pc(D, axes):
    n = len(D); J = np.eye(n) - 1/n; w, V = np.linalg.eigh(-J @ D**2 @ J / 2)
    o = np.argsort(w)[::-1][axes]; return dist(V[:, o]*np.sqrt(np.maximum(w[o], 0)))
def leading(D):
    import gudhi
    st = gudhi.SimplexTree.create_from_array(D, max_filtration=D.max())
    if len(D) > 150: st.collapse_edges()
    st.expansion(2); st.compute_persistence(homology_coeff_field=2, min_persistence=0)
    g = st.persistence_intervals_in_dimension(1); g = g[g[:, 1] > g[:, 0]]
    return g[np.lexsort((g[:, 0], g[:, 0]/g[:, 1]))[0]]
def transfer(job):
    """Largest value of each bound over the qualifying segments of the maximally persistent bar."""
    D, axes = job; E = pc(D, axes); I = np.triu_indices(len(D), 1)
    AE = peaks(E)[I]; e, w = E[I], D[I]
    if not (e < AE).any(): return None
    try: b, d = leading(E)
    except IndexError: return None
    m = w > 0; c = e[m]/w[m]; Q = (e <= b) & (AE >= d)
    return (1 - c.max()*b/(c.min()*d) if c.min() > 0 else -1, (1 - np.sqrt(b*b + w[Q]**2 - e[Q]**2)/d).max(), (1 - w[Q]/AE[Q]).max())
if __name__ == '__main__':
    rows = [r for r in csv.DictReader(open(ROOT/'followup/window_outcomes.csv')) if r['arm'] == 'plain' and r['variant'] == 'full']
    short = [r for r in rows if r['shortfall'] == '1']
    gap = sorted(100*(float(r['B']) - float(r['M'])) for r in short)
    emit('matched plain windows', len(rows), 'shortfalls', len(short), 'deficits pp', np.round(gap, 3), '>=1 pp', sum(x >= 1 for x in gap))
    emit('component-restricted', sum(r['component_shortfall'] == '1' for r in rows))
    emit('projected maximiser: overstated on shortfalls', sum(float(r['view_best']) - float(r['w_at_view']) > 1e-6 for r in short), 'of', len(short))
    old = {(r['seed'], r['epoch']): r for r in csv.DictReader(open(ROOT/'window_checks/expected/direct_scans.csv'))}
    miss = {(r['seed'], r['epoch']) for r in csv.DictReader(open(ROOT/'window_checks/expected/panel_pairs.csv')) if r['shortfall'] == '1'}
    emit('unmatched plain: overstated at projected maximiser', sum(old[k]['p_greater'] == '1' for k in miss), 'of', len(miss))
    Z = np.load(ROOT/'minmax/checkpoints.npz')
    for i in range(5):
        D = dist(Z[f'gan{i}']); E = pc(D, [0, 1]); b, d = leading(E); I = np.triu_indices(len(D), 1)
        AE, AD = peaks(E)[I], peaks(D)[I]; e, w = E[I], D[I]; m = w > 0; c = e[m]/w[m]
        Q = (e <= b) & (AE >= d); exact = 1 - w[Q]/d
        emit(f'game {i}: ratio bound {100*max(0, 1-c.max()*b/(c.min()*d)):.2f}  residual bound min/max over pairs {100*(1-np.sqrt(b*b+w[Q]**2-e[Q]**2)/d).min():.2f} {100*(1-np.sqrt(b*b+w[Q]**2-e[Q]**2)/d).max():.2f}  measured min {100*(1-w[Q]/AD[Q]).min():.2f}')
    for s, (i, k) in ((19001, (142, 2000)), (19002, (144, 2000)), (19003, (141, 2000))):
        v = np.load(ROOT/f'data/resnet20/{s}/distances.npy'); D = np.zeros((2000, 2000)); D[np.triu_indices(2000, 1)] = v; D += D.T
        emit(s, 'weight drawdown on qualifying segment', f'{100*(1 - D[i-1, k-1]/D[i-1, i-1:k].max()):.3f}%', 'maximum', f'{100*max(0, (1 - D[np.triu_indices(2000,1)]/peaks(D)[np.triu_indices(2000,1)]).max()):.3f}%')
    old, new = [], []
    for s in range(171301, 171306):
        for v in np.load(ROOT/f'data/windows/{s}.npz')['distances']:
            D = np.zeros((99, 99)); D[np.triu_indices(99, 1)] = v; old.append(D + D.T)
    for f in sorted((ROOT/'followup/records').glob('plain_*/input-*.npz')): new.append(np.load(f)['D'])
    with Pool(int(os.environ.get('PH_WORKERS', 2))) as pool:
        for name, Ds, axes in (('unmatched plain PC1-PC2', old, [0, 1]), ('matched plain PC1-PC2', new, [0, 1]), ('unmatched plain PC2-PC3', old, [1, 2])):
            r = np.array([x for x in pool.map(transfer, [(D, axes) for D in Ds], chunksize=4) if x])
            emit(name, 'bars', len(r), 'positive: ratio bound', (r[:, 0] > 0).sum(), 'residual bound', (r[:, 1] > 0).sum(), 'observed endpoint over projected peak', (r[:, 2] > 1e-6).sum())
    if '--check' in sys.argv:
        import re
        num = r'-?\d+(?:\.\d+)?'
        ref = (Path(__file__).with_suffix('.txt')).read_text().splitlines()
        assert len(ref) == len(LINES)
        for a, c in zip(ref, LINES):
            assert re.sub(num, '#', a).split() == re.sub(num, '#', c).split(), (a, c)
            for x, y in zip(re.findall(num, a), re.findall(num, c), strict=True):
                assert math.isclose(float(x), float(y), abs_tol=0.0101 if '.' in x else 0), (a, c)
        print('Weight drawdown bounds agree with the reference file.')
