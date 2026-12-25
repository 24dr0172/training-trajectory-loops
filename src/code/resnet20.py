"""CPU analysis of fixed-label CIFAR ResNet-20, with no training dependencies."""
from pathlib import Path

import numpy as np
from gudhi.flag_filtration.edge_collapse import reduce_graph
from gudhi._ripser_ext import _sparse
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.spatial.distance import squareform, pdist

from metrics import DATA, OUT, write
from resnet20_controls import compare, project

SEEDS = (19001, 19002, 19003)
RATES = (1, 2, 5, 10)
TOL = 1e-6
PLANES = {'PC1-PC2': (0, 1), 'PC2-PC3': (1, 2)}


def indices(rate):
    if rate not in RATES:
        raise ValueError(rate)
    return np.arange(10//rate - 1, 2000, 10//rate)


def pca(d, components=3):
    """Recover centred, unwhitened PCA scores using Euclidean distances alone."""
    m = -0.5 * np.square(d)
    a = m.mean(axis=0)
    gram = m - a[:, None] - a[None, :] + a.mean()
    eig, vec = eigh(gram, subset_by_index=(len(d)-4, len(d)-1))
    eig = eig[::-1]
    if eig[components-1] <= 0 or np.min(-np.diff(eig[:components+1])) <= eig[0]*1e-12:
        raise ValueError('Degenerate leading components require explicit review')
    return vec[:, ::-1][:, :components] * np.sqrt(eig[:components]), eig[:components]/np.trace(gram)


def best(d):
    """Maximum relative drawdown over all starting checkpoints. Break ties in chronological order."""
    result, i0, k0 = -1., -1, -1
    for i in range(len(d)-1):
        x = d[i, i+1:]
        a = np.maximum.accumulate(x)
        r = 1 - np.divide(x, a, out=np.full_like(x, 2.), where=a>0)
        idx = int(r.argmax())
        if r[idx] > result:
            result, i0, k0 = float(r[idx]), i, i+1+idx
    if i0 < 0:
        raise ValueError('No positive maximum distance')
    return result, i0, k0


def collapsed_h1(d):
    """Exact edge collapse for a flag filtration. For large samples use the upper bound on the death scale from Lemma 3."""
    # Lemma 3. Any bar must die by the largest peak followed by a
    # strict drop. In the absence of a drop the diagram is empty.
    if len(d)>=350:
        peak=np.maximum.accumulate(np.triu(d),axis=1)
        ceiling=peak[peak>d].max(initial=0.)
        if ceiling==0: return np.empty((0,2))
        i,j=np.where(np.triu(d<=np.nextafter(ceiling,np.inf),1))
        del peak
    else:
        i,j=np.triu_indices(len(d),1)
    g = reduce_graph(coo_matrix((d[i,j], (i,j)), shape=d.shape))
    assert g.data.dtype == np.float64
    bars = _sparse(g.row, g.col, g.data, len(d), 1, np.inf, 2)[1]
    if not np.isfinite(bars).all():
        raise ValueError('Infinite lifetime in a finite complete filtration')
    return bars[bars[:,1]>bars[:,0]]


def describe(d):
    intervals = collapsed_h1(d)
    positive = intervals[intervals[:, 0] > 0]
    b = death = 0.
    q = 1.
    if len(positive):
        b, death = positive[(positive[:, 1]/positive[:, 0]).argmax()]
        q = float(death/b)
    r, i, k = best(d)
    bound = 1 - 1/q
    assert bound <= r + 1e-8
    return dict(bars=len(intervals), birth=float(b), death=float(death), q=q,
                bound=bound, best=r, start=i, end=k)


def evaluate(original, projected):
    """Record whether the projected bound exceeds the maximum drawdown in weight space and whether only the projection has a bar."""
    gap = projected['bound'] - original['best']
    direct = projected['best'] - original['best']
    assert gap <= direct + 1e-8
    return dict(gap_pp=100*gap, flag=int(gap>TOL), direct_pp=100*direct,
                only_in_projection=int(projected['bars']>0 and original['bars']==0))


def controls():
    # Changing the reference checkpoint creates a different distance series.
    d_example = squareform(pdist(np.array([[0.], [4.], [10.], [4.]])))
    y = d_example[0, 1:]
    np.testing.assert_allclose(np.max(1 - y / np.maximum.accumulate(y)), 0.60)
    assert best(d_example) == (1.0, 1, 3)

    # Re-run both pre-specified examples in the same metric and scoring code as the weights.
    t = np.arange(8) * np.pi / 4
    x = np.column_stack([np.cos(t), np.sin(t), [1.7,0,0,0,0,0,0,-1.7]])
    matched = np.column_stack((project(x), np.zeros(8)))
    for label, pts, reference, target in [
            ('positive',x,[0,1,.252163374085,.157548673201],1),
            ('negative',matched,[1,1,.252163374085,.402025577236],0)]:
        d = squareform(pdist(pts))
        z,_ = pca(d,components=2)
        p = squareform(pdist(z[:, :2]))
        np.testing.assert_allclose(p, squareform(pdist(matched)), atol=1e-10)
        full, plot = describe(d), describe(p)
        decision = evaluate(full,plot)
        stats = [full['bars'],plot['bars'],plot['bound'],full['best']]
        np.testing.assert_allclose(stats, reference, atol=1e-9,rtol=0)
        np.testing.assert_allclose(stats, compare(pts)[:4], atol=1e-9,rtol=0)
        assert decision['flag']==decision['only_in_projection']==target
        yield dict(control=label, full_bars=full['bars'], projected_bars=plot['bars'],
                   projected_bound=plot['bound'], best_original=full['best'], **decision)


def measure(seed, folder):
    d = squareform(np.load(folder/'distances.npy', allow_pickle=False))
    assert d.shape==(2000,2000)
    assert np.all(np.isfinite(d)) and np.all(d[np.triu_indices(len(d),1)]>0)
    for rate in RATES:
        t = indices(rate)
        full = d[np.ix_(t,t)]
        original = describe(full)
        z,var = pca(full)
        for name,cols in PLANES.items():
            projected = describe(squareform(pdist(z[:,cols])))
            decision = evaluate(original, projected)
            other = {}
            for key, values in [('full',original), ('plot',projected)]:
                for field, value in values.items():
                    # Slot numbers are one-based positions in the 2,000-state record.
                    if field in ('start','end'):
                        value = int(t[value])+1
                    other[key+'_'+field] = value
            yield dict(seed=seed, per_epoch=rate, n=len(t), plane=name,
                       variance=float(var[list(cols)].sum()), **other, **decision)
        print(f'ResNet-20 seed {seed}, {rate} per epoch scored',flush=True)


def summarize(seed, rows):
    result = dict(seed=seed)
    for i,plane in enumerate(PLANES):
        sub = [x for x in rows if x['plane']==plane and int(x['seed'])==seed]
        assert tuple(int(r['per_epoch']) for r in sub)==RATES
        prefix = ('primary','secondary')[i]
        result[prefix+'_flag_count'] = sum(int(r['flag']) for r in sub)
        result[prefix+'_all_rates'] = int(result[prefix+'_flag_count']==len(RATES))
        result[prefix+'_dense_bars'] = int(sub[-1]['plot_bars'])
        result[prefix+'_dense_gap_pp'] = float(sub[-1]['gap_pp'])
    return result


def measure_seed(seed):
    return list(measure(seed, DATA/'resnet20'/str(seed)))


def resnet20(out):
    import os
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    write(out/'resnet20_controls.csv', list(controls()))
    results, summary = [], []
    workers = min(len(SEEDS), int(os.environ.get('PH_WORKERS', '3')))
    # Map returns rows in seed order even when completion times differ.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for s, seed_rows in zip(SEEDS, pool.map(measure_seed, SEEDS), strict=True):
            results.extend(seed_rows)
            summary.append(summarize(s,seed_rows))
    write(out/'resnet20.csv',results)
    write(out/'resnet20_seeds.csv',summary)
    print('Seeds passing the primary check:',sum(x['primary_all_rates'] for x in summary),'of 3')


if __name__ == '__main__':
    resnet20(OUT)
