"""Exploratory checks for the five plain-SGD runs in cohort 1. Checkpoint indices start at 1."""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.distance import pdist, squareform

from metrics import DATA, OUT, write
from resnet20 import best, collapsed_h1, pca
from supervised import COHORT1, RATES, leading, validate_log
from check_intervals import intervals


def strongest(d):
    bars = collapsed_h1(d)
    b, death, bound = leading(bars)
    return bars, b, death, bound


def scan(d, peak, draw, mask, prefix):
    i, k = np.unravel_index(np.where(mask, draw, -np.inf).argmax(), d.shape)
    j = i + d[i, i:k+1].argmax()
    assert i < k and peak[i, k] > 0 and d[i, j] == peak[i, k]
    result = dict(start=i+1, peak=j+1, end=k+1, R_pct=100*draw[i, k],
                  peak_pct_diameter=100*d[i, j]/d.max(),
                  peak_distance=d[i, j], final_distance=d[i, k])
    return {prefix + key: value for key, value in result.items()}


def weights(seed, d, log):
    bars, b, death, bound = strongest(d)
    step = np.diagonal(d, 1).max()
    diameter = d.max()
    peak, draw = intervals(d)
    info = dict(seed=seed, count=len(bars), B_pct=100*bound, birth=b, death=death,
                largest_step=step, diameter=diameter, lead_death_pct=100*death/diameter,
                max_death_pct=100*bars[:, 1].max()/diameter,
                deaths_at_least_one_pct=int((bars[:, 1] >= .01*diameter).sum()),
                deaths_above_step=int((bars[:, 1] > step).sum()))
    # One row per qualifying segment for the maximally persistent bar.
    def update(i):
        epoch, slot = divmod(int(i), 10)
        return epoch*log['n'] + log['steps'][slot]

    pairs = []
    for i, k in np.argwhere(np.triu((d <= b) & (peak >= death), 1)):
        j = i + d[i, i:k+1].argmax()
        assert i < j < k and draw[i, k] >= bound-1.e-12
        pairs.append(dict(seed=seed, start=i+1, peak=j+1, end=k+1,
                          updates=update(k)-update(i), R_pct=100*draw[i, k],
                          peak_pct_diameter=100*d[i, j]/diameter,
                          peak_distance=d[i, j], final_distance=d[i, k]))
    times = [r['updates'] for r in pairs]
    info.update(pairs=len(pairs), min_updates=min(times), max_updates=max(times))
    for label, mask in [('free_', peak > 0), ('onepct_', peak >= .01*diameter),
                        ('death_', peak >= death), ('three_', np.eye(len(d), k=2, dtype=bool))]:
        info.update(scan(d, peak, draw, mask, label))
    return info, pairs


def sampling(seed, d, info):
    for rate in RATES:
        period = 10//rate
        for slot in range(1, period+1):
            ix = np.arange(slot-1, len(d), period)
            assert len(ix) == 200*rate
            for mode in ['offsets', 'common_endpoints']:
                if mode == 'common_endpoints':
                    if rate == 1 or slot != period:
                        continue
                    ix = ix[ix >= 9]
                    assert (ix[0], ix[-1]) == (9, 1999)
                if len(ix) == len(d):
                    count, pct = info['count'], info['B_pct']
                else:
                    bars, _, _, bound = strongest(d[np.ix_(ix, ix)])
                    count, pct = len(bars), 100*bound
                yield dict(seed=seed, mode=mode, rate=rate, slot=slot, start=ix[0]+1,
                           end=ix[-1]+1, count=len(ix), bars=count, B_pct=pct)


def projections(seed, full):
    for rate in (1, 10):
        idx = np.arange(10//rate, len(full)+1, 10//rate)
        d = full[np.ix_(idx-1, idx-1)]
        scores, variance = pca(d)
        _, weight = intervals(d)
        for plane, cols in [('PC12', [0, 1]), ('PC23', [1, 2])]:
            a = squareform(pdist(scores[:, cols]))
            bars, b, death, bound = strongest(a)
            peak, draw = intervals(a)
            direct, u, v = best(a)
            assert 0 <= bound <= direct+1e-12 and abs(draw.max()-direct) < 1.e-12
            row = dict(seed=seed, rate=rate, plane=plane,
                       variance_pct=100*variance[cols].sum(), bars=len(bars),
                       B_pct=100*bound, R_pct=100*direct, full_R_pct=100*weight.max(),
                       G_pp=100*(bound-weight.max()), H_pp=100*(direct-weight.max()),
                       lead_birth=b, lead_death=death, eligible=0, full_on_eligible_max_pct='',
                       best_eligible_start='', best_eligible_end='',
                       direct_start='', direct_peak='', direct_end='', full_on_direct_pct='')
            if len(bars):
                i, k = np.where(np.triu((a <= b) & (peak >= death), 1))
                assert len(i) and draw[i, k].min() >= bound-1.e-12
                j = weight[i, k].argmax()
                row.update(eligible=len(i), full_on_eligible_max_pct=100*weight[i[j], k[j]],
                           best_eligible_start=idx[i[j]], best_eligible_end=idx[k[j]])
            # Leave dates blank for a zero maximum, which does not identify a return.
            if direct > 0:
                row.update(direct_start=idx[u], direct_peak=idx[u+a[u, u:v+1].argmax()],
                           direct_end=idx[v], full_on_direct_pct=100*weight[u, v])
            yield row


def analyse(name):
    log = validate_log(name)
    seed = log['seed']
    d = squareform(np.load(DATA/'dense'/(name+'.npy')))[1:, 1:]
    assert d.shape == (2000, 2000)
    info, pairs = weights(seed, d, log)
    grids = list(sampling(seed, d, info))
    print(seed, 'weight intervals and offsets computed', flush=True)
    planes = list(projections(seed, d))
    print(seed, 'both planes computed', flush=True)
    return [info], pairs, grids, planes


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    workers = min(len(COHORT1), int(os.environ.get('PH_WORKERS', '3')))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(analyse, COHORT1))
    for j, name in enumerate(('cnn_scales', 'cnn_pairs', 'cnn_grids', 'cnn_planes')):
        write(OUT/(name+'.csv'), [r for run in results for r in run[j]])
