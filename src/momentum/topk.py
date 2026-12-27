"""Exploratory comparison of segment rankings. Use equally many segments and the same bound."""
from windows import EPS, OUT, bars, data, project, scan, write
from report import line, tex
from statistics import mean, median
import numpy as np


def compare_window(d):
    p = project(d)
    diagram = bars(p)
    if not len(diagram):
        return None
    b, death = max(diagram, key=lambda z: (1 - z[0] / z[1], -z[0]))
    bound = 1 - b / death
    peak, projected = scan(p)
    q = np.triu((p <= b) & (peak >= death), 1)
    k = int(q.sum())
    # Row-major enumeration breaks equal drawdowns by start, then end.
    eligible = np.flatnonzero(np.triu(peak > 0, 1))
    ranked = eligible[np.argsort(-projected.flat[eligible], kind='stable')]
    top = ranked[:k]
    assert 0 < k <= len(eligible)
    assert min(projected[q].min(), projected.flat[top].min()) >= bound - 1e-10

    # Select both sets before inspecting weight drawdowns. Overlap is allowed.
    _, weights = scan(d)
    mq = float(weights[q].max())
    mt = float(weights.flat[top].max())
    delta = mq - mt
    return dict(k=k, overlap=int(q.flat[top].sum()), bound=bound,
                weight_Q=mq, weight_top=mt, delta=delta,
                larger='Q' if delta > EPS else 'top' if delta < -EPS else 'tie',
                met_Q=int(bound - mq <= EPS), met_top=int(bound - mt <= EPS),
                missed_global=int(bound - mq > EPS and
                                  max(bound, projected.max()) - weights.max() <= EPS))


def summary(label, rows):
    counts = [sum(r['larger'] == result for r in rows) for result in ('Q', 'top', 'tie')]
    q = sum(r['met_Q'] for r in rows)
    top = sum(r['met_top'] for r in rows)
    both = sum(r['met_Q'] and r['met_top'] for r in rows)
    assert sum(counts) == len(rows)
    return line([label, len(rows), *counts, q, top, q - both, top - both])


def run():
    rows, panels = [], []
    for group, label in [('original', 'Plain 1'), ('plain', 'Plain 2')]:
        cohort = []
        for _, seed, epoch, d in data(group):
            result = compare_window(d)
            if result is not None:
                cohort.append(dict(group=group, seed=seed, epoch=epoch, **result))
        rows.extend(cohort)
        panels.append(summary(label, cohort))
    assert len(rows) == len({(r['seed'], r['epoch']) for r in rows})
    panels.append(summary('Combined', rows))
    write(OUT / 'topk.csv', rows)
    tex('topk', panels)
    print('Exploratory comparison in windows with a PC1-PC2 bar')
    print('Cohort / windows / larger maximum in weight space (Q, top-k, tie) / at least one segment reached the bound (Q, top-k, Q only, top-k only)')
    print(''.join(panels), end='')
    sizes = [r['k'] for r in rows]
    print('k (min, median, max):', min(sizes), median(sizes), max(sizes))
    print('Mean difference Q minus top-k (pp):', round(100 * mean(r['delta'] for r in rows), 4))
    missed = [r for r in rows if r['missed_global']]
    print('Top-k met the bound on', sum(r['met_top'] for r in missed),
          'of', len(missed), 'shortfalls missed when comparing maxima.')
    for r in missed:
        print(r['seed'], r['epoch'], 'k', r['k'], 'bound, Q, top-k (%)',
              *(round(100 * r[key], 2) for key in ('bound', 'weight_Q', 'weight_top')))
    for seed in sorted({r['seed'] for r in rows}):
        values = [r['delta'] for r in rows if r['seed'] == seed]
        print('Seed', seed, 'windows', len(values), 'mean difference (pp)', round(100 * mean(values), 4))


if __name__ == '__main__':
    run()
