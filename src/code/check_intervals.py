"""One retrospective comparison on the same 200 epoch ends in every representation."""
import numpy as np
from scipy.spatial.distance import squareform
from ripser import ripser
from metrics import (DATA, OUT, anchored, bars, dist,
                     gram, rows, write)


def cohort():
    for file in sorted((DATA / "cohort").glob("*__stepgram.npy")):
        matrix = np.load(file, allow_pickle=False)
        assert matrix.shape == (199, 199) and np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix, matrix.T, rtol=1e-9, atol=1e-12)
        yield file.name.split("__stepgram")[0], anchored(matrix)
    for file in sorted((DATA / "resnet20").glob("*/distances.npy")):
        yield file.parent.name, squareform(np.load(file))[9::10, 9::10]


EPS = 1e-6  # fractional units, not percentage points
def transforms(d):
    values, vectors = np.linalg.eigh(gram(d))
    assert np.all(-np.diff(values[::-1][:4]) > 1e-12 * values[-1])
    scores = vectors[:, ::-1][:, :3] * np.sqrt(values[::-1][:3])
    yield "PC12", dist(scores[:, :2])
    yield "PC23", dist(scores[:, 1:3])


def intervals(d):
    peak = np.maximum.accumulate(np.triu(d), axis=1)
    # Undefined or unordered intervals cannot win.
    score = np.full_like(d, -np.inf)
    ok = np.triu(peak > 0, 1)
    score[ok] = 1 - d[ok] / peak[ok]
    assert np.any(ok)
    return peak, score


def measure(view, original_scores):
    m = view / view.max()
    peak, rec = intervals(m)
    i, k = np.unravel_index(rec.argmax(), rec.shape)
    assert np.isfinite(original_scores[i, k])
    bds = [(b, d) for b, d in bars(m) if d > b > 0]
    b, d = max(bds, key=lambda p: (1 - p[0]/p[1], -p[0]), default=(0., 0.))
    bound = 1 - b/d if d else 0.
    # Independent single-precision check. Tiny bars can differ between backends.
    other = ripser(m, distance_matrix=True, maxdim=1, coeff=2)['dgms'][1]
    b2 = max((1 - float(x)/float(y) for x, y in other if y > x > 0), default=0.)
    assert abs(b2 - bound) < EPS
    best = rec[i, k]
    assert bound <= best + 1e-10
    full = original_scores.max()
    row = dict(B=bound, best_view=best, start_epoch=i+1, end_epoch=k+1,
               full_on_view_best=original_scores[i,k], gap_pp=100*(bound-full),
               direct_pp=100*(best-full), gap=int(bound-full > EPS),
               direct=int(best-full > EPS), nontrivial=int(bound > EPS),
               birth_over_diameter=b, death_over_diameter=d, eligible='', full_best_eligible='')
    assert row['direct'] >= row['gap']
    if bound > EPS:
        # These inequalities bound the relative drawdown in the view. They do not match classes.
        mask = np.triu((m <= b) & (peak >= d), 1)
        assert mask.any() and rec[mask].min() >= bound - 1e-10
        assert np.isfinite(original_scores[mask]).all()
        row.update(eligible=int(mask.sum()), full_best_eligible=original_scores[mask].max())
    return row


def audit():
    # Check the one-per-epoch projections against the independent multi-rate calculation.
    resnet = {(x['seed'],x['plane'].replace('-PC','')): x
              for x in rows(OUT/'resnet20.csv') if x['per_epoch']=='1'}
    for name, d in cohort():
        assert d.shape == (200,200) and np.all(d[np.triu_indices(200,1)] > 0)
        _, rec = intervals(d)
        assert not len(bars(d))
        for method, view in transforms(d):
            record = dict(name=name, cohort='resnet20' if name.isnumeric() else 'exploratory',
                          method=method, status='ok',
                          best_full=rec.max())
            if view is not None:
                result = measure(view, rec)
                if name.isnumeric():
                    source = resnet[name,method]
                    np.testing.assert_allclose(
                        [result['B'], result['best_view'], rec.max()],
                        [float(source[k]) for k in ('plot_bound', 'plot_best', 'full_best')],
                        atol=EPS, rtol=0)
                record.update(result)
            yield record


def summarize(records):
    assert len(records)==90 and len(set(r['name'] for r in records))==45
    for sample in ('all','exploratory','resnet20'):
        for method in ('PC12','PC23'):
            subset = [r for r in records if r['method']==method and
                      (sample=='all' or r['cohort']==sample)]
            valid = [r for r in subset if r['status']=='ok']
            leading = [r for r in valid if r['nontrivial']]
            yield dict(sample=sample,method=method,total=len(subset),valid=len(valid),
                       B_above_tolerance=len(leading),gap=sum(r['gap'] for r in valid),
                       direct=sum(r['direct'] for r in valid),
                       below_on_every_eligible=sum(r['B']-r['full_best_eligible']>EPS for r in leading),
                       below_on_view_best=sum(r['B']-r['full_on_view_best']>EPS for r in leading))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    records = list(audit())
    write(OUT/'intervals.csv',records)
    write(OUT/'summary.csv',summarize(records))
