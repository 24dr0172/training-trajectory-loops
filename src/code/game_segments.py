"""Separate the strongest joint bar's endpoint tests from the optimal ratio."""
import numpy as np
from metrics import dist, rows, write, OUT


def segments(path, row):
    d = dist(path)
    peak = np.maximum.accumulate(np.triu(d), axis=1)
    b, death = float(row['birth']), float(row['death'])
    assert death > b >= 0
    eligible = np.triu((d <= b) & (peak >= death), 1)
    i,k = np.argwhere(eligible)[0]
    a,c = int(row['start']),int(row['end'])
    score = 1-d[i,k]/peak[i,k]
    assert float(row['bound'])-1e-12 <= score <= float(row['direct'])+1e-12
    return dict(run=row['run'],eligible=int(eligible.sum()),first_start=i,first_end=k,
                maximum=peak[i,k],final=d[i,k],drawdown=score,
                direct_pair_eligible=int(eligible[a,c]))


if __name__ == '__main__':
    folder = OUT/'minmax'
    with np.load(folder/'checkpoints.npz') as paths:
        write(folder/'segments.csv', (segments(paths[r['run']],r) for r in rows(folder/'results.csv')))
