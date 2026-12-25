"""Step 3. Primary outcome for the five-seed SGD replication (and the archived seed as a check).

Run from rebuild/dense after train_seeds.py has finished:
    python PATH/seed_outcome.py out/smallcnn_cifar10__sgd out/smallcnn_cifar10__sgd__seed17130{1,2,3,4,5}

Primary outcome, fixed before training: for each new SGD seed, B(10) - B(1) in the full weights, where
B(k) is the strongest bound 1 - birth/death over the degree-one Vietoris-Rips bars of the k-saves-per-epoch
grid (grids include the epoch ends and leave out initialisation; an empty diagram counts as 0).
Report every seed and the median difference. B(2), B(5), R* and bar counts are secondary.
The first folder (the archived seed 171202) should give B = 0, 0, 2.59, 15.91: that checks the pipeline.
Writes out/seed_outcomes.csv.
"""
import sys, csv, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
try:
    from geometry import distance          # same high-precision distances as the archive
except ImportError:
    distance = None
try:
    from gudhi._ripser_ext import _full    # same engine as analysis.py
    def bars(d):
        dg = _full(np.ascontiguousarray(d, dtype='d'), 1, float('inf'), 2)[1]
        return dg[dg[:, 1] > dg[:, 0]]
except ImportError:
    from ripser import ripser
    def bars(d):
        dg = ripser(d, distance_matrix=True, maxdim=1)['dgms'][1]
        return dg[dg[:, 1] > dg[:, 0]]

GRIDS = {1: [10], 2: [5, 10], 5: [2, 4, 6, 8, 10], 10: list(range(1, 11))}   # positions within each epoch

def weight_distances(folder):
    f = folder / 'weight_distances.npy'
    if f.exists(): return np.load(f)
    W = np.load(folder / 'weights.npy', mmap_mode='r')
    if distance is not None:
        D = distance(W)
    else:
        n = len(W); G = np.zeros((n, n))
        for c in range(0, W.shape[1], 8192):
            X = np.asarray(W[:, c:c+8192], dtype=np.float64); X -= X.mean(0); G += X @ X.T
        sq = np.diag(G); D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * G, 0)); np.fill_diagonal(D, 0)
    np.save(f, D)
    return D

def rstar(D):
    best = 0.0
    for i in range(len(D) - 1):
        a = np.maximum.accumulate(D[i, i+1:])
        ok = a > 0
        if ok.any(): best = max(best, float((1 - D[i, i+1:][ok] / a[ok]).max()))
    return best

rows = []
for arg in sys.argv[1:]:
    folder = Path(arg)
    D = weight_distances(folder)[1:, 1:]               # saves 1..2000
    row = dict(run=folder.name)
    for k, pos in GRIDS.items():
        idx = np.array([e * 10 + p - 1 for e in range(200) for p in pos])
        d = D[np.ix_(idx, idx)]
        dg = bars(d)
        B = float((1 - dg[:, 0] / dg[:, 1]).max()) if len(dg) else 0.0
        row[f'B{k}_pct'] = 100 * B; row[f'bars{k}'] = len(dg); row[f'Rstar{k}_pct'] = 100 * rstar(d)
        if k == 10 and len(dg):
            j = np.argmax(1 - dg[:, 0] / dg[:, 1])
            row['lead_birth10'], row['lead_death10'] = float(dg[j, 0]), float(dg[j, 1])
            row['lead_death_share_of_diameter_pct'] = 100 * float(dg[j, 1]) / D.max()
    row['primary_B10_minus_B1'] = row['B10_pct'] - row['B1_pct']
    rows.append(row)
    print(f"{row['run']}: B1 {row['B1_pct']:.2f}  B2 {row['B2_pct']:.2f}  B5 {row['B5_pct']:.2f}  B10 {row['B10_pct']:.2f}"
          f"  | bars at 10: {row['bars10']} | R* at 10: {row['Rstar10_pct']:.2f} | B10-B1: {row['primary_B10_minus_B1']:.2f}", flush=True)
new = [r['primary_B10_minus_B1'] for r in rows if '__seed1713' in r['run']]
if new:
    print(f'\nNew seeds: {len(new)}; median B(10) - B(1) = {np.median(new):.2f} percentage points; '
          f'seeds with any bar at 10 saves: {sum(r["bars10"] > 0 for r in rows if "__seed1713" in r["run"])} of {len(new)}')
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'run', k))
out = Path(sys.argv[1]).parent / 'seed_outcomes.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
print('Wrote', out)
