"""Independent check of the every-second-state PCA refit in Section 5.3.

From the extracted research package run
    python -B comparisons/refit_pc23.py .
Add --csv results.csv to save per-epoch results.
"""
from pathlib import Path
import argparse
import csv
import os

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import gudhi
from scipy.spatial.distance import pdist, squareform

TOL = 1e-6
EPOCHS = [*range(55, 76), *range(91, 111)]


def scan(distances):
    """Use original updates 0, 2, ..., 98 and fit PCA to those 50 points."""
    if distances.shape != (99, 99) or not np.isfinite(distances).all():
        raise ValueError('Expected a finite distance matrix for 99 original states')
    D = distances[::2, ::2]
    H = np.eye(len(D)) - 1 / len(D)
    gram = -0.5 * H @ (D**2) @ H
    values, axes = np.linalg.eigh((gram + gram.T) / 2)
    scores = axes[:, -2:-4:-1] * np.sqrt(values[-2:-4:-1])
    P = squareform(pdist(scores))
    tree = gudhi.RipsComplex(distance_matrix=P).create_simplex_tree(max_dimension=2)
    tree.compute_persistence(homology_coeff_field=2)
    bars = [(b, d) for b, d in tree.persistence_intervals_in_dimension(1)
            if d - b > 1e-9 and 1 - b / d > TOL]
    peak = np.maximum.accumulate(np.triu(D), axis=1)
    anywhere = np.any(np.triu(D < (1 - TOL) * peak, 2))
    if not bars:
        return int(anywhere), 0, 0, 0, 0
    b, d = min(bars, key=lambda z: (z[0]/z[1], z[0]))
    count = measured = certified = 0
    for i in range(len(D)-2):
        for k in range(i+2, len(D)):
            if P[i, k] > b:
                continue
            marked = np.flatnonzero(P[i, i+1:k] >= d) + i + 1
            if not len(marked):
                continue
            count += 1
            observed = D[i, k] < (1 - TOL) * min(D[i, marked])
            passed = D[i, k] < (1 - TOL) * min(P[i, marked])
            if passed and not observed:
                raise ValueError('The endpoint condition must imply the measured return')
            measured += int(observed)
            certified += int(passed)
    if count == 0 or measured < certified:
        raise ValueError('Inconsistent qualifying or certified count')
    return int(anywhere), 1, count, measured, certified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    rows = []
    for seed in range(221401, 221406):
        for epoch in EPOCHS:
            folder = args.package / 'followup' / 'records' / f'plain_{seed}'
            with np.load(folder / f'input-{epoch}.npz', allow_pickle=False) as data:
                result = scan(data['D'])
            rows.append((seed, epoch, *result))
    header = ['seed', 'epoch', 'any_weight_return', 'loop', 'qualifying_segments',
              'measured_segments', 'endpoint_certified_segments']
    reference = Path(__file__).with_suffix('.csv')
    with reference.open(newline='') as f:
        reader = csv.reader(f)
        if next(reader) != header:
            raise SystemExit('Unexpected reference columns for the PC2-PC3 refit.')
        for actual, saved in zip(rows, reader, strict=True):
            if actual != tuple(map(int, saved)):
                raise SystemExit(f'PC2-PC3 refit differs at seed {actual[0]}, epoch {actual[1]}.')
    if args.csv:
        if args.csv.resolve() == reference.resolve():
            raise SystemExit('Choose an output file separate from the reference CSV.')
        args.csv.parent.mkdir(exist_ok=True, parents=True)
        with args.csv.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
    print('Matched plain SGD at 0.01, PC2-PC3 refitted to every second state.')
    print('Seed, epochs, any return, loop, measured on a qualifying segment, endpoint certified')
    for key in [*range(221401,221406), 'All']:
        part = [r for r in rows if key == 'All' or r[0] == key]
        stats = [sum(r[i] > 0 for r in part) for i in (2,3,5,6)]
        print(key, len(part), *stats)
    if len(rows) != 205 or stats != [205, 205, 62, 0]:
        raise SystemExit('Disagreement with Section 5.3 or Table C.2.')


if __name__ == '__main__':
    main()
