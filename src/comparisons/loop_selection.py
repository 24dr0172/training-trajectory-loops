"""Exploratory loop selection check in Appendix D.1.

From the extracted package, run
    python -B comparisons/loop_selection.py . --csv work/comparisons/loop_selection.csv

The CSV has one row per retained PC2–PC3 loop. Rank 1 is the strongest.
The analysis uses saved distances only. Reference rows are read after computation.
"""
import argparse
import csv
import math
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import gudhi
import numpy as np
from scipy.spatial.distance import pdist, squareform

TOL = 1e-6
SEEDS = range(221401, 221406)
EPOCHS = [*range(55, 76), *range(91, 111)]
PLAIN, CONTROL = "plain 0.01", "plain 0.10"
HEADER = ["group", "seed", "epoch", "rank", "birth", "death",
          "qualifying_segments", "measured_segments", "endpoint_segments"]
REFERENCE = Path(__file__).with_suffix(".csv")


def records(root):
    for seed in SEEDS:
        with np.load(root / f"step_size/records/{seed}/windows.npz", allow_pickle=False) as data:
            if data["epochs"].tolist() != EPOCHS:
                raise ValueError(f"Unexpected control epochs for seed {seed}")
            for epoch, values in zip(EPOCHS, data["distances"], strict=True):
                yield CONTROL, seed, epoch, squareform(values)
        for epoch in EPOCHS:
            path = root / f"followup/records/plain_{seed}/input-{epoch}.npz"
            with np.load(path, allow_pickle=False) as data:
                yield PLAIN, seed, epoch, data["D"]


def scan(D):
    """Fit unwhitened PC2–PC3 once per epoch. Each bar sets its own Q and J."""
    if D.shape != (99, 99) or not np.isfinite(D).all():
        raise ValueError("Expected distances between 99 states")
    H = np.eye(len(D)) - 1 / len(D)
    gram = -0.5 * H @ (D**2) @ H
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    scores = vectors[:, -2:-4:-1] * np.sqrt(values[-2:-4:-1])
    P = squareform(pdist(scores))
    tree = gudhi.RipsComplex(distance_matrix=P).create_simplex_tree(max_dimension=1)
    tree.collapse_edges()
    tree.expansion(2)
    tree.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    bars = [(b, d) for b, d in tree.persistence_intervals_in_dimension(1)
            if d - b > 1e-9 and 1 - b / d > TOL]
    bars.sort(key=lambda bar: (bar[0] / bar[1], bar[0]))
    peak = np.maximum.accumulate(np.triu(P), axis=1)
    j = np.arange(len(P))
    for rank, (b, d) in enumerate(bars, 1):
        i, k = np.where(np.triu((P <= b) & (peak >= d), 2))
        marked = (i[:, None] < j) & (j < k[:, None]) & (P[i] >= d)
        if not len(i) or not marked.any(axis=1).all():
            raise ValueError("A retained bar must have a qualifying segment with marked checkpoints")
        # The measured return uses weight distances. The endpoint condition uses plotted ones.
        nearest_weight = np.where(marked, D[i], np.inf).min(axis=1)
        nearest_plot = np.where(marked, P[i], np.inf).min(axis=1)
        measured = 1 - D[i, k] / nearest_weight > TOL
        certified = 1 - D[i, k] / nearest_plot > TOL
        if (certified & ~measured).any():
            raise ValueError("Endpoint certification without a measured return")
        yield rank, b, d, len(i), int(measured.sum()), int(certified.sum())


def verify_rows(rows):
    with REFERENCE.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("Unexpected loop selection CSV header")
        for row, saved in zip(rows, reader, strict=True):
            for field, actual, expected in zip(HEADER, row, saved, strict=True):
                if field in ("birth", "death"):
                    if math.isclose(actual, float(expected), rel_tol=1e-8, abs_tol=1e-12):
                        continue
                elif str(actual) == expected:
                    continue
                raise ValueError(f"{field} differs for {row[:4]}: {actual} vs {expected}")


def report(rows):
    print("Appendix D.1, PC2–PC3. Count each seed and epoch once per criterion.")
    print("Group | Retained loops | Epochs | Strongest measured | Any measured | Strongest endpoint | Any endpoint")
    for group, expected in ((PLAIN, (2072, 205, 73, 201, 67, 67)), (CONTROL, (253, 205, 0, 1, 0, 0))):
        subset = [r for r in rows if r[0] == group]
        epochs = {(r[1], r[2]) for r in subset if r[3] == 1}
        if epochs != {(s, e) for s in SEEDS for e in EPOCHS}:
            raise ValueError(f"Missing strongest loop in {group}")

        def positive(column, strongest):
            return {(r[1], r[2]) for r in subset if (not strongest or r[3] == 1) and r[column] > 0}

        measured, any_measured = positive(-2, True), positive(-2, False)
        certified, any_certified = positive(-1, True), positive(-1, False)
        result = (len(subset), len(epochs), len(measured), len(any_measured),
                  len(certified), len(any_certified))
        print(group, *result, sep=" | ")
        if result != expected or certified != any_certified:
            raise ValueError(f"Appendix D.1 mismatch for {group}")
    print("The endpoint condition certified exactly the same seed–epoch pairs under both rules.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="extracted trajectory_returns directory")
    parser.add_argument("--csv", type=Path, help="optional output file, one row per retained loop")
    args = parser.parse_args()
    if args.csv and args.csv.resolve() == REFERENCE.resolve():
        parser.error("Choose a separate output file to preserve the reference CSV")
    rows = [(group, seed, epoch, *result)
            for group, seed, epoch, D in records(args.package) for result in scan(D)]
    verify_rows(rows)
    report(rows)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
