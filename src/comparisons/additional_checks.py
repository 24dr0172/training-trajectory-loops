"""Check the exploratory comparisons from saved weight distances for Sections 5.5 and 5.6.

    python -B comparisons/additional_checks.py . --output work/paper

Use the release environment. The script reads no precomputed outcomes.
"""
import argparse
import csv
from collections import defaultdict
from itertools import permutations
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("package", type=Path, help="extracted trajectory_returns folder")
parser.add_argument("--output", type=Path, help="optional folder for the two per-epoch CSVs and table rows")
args = parser.parse_args()
package = args.package.resolve()
if not (package / "comparisons/cycle_checks.py").is_file():
    parser.error("Expected an extracted trajectory_returns directory.")
if not __debug__:
    parser.error("Run without -O so numerical assertions are enabled.")
sys.path.insert(0, str(package / "comparisons"))
import cycle_checks as c

groups = (c.PLAIN, c.CONTROL, "momentum")
assert c.TOL == 1e-6
spans, selections, paired, bounds = (defaultdict(list) for _ in range(4))


def compare_times(group, arms, P):
    """One plot supplies the segment ends and all intervening marked times."""
    b, d = c.strongest(P)
    A = c.peaks(P)
    i, k = np.where(np.triu((P <= b) & (A >= d), 1))
    t = np.arange(len(P))
    J = (i[:, None] < t) & (t < k[:, None]) & (P[i] >= d)
    marks = J.sum(axis=1)
    assert len(i) and marks.min() >= 1
    duration = k - i
    spans[group].extend(zip(duration, marks))

    def nearest(M):
        return np.where(J, M[i], np.inf).min(axis=1)

    # The three distance matrices use the same seed, epoch and update indices.
    hits = {g: 1 - W[i, k] / nearest(W) > c.TOL for g, W in arms.items()}
    for minimum in (1, 2):
        keep = marks >= minimum
        assert keep.any()
        paired[group, minimum].append([int(hits[g][keep].sum()) for g in groups])

    D = arms[group]
    if group == c.CONTROL:
        assert np.all(D[i, k] > np.where(J, D[i], 0).max(axis=1))
    if group != c.PLAIN:
        return

    measured = hits[group]
    certified = 1 - D[i, k] / nearest(P) > c.TOL
    assert not (certified & ~measured).any()
    spans["measured"].extend(zip(duration[measured], marks[measured]))
    spans["certified"].extend(zip(duration[certified], marks[certified]))

    # Restrict endpoints only. Even for a cycle edge, keep the entire set J.
    V = c.select_cycle(P, b)
    _, labels = connected_components(P <= b, directed=False)
    inside = labels == labels[V[0]]
    edges = np.zeros_like(P, dtype=bool)
    edges[V, np.roll(V, 1)] = True
    drawdown = 1 - P[i, k] / A[i, k]
    largest = drawdown == drawdown.max()
    assert largest.sum() == 1
    masks = {"all": marks >= 1, "birth component": inside[i] & inside[k],
             "selected cycle": edges[i, k] | edges[k, i], "largest drawdown": largest,
             "multiple": marks >= 2, "61-67 updates": (duration >= 61) & (duration <= 67)}
    for label, keep in masks.items():
        selections[label].append((keep.sum(), measured[keep].sum(), certified[keep].sum()))


def maximum_drop(X, order):
    W = X[np.ix_(order, order)]
    peaks = c.peaks(W)
    ratio = np.divide(W, peaks, out=np.ones_like(W), where=peaks > 0)
    return 1 - ratio.min()


def compare_bounds(group, key, D, P):
    """Both guarantees concern the same cycle vertices at 95% explained variance."""
    b, d = c.strongest(P)
    V = c.select_cycle(P, b)
    gamma, queries = c.cycle_bound(P, d, V, lambda i, j: D[i, j])
    c.check_cycle(P, D, b, d, V, gamma)
    X = D[np.ix_(V, V)]
    pairs = len(V) * (len(V) - 1) // 2
    bar = c.strongest(X)
    direct = 0.0 if bar is None else 1 - bar[0] / bar[1]
    bounds[group].append((gamma - direct, key))
    assert gamma <= c.TOL or direct > c.TOL
    if gamma - direct > c.TOL:
        assert queries < pairs
    if group == c.PLAIN and key == (221404, 69):
        assert (len(V), queries, pairs) == (8, 17, 28)
        worst = min(maximum_drop(X, order) for order in permutations(range(8)))
        percentages = tuple(round(float(100*x), 2) for x in (gamma, direct, worst))
        assert percentages == (20.59, 15.96, 25.79)
        print("Seed 221404, epoch 69. Cycle, weight diagram, minimum over 40,320 orders (%)",
              percentages, "pairs", queries, pairs)


records = defaultdict(dict)
for group, seed, epoch, D, _ in c.jobs(package):
    records[seed, epoch][group] = D
assert len(records) == 410
matched_keys = []
for key, arms in sorted(records.items()):
    if c.PLAIN in arms:
        matched_keys.append(key)
    assert set(arms) in ({c.INITIAL}, set(groups))
    for group, D in arms.items():
        scores = c.projections(D)
        if group != c.INITIAL:
            compare_times(group, arms, squareform(pdist(scores["23"])))
        if group != "momentum":
            compare_bounds(group, key, D, squareform(pdist(scores["95"])))

print("Segments, min and max span, min and max marked checkpoints")
for label, expected in [(c.PLAIN, (19148, 2, 98, 1, 94)), (c.CONTROL, (1267, 61, 67, 31, 42)),
                        ("momentum", (761, 62, 67, 32, 42)), ("measured", (3219, 2, 19, 1, 6)),
                        ("certified", (678, 2, 6, 1, 3))]:
    lengths, counts = zip(*spans[label])
    actual = (len(lengths), min(lengths), max(lengths), min(counts), max(counts))
    assert actual == expected
    print(label, *actual)

print("Reference, minimum marked checkpoints. Measured epochs then segments in order", groups)
for (group, minimum), rows in sorted(paired.items()):
    assert len(rows) == 205
    actual = (*np.count_nonzero(rows, axis=0), *np.sum(rows, axis=0))
    expected = (73, 64, 0, 3219, 327, 0) if minimum == 1 else (69, 0, 0, 975, 0, 0)
    assert actual == (expected if group == c.PLAIN else (0,)*6)
    print(group, minimum, *actual)

print("Eligible, measured and certified epochs, then segments in the same order")
for label, expected in [("all", (205, 73, 67, 19148, 3219, 678)),
                        ("birth component", (205, 72, 62, 17789, 2774, 502)),
                        ("selected cycle", (205, 60, 19, 800, 153, 31)),
                        ("largest drawdown", (205, 7, 4, 205, 7, 4)),
                        ("multiple", (205, 69, 33, 15651, 975, 80)),
                        ("61-67 updates", (202, 0, 0, 3283, 0, 0))]:
    rows = selections[label]
    actual = (*np.count_nonzero(rows, axis=0), *np.sum(rows, axis=0))
    assert actual == expected
    print(label, *actual)

print("Cycle stronger, tie, weight diagram stronger")
for group, expected in [(c.PLAIN, (33, 77, 95)), (c.CONTROL, (1, 170, 34)), (c.INITIAL, (57, 65, 83))]:
    delta = np.array([difference for difference, key in bounds[group]])
    actual = ((delta > c.TOL).sum(), (abs(delta) <= c.TOL).sum(), (delta < -c.TOL).sum())
    assert actual == expected
    print(group, *actual)
assert max(bounds[c.PLAIN])[1] == (221404, 69)


def write_outputs(out):
    """Export the calculations above. Counts in the CSVs are numbers of segments."""
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    assert len(matched_keys) == len(set(matched_keys)) == 205
    references = [
        (c.PLAIN, 1, r"Plain SGD, rate \(0.01\)"),
        (c.PLAIN, 2, r"Plain SGD, rate \(0.01\)"),
        (c.CONTROL, 1, r"Plain SGD, rate \(0.10\)"),
        ("momentum", 1, "SGD with momentum"),
    ]
    rules = [
        ("all", r"All of \(Q\)"),
        ("birth component", r"Both ends in the birth edge's connected component at \(b\)"),
        ("selected cycle", "Edges of the chosen cycle"),
        ("largest drawdown", r"Largest plotted drawdown in \(Q\) per epoch"),
    ]

    def line(*cells):
        return " & ".join(str(x) for x in cells) + r"\\" + "\n"

    with (out / "fixed_times.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "epoch", "reference", "min_marked",
                         "plain_001", "plain_010", "momentum"])
        for (group, minimum), rows in sorted(paired.items()):
            for (seed, epoch), row in zip(matched_keys, rows, strict=True):
                writer.writerow([seed, epoch, group, minimum, *row])
    with (tables / "fixed_times.tex").open("w", encoding="utf-8") as stream:
        for group, minimum, label in references:
            counts = np.count_nonzero(paired[group, minimum], axis=0)
            stream.write(line(label, "At least one" if minimum == 1 else "At least two", *counts))

    with (out / "segment_choices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "epoch", "rule", "eligible", "measured", "certified"])
        for rule, rows in selections.items():
            for (seed, epoch), row in zip(matched_keys, rows, strict=True):
                writer.writerow([seed, epoch, rule, *row])
    with (tables / "segment_choices.tex").open("w", encoding="utf-8") as stream:
        for rule, label in rules:
            rows = np.asarray(selections[rule])
            total = int(rows[:, 0].sum())
            counts = np.count_nonzero(rows[:, 1:], axis=0)
            stream.write(line(label, f"{total:,}", *counts))


if args.output:
    write_outputs(args.output)
