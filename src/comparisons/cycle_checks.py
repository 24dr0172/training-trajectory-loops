"""Recompute the residual condition, measured weight returns and the cycle bound.

    python -B comparisons/cycle_checks.py path/to/trajectory_returns [--csv results.csv] [--tables DIR]

Requires the extracted research release and the adjacent segment_checks.py.
No precomputed PCA, persistence or return summaries are used. One CSV row per plot.
Distances and drawdowns in the CSV are in the units of the weights and fractions, respectively.
An empty bar field means that the projection had no retained loop. Counts of
distance queries exclude PCA and independent checks against the stored matrices.
"""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from gudhi._ripser_ext import _full
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform
from segment_checks import jobs, TOL

PLAIN, CONTROL, INITIAL = "plain 0.01", "plain 0.10", "unmatched 0.01"


def projections(D):
    """Double centring and unwhitened PCA scores, as in Appendix C."""
    squared = D**2
    mean = squared.mean(axis=0)
    gram = (np.add.outer(mean, mean) - squared - mean.mean()) / 2
    w, U = np.linalg.eigh(gram)
    w = w[::-1].clip(0)
    scores = U[:, ::-1] * np.sqrt(w)
    m = 1 + np.searchsorted(w.cumsum(), .95 * w.sum())
    return {"12": scores[:, :2], "23": scores[:, 1:3], "95": scores[:, :m]}


def strongest(P):
    """Recover exact matrix entries before comparing to birth or death."""
    bars = _full(np.ascontiguousarray(P), 1, np.inf, 2)[1]
    kept = [(b, d) for b, d in bars if d - b > 1e-9 and 1 - b/d > TOL]
    if not kept:
        return None
    b, d = min(kept, key=lambda pair: (pair[0]/pair[1], pair[0]))
    entries = P[np.triu_indices(len(P), 1)]
    birth, death = [entries[np.argmin(abs(entries - x))] for x in (b, d)]
    assert max(abs(birth - b), abs(death - d)) < 1e-12
    # Check this on the full diagram, including any bars below the retention cutoff.
    assert not any(x < birth and y >= death for x, y in bars)
    return birth, death


def select_cycle(P, b):
    """Join the unique birth edge to a shortest path of strictly older edges.

    Every cycle through this edge survives to just before d. Its difference
    from a surviving cycle uses only older edges, which have zero image there.
    Use only projected distances to orient the search and break path ties.
    """
    births = np.argwhere(np.triu(P == b, 1))
    assert len(births) == 1

    def key(v):
        return P[v].max(), P[v].sum()

    start, end = sorted(births[0], key=key)
    assert key(start) != key(end)
    level = shortest_path((P < b).astype(int), indices=start,
                          directed=False, unweighted=True)
    assert 3 <= level[end] < np.inf
    vertices = [end]
    while vertices[-1] != start:
        k = vertices[-1]
        options = np.flatnonzero((P[k] < b) & (level == level[k] - 1))
        distances = P[k, options]
        assert np.count_nonzero(distances == distances.min()) == 1
        vertices.append(options[distances.argmin()])
    return np.array(vertices)  # last and first vertices close the cycle


def cycle_bound(P, d, vertices, distance):
    """Proposition 1. The only access to weight distances is via distance(i,j)."""
    cache = {}

    def query(i, j):
        pair = (min(i, j), max(i, j))
        if pair not in cache:
            cache[pair] = distance(*pair)
        return cache[pair]

    L = {}
    for i in vertices:
        best = np.inf
        far = vertices[P[i, vertices] >= d]
        assert len(far) > 0
        for j in far[np.argsort(P[i, far])]:
            if P[i, j] > best + 1e-12:
                break  # D >= P, so all remaining candidates are at least as far
            best = min(best, query(i, j))
        L[i] = best

    worst = 0.
    for i, k in zip(vertices, np.roll(vertices, 1)):
        lower = min(L[i], L[k])
        assert 0 < lower < np.inf
        worst = max(worst, query(i, k) / lower)
    return max(0., 1 - worst), len(cache)


def check_cycle(P, D, b, d, vertices, bound):
    """Independent exhaustive validation on the selected vertices."""
    eligible, observed = [], []
    for i, k in zip(vertices, np.roll(vertices, 1)):
        assert P[i, k] <= b
        for start, end in ((i, k), (k, i)):
            far = vertices[P[start, vertices] >= d]
            values = (1 - D[start, end]/D[start, far]).clip(0)
            eligible.extend(values)
            observed.extend(values[(start < far) & (far < end)])
    assert abs(min(eligible) - bound) < 1e-10
    assert observed and min(observed) >= bound - 1e-10


def peaks(M):
    return np.maximum.accumulate(np.triu(M), axis=1)


def reuse(P, D, i, k):
    """Optional comparison with the same or fewer weight queries as Q."""
    n = len(P)
    A = peaks(P)
    plot_drop = 1 - np.divide(P, A, out=np.ones_like(A), where=A > 0)
    starts, ends = np.triu_indices(n, 1)
    order = np.argsort(-plot_drop[starts, ends], kind="stable")[:len(i)]
    # Descending two-update drawdown. Query the endpoint first on an odd budget.
    two = np.argsort(-np.diag(plot_drop, 2), kind="stable")
    paired = np.repeat(two, 2)[:len(i)]
    pair_ends = paired + np.tile([2, 1], n - 2)[:len(i)]
    out = {}
    for name, a, c in (("Q", i, k), ("ranked", starts[order], ends[order]),
                       ("paired", paired, pair_ends)):
        queried = np.zeros_like(D)
        queried[a, c] = D[a, c]
        lower = np.maximum(A[a, c], peaks(queried)[a, c])
        assert np.all(lower <= peaks(D)[a, c] + 1e-10)
        drop = 1 - D[a, c]/lower
        drop[drop <= TOL] = 0.
        out[name + "_queries"] = len(a)
        out[name + "_positive"] = np.count_nonzero(drop)
        out[name + "_reuse"] = drop.max()
    return out


def measure(group, seed, epoch, D, plane, Y, control_pairs=None):
    row = dict(group=group, seed=seed, epoch=epoch, plane=plane, components=Y.shape[1])
    if group != "GAN":
        lengths = np.diag(D, 1)
        u, v = lengths[:-1], lengths[1:]
        row["mean_cosine"] = np.mean((np.diag(D, 2)**2 - u*u - v*v)/(2*u*v))

    P = squareform(pdist(Y))
    assert np.max(P - D) < 1e-12
    bar = strongest(P)
    if bar is None:
        return row
    b, d = bar
    A = peaks(P)
    Q = np.triu((P <= b) & (A >= d), 1)
    assert np.array_equal(Q, np.triu((P <= b + 1e-12) & (A >= d - 1e-12), 1))
    i, k = np.where(Q)
    t = np.arange(len(P))
    middle = (i[:, None] < t) & (t < k[:, None])
    J = middle & (P[i] >= d)
    assert len(i) > 0 and J.any(axis=1).all()
    j = np.argmax(np.where(J, P[i], 0), axis=1)
    assert np.array_equal(P[i, j], A[i, k])

    # Compare the final weight distance with the weight peak and with weight distances at
    # one or more marked checkpoints, the plotted peak and every marked checkpoint.
    end = D[i, k]
    ordinary = 1 - end/peaks(D)[i, k]
    if group == CONTROL and plane in ("23", "95") and control_pairs is not None:
        # Match both endpoints within the same recorded epoch, before aggregation.
        for start, stop, fall in zip(i, k, ordinary, strict=True):
            key = (seed, epoch, int(start), int(stop))
            assert key not in control_pairs[plane]
            control_pairs[plane][key] = fall > TOL
    some = 1 - end/np.where(J, D[i], 0).max(axis=1)
    at_peak = 1 - end/D[i, j]
    every = 1 - end/np.where(J, D[i], np.inf).min(axis=1)
    peak_bound = 1 - end/P[i, j]
    residual = 1 - np.sqrt(b*b + (end**2 - P[i, k]**2).clip(0))/d
    assert np.all(residual <= every + 1e-10)
    assert np.all(peak_bound <= at_peak + 1e-10)
    assert np.all(every <= at_peak) and np.all(at_peak <= some) and np.all(some <= ordinary)

    best = ordinary.argmax()
    weight_peak = i[best] + D[i[best], i[best]:k[best]+1].argmax()
    row.update(b=b, d=d, pairs=len(i), ordinary=ordinary.max(), some=max(0., some.max()),
               at_peak=max(0., at_peak.max()), every=max(0., every.max()),
               every_count=np.count_nonzero(every > TOL), min_excess=-some.max(),
               last_step=int(ordinary[best] > TOL and weight_peak == k[best] - 1),
               every_three=every[k-i >= 3].max(initial=0.),
               every_ten=every[k-i >= 10].max(initial=0.),
               every_multiple=every[J.sum(axis=1) >= 2].max(initial=0.),
               residual=max(0., residual.max()), peak_bound=max(0., peak_bound.max()))

    if group == "GAN":
        # The guarantee using the largest residual covers every qualifying segment.
        row.update(worst_every=every.min(), worst_ordinary=ordinary.min(),
                   uniform_residual=residual.min())
        assert residual.min() > TOL and np.all(residual < every)
        assert np.all(ordinary < 1 - b/d)

    vertices = select_cycle(P, b)
    gamma, calls = cycle_bound(P, d, vertices, lambda a, c: D[a, c])
    check_cycle(P, D, b, d, vertices, gamma)
    assert gamma <= row["some"] + 1e-10
    subset = D[np.ix_(vertices, vertices)]
    direct = strongest(subset)
    size = len(vertices)
    row.update(vertices=size, gamma=gamma, queries=calls, subset_pairs=size*(size-1)//2,
               subset_PH=0. if direct is None else 1 - direct[0]/direct[1])
    if plane == "95":
        full = strongest(D)
        row["full_PH"] = 0. if full is None else 1 - full[0]/full[1]
    if plane == "23":
        row.update(reuse(P, D, i, k))
    return row


def records(package):
    control_pairs = {"23": {}, "95": {}}
    for group, seed, epoch, D, _ in jobs(package):
        for plane, Y in projections(D).items():
            yield measure(group, seed, epoch, D, plane, Y, control_pairs)
    q23, q95 = control_pairs["23"], control_pairs["95"]
    assert {p[:2] for p in q23} == {p[:2] for p in q95}
    assert len({p[:2] for p in q95}) == 205
    spans = [k-i for _, _, i, k in q95]
    returning = [k-i for (_, _, i, k), success in q95.items() if success]
    totals = (len(q23), len(q95), len(q23.keys() & q95.keys()), spans.count(2),
              spans.count(3), len(returning), returning.count(2))
    print("Control segments: PC2-PC3, 95%, shared, 95% two and three updates,"
          " 95% returning, 95% returning over two updates", *totals)
    assert totals == (1267, 324, 0, 323, 1, 288, 288)
    with np.load(package / "minmax/checkpoints.npz", allow_pickle=False) as games:
        for seed in range(5):
            points = games["gan" + str(seed)]
            X = points - points.mean(0)
            Y = X @ np.linalg.svd(X, full_matrices=False)[2][:2].T
            yield measure("GAN", seed, "", squareform(pdist(points)), "12", Y)


def counts(rows, *names):
    return tuple(sum(1 for r in rows if r[key] > TOL) for key in names)


def per_seed(rows, key):
    return [sum(1 for r in rows if r["seed"] == seed and r[key] > TOL)
            for seed in sorted({r["seed"] for r in rows})]


def verify(rows):
    valid = defaultdict(list)
    for row in rows:
        if "b" in row:
            valid[row["group"], row["plane"]].append(row)
    assert len(rows) == 4*205*3 + 5

    print("Group, plane, eligible, weight return in Q, at least one marked checkpoint, plotted peak, every marked checkpoint, positive cycle bound")
    expected = {
        (PLAIN, "23"): (205, 205, 123, 76, 73, 0),
        (INITIAL, "23"): (205, 205, 130, 87, 86, 0),
        (CONTROL, "23"): (205, 130, 0, 0, 0, 0),
        ("momentum", "23"): (205, 0, 0, 0, 0, 0),
        (PLAIN, "12"): (166, 164, 161, 158, 157, 6),
        (INITIAL, "12"): (175, 173, 171, 169, 164, 11),
        (CONTROL, "12"): (34, 3, 3, 2, 2, 1),
        ("momentum", "12"): (0, 0, 0, 0, 0, 0),
        ("GAN", "12"): (5, 5, 5, 5, 5, 5),
    }
    for key, target in expected.items():
        group = valid[key]
        values = (len(group), *counts(group, "ordinary", "some", "at_peak", "every", "gamma"))
        print(*key, *values)
        assert values == target, (key, values, target)
    games = valid["GAN", "12"]
    assert sum(r["pairs"] for r in games) == sum(r["every_count"] for r in games) == 187

    for low, high, target in (("worst_every","every",(63.05,95.50)),
                              ("worst_ordinary","ordinary",(69.53,96.25))):
        limits = (round(100*min(r[low] for r in games), 2),
                  round(100*max(r[high] for r in games), 2))
        print("Game, percent", {"every": "fall relative to every marked checkpoint", "ordinary": "weight drawdown"}[high], *limits)
        assert limits == target
    assert round(100*min(r["uniform_residual"] for r in games), 2) == 61.77

    control, plain = valid[CONTROL, "23"], valid[PLAIN, "23"]
    gap = 100*min(r["min_excess"] for r in control)
    assert sum(r["pairs"] for r in control) == 1267 and round(gap, 2) == 5.53
    assert sum(r["last_step"] for r in control) == 119
    print(f"Control minimum excess of final weight distance over weight distance at any marked checkpoint, percent {gap:.6f}")
    assert counts(plain, "every_three", "every_ten", "every_multiple") == (73, 35, 69)
    assert sum(r["every_three"] > .01 for r in plain) == 73
    assert sum(r["every_ten"] > .01 for r in plain) == 30
    assert per_seed(plain, "every") == [9, 10, 15, 19, 20]
    print("Matched plain SGD, weight return relative to every marked checkpoint, by seed", per_seed(plain, "every"))

    print("Range of mean update cosines")
    for name, bounds in ((PLAIN, (-.677, -.360)), (CONTROL, (-.423, -.216)),
                         ("momentum", (.810, .864))):
        cosines = [r["mean_cosine"] for r in valid[name, "23"]]
        actual = round(min(cosines), 3), round(max(cosines), 3)
        print(name, f"{actual[0]:.3f}", f"{actual[1]:.3f}")
        assert actual == bounds

    print("95% explained variance. Counts for the residual condition, peak condition, weight return in Q, positive cycle bound and persistence on weight distances.")
    print("Medians for cycle bound (%), Q size, cycle vertices, weight distances checked for the cycle bound and all pairs of cycle vertices.")
    assert not valid["momentum", "95"]
    table = []
    for name, target, medians, seeds in (
        (PLAIN, (204, 205, 205, 204, 204), (17.21, 24, 7, 15, 21), [41, 40, 41, 41, 41]),
        (CONTROL, (31, 89, 181, 168, 170), (6.38, 1, 5, 9, 10), [32, 33, 35, 33, 35]),
        (INITIAL, (204, 205, 205, 205, 205), (18.18, 26, 8, 16, 28), [41]*5)):
        group = valid[name, "95"]
        assert len(group) == 205
        outcome = counts(group, "residual", "peak_bound", "ordinary", "gamma", "subset_PH")
        typical = [np.median([r[k] for r in group])
                   for k in ("gamma", "pairs", "vertices", "queries", "subset_pairs")]
        summary = (round(float(100*typical[0]), 2), *map(int, typical[1:]))
        print(name, outcome, summary, "by seed", per_seed(group, "gamma"))
        assert outcome == target and summary == medians and per_seed(group, "gamma") == seeds
        label = {PLAIN:"Matched, rate 0.01", CONTROL:"Control, rate 0.10", INITIAL:"Unmatched, rate 0.01"}[name]
        cells = [f"{outcome[a]} ({summary[b]})" for a,b in [(0,1),(1,1),(3,3),(4,4)]]
        table.append(" & ".join([label, *cells]) + r"\\")
        assert counts(group, "full_PH") == ((179,) if name == CONTROL else (205,))
    control95 = valid[CONTROL, "95"]
    assert counts(control95, "every") == (181,)
    assert sum(r["gamma"] > TOL and r["subset_PH"] > TOL for r in control95) == 168
    assert counts(control, "subset_PH") == (138,)
    assert sum(r["subset_PH"] > TOL >= r["ordinary"] for r in control) == 50
    assert sum(r["gamma"] > TOL >= r["peak_bound"] for r in control95) == 80
    assert sum(r["peak_bound"] > TOL >= r["gamma"] for r in control95) == 1

    print("Reusing endpoint distances. Queries, positive segments, epochs, mean best (%)")
    assert counts(control, "Q_reuse") == (97,)
    for rule, target in (("Q", (19148, 4869, 205, 17.35)),
                         ("ranked", (19148, 5207, 203, 17.69)),
                         ("paired", (15865, 5346, 205, 48.10))):
        best = [r[rule + "_reuse"] for r in plain]
        values = (sum(r[rule + "_queries"] for r in plain),
                  sum(r[rule + "_positive"] for r in plain),
                  sum(x > TOL for x in best), round(100*np.mean(best), 2))
        print(rule, *values[:3], f"{values[3]:.2f}")
        assert values == target


    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extracted_package", type=Path)
    parser.add_argument("--csv", type=Path, help="optional per-plot results")
    parser.add_argument("--tables", type=Path, metavar="DIR", help="export the cycle bound and persistence on weight distances for Table 3")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without Python optimization so the checks stay enabled.")
    data = list(records(args.extracted_package.resolve()))
    table = verify(data)
    if args.tables:
        args.tables.mkdir(parents=True, exist_ok=True)
        (args.tables/"cycles.tex").write_text("\n".join(table) + "\n")
    if args.csv:
        fields = list(dict.fromkeys(key for row in data for key in row))
        with args.csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    print("Theorem 2 and Proposition 1 comparisons verified.")
