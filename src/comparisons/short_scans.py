"""Reproduce the short-segment checks in Sections 5–7 and Appendices C–D.

Run from the extracted package with Python 3.12, without -O.
python -B comparisons/short_scans.py . --output work/paper/short_checks
The input is the extracted research package. No training or network is needed.
"""
import argparse
import csv
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.spatial.distance import pdist, squareform

TOL = 1e-6
GROUPS = ("momentum", "plain 0.10", "plain 0.01")


def distances(x):
    return squareform(pdist(x))


def qualifying(cc, D, P):
    """Strongest retained bar, or an empty result if no bar was retained."""
    bar = cc.strongest(P)
    if bar is None:
        return {}
    b, d = bar
    i, k = np.where(np.triu((P <= b) & (cc.peaks(P) >= d), 1))
    j = np.arange(len(P))
    J = (i[:, None] < j) & (j < k[:, None]) & (P[i] >= d)
    assert len(i) and J.any(axis=1).all()
    end = D[i, k]
    residual2 = np.maximum(end**2 - P[i, k]**2, 0.)
    residual = 1 - np.sqrt(b*b + residual2) / d
    endpoint = 1 - end / np.where(J, P[i], np.inf).min(axis=1)
    measured = 1 - end / np.where(J, D[i], np.inf).min(axis=1)
    assert np.all(residual <= endpoint + 1e-10)
    assert np.all(endpoint <= measured + 1e-10)
    return dict(b=b, d=d, B_pct=100*(1-b/d), i=i, k=k, J=J,
                residual=residual, endpoint=endpoint, measured=measured)


def game(cc, seed, x):
    assert x.shape == (401, 26)
    centered = x - x.mean(axis=0)
    scores = centered @ np.linalg.svd(centered, full_matrices=False)[2][:2].T
    D, P = distances(x), distances(scores)
    i, k = np.triu_indices(len(D), 1)
    span = k - i
    two = span == 2
    assert len(i) == 80200 and two.sum() == 399
    plotted_peak = cc.peaks(P)[i, k]
    weight_return = 1 - D[i, k] / cc.peaks(D)[i, k]
    plotted_return = 1 - P[i, k] / plotted_peak
    peak_bound = 1 - D[i, k] / plotted_peak
    # Rank without looking at weight distances. Break ties by start and end.
    top = np.lexsort((k, i, -plotted_return))[0]
    assert (peak_bound <= weight_return + 1e-10).all()
    for points, values in ((x, weight_return), (scores, plotted_return)):
        after_one = np.linalg.norm(points[1:-1] - points[:-2], axis=1)
        after_two = np.linalg.norm(points[2:] - points[:-2], axis=1)
        assert np.array_equal(after_two < (1-TOL)*after_one, values[two] > TOL)
    q = qualifying(cc, D, P)
    lengths = q["k"] - q["i"]
    assert (q["residual"] > TOL).all()
    vertices = cc.select_cycle(P, q["b"])
    gamma, calls = cc.cycle_bound(P, q["d"], vertices, lambda u, v: D[u, v])
    cc.check_cycle(P, D, q["b"], q["d"], vertices, gamma)
    return dict(seed=seed, two_segments=int(two.sum()),
                two_plot=int((plotted_return[two] > TOL).sum()),
                two_weight=int((weight_return[two] > TOL).sum()),
                two_peak=int((peak_bound[two] > TOL).sum()),
                shortest_weight=int(span[weight_return > TOL].min()),
                shortest_peak=int(span[peak_bound > TOL].min()),
                qualifying=len(lengths), min_span=int(lengths.min()), max_span=int(lengths.max()),
                residual_segments=int((q["residual"] > TOL).sum()),
                min_residual_bound=float(q["residual"].min()), cycle_bound=float(gamma),
                cycle_queries=calls, cycle_vertices=len(vertices),
                ranked_start=int(i[top]), ranked_end=int(k[top]),
                ranked_peak_bound=float(peak_bound[top]))


def direction_row(D, q, group, seed, epoch):
    """Count adjacent update pairs once per epoch and marked triples once per segment."""
    step = np.diag(D, 1)
    assert D.shape == (99, 99) and min(step) > 0
    dot2 = np.diag(D, 2)**2 - step[:-1]**2 - step[1:]**2
    cosines = dot2 / (2*step[:-1]*step[1:])
    assert np.max(abs(cosines)) <= 1 + 1e-10
    row, j = np.where(q["J"])
    i, k = q["i"][row], q["k"][row]
    a, v, end = D[i, j], D[j, k], D[i, k]
    inner2 = end**2 - a**2 - v**2
    # Strict mathematical inequality, then the paper's fractional reporting threshold.
    assert np.array_equal(inner2 < -v**2, end < a)
    returns = 1 - end/a > TOL
    assert np.array_equal(inner2 < -v**2 - (2*TOL-TOL**2)*a**2, returns)
    length = q["k"] - q["i"]
    return (dict(group=group, seed=seed, epoch=epoch, pairs=len(cosines),
                 mean_cosine=float(cosines.mean()), median_cosine=float(np.median(cosines)),
                 marked_comparisons=len(row), negative_inner=int((inner2 < 0).sum()),
                 returns_at_mark=int(returns.sum()), min_ratio=float((end/a).min())),
            cosines, length, length[q["measured"] > TOL], length[q["endpoint"] > TOL])


def cnn(cc, root):
    epoch_rows, summary, planes = [], [], []
    measurements = {g: [] for g in GROUPS}
    selections = {(g, p): [] for g in GROUPS for p in ("23", "12")}
    for group, seed, epoch, D, _ in cc.jobs(root):
        if group not in GROUPS:
            continue
        scores = cc.projections(D)
        for plane in ("23", "12"):
            q = qualifying(cc, D, distances(scores[plane]))
            if not q:
                assert plane == "12"
                continue
            selections[group, plane].append([q["B_pct"]] + [
                int((q[rule] > TOL).any()) for rule in ("residual", "endpoint", "measured")])
            if plane == "23":
                record = direction_row(D, q, group, seed, epoch)
                epoch_rows.append(record[0])
                measurements[group].append(record)
    for group in GROUPS:
        rows = measurements[group]
        assert len(rows) == len({(r["seed"], r["epoch"]) for r, *_ in rows}) == 205
        cs, spans, measured, certified = (np.concatenate(col) for col in list(zip(*rows))[1:])
        assert len(cs) == 19885
        def total(field):
            return sum(row[field] for row, *_ in rows)
        def bounds(values):
            return f"{values.min()}-{values.max()}" if len(values) else ""
        summary.append(dict(group=group, pairs=len(cs), median_cosine=float(np.median(cs)),
                            median_epoch_mean=float(np.median([row["mean_cosine"] for row, *_ in rows])),
                            comparisons=total("marked_comparisons"), negative_inner=total("negative_inner"),
                            returns_at_mark=total("returns_at_mark"), spans=bounds(spans),
                            measured_spans=bounds(measured), certified_spans=bounds(certified),
                            spans_61_67=int(((spans >= 61) & (spans <= 67)).sum())))
    for plane in ("23", "12"):
        for group in GROUPS:
            data = selections[group, plane]
            cells = [""]*4
            if data:
                arr = np.asarray(data)
                cells = [f"{arr[:,0].min():.2f}-{arr[:,0].max():.2f}", *map(int, arr[:,1:].sum(axis=0))]
            planes.append(dict(group=group, plane=plane, loop_epochs=len(data), epochs=205,
                               B_pct=cells[0], residual=cells[1], endpoint=cells[2], measured=cells[3]))
    return epoch_rows, summary, planes


def write_csv(folder, name, rows):
    with (folder/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--output", type=Path, default=Path("short_checks"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O.")
    root = args.release.resolve()
    sys.path.insert(0, str(root/"comparisons"))
    import cycle_checks as cc
    with np.load(root/"minmax/checkpoints.npz", allow_pickle=False) as f:
        games = [game(cc, seed, f[f"gan{seed}"]) for seed in range(5)]
    epoch_rows, summary, planes = cnn(cc, root)
    assert all(r["two_plot"] == r["two_weight"] == r["two_peak"] == 0 for r in games)
    assert all(r["ranked_peak_bound"] > TOL for r in games)
    assert sum(r["residual_segments"] for r in games) == 187
    assert (min(r["min_span"] for r in games), max(r["max_span"] for r in games)) == (214,331)
    assert [r["shortest_weight"] for r in games] == [103,133,116,158,173]
    assert [r["shortest_peak"] for r in games] == [107,138,118,160,176]
    assert [round(100*f(r["cycle_bound"] for r in games),2) for f in (min,max)] == [65.03,95.48]
    assert [round(s["median_cosine"],3) for s in summary] == [0.851,-0.316,-0.558]
    assert summary[1]["comparisons"] == summary[1]["negative_inner"] == 47199
    assert summary[1]["returns_at_mark"] == 0
    assert summary[2]["measured_spans"] == "2-19" and summary[2]["certified_spans"] == "2-6"
    assert summary[2]["spans_61_67"] == 3283 and summary[1]["spans"] == "61-67"
    assert [tuple(list(r.values())[2:]) for r in planes] == [
        (205,205,"90.03-92.21",0,0,0), (205,205,"84.90-91.20",0,0,0),
        (205,205,"23.49-85.67",0,67,73), (0,205,"","","",""),
        (34,205,"0.14-17.50",0,0,2), (166,205,"0.02-48.06",0,0,157)]
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in (("game_scans.csv", games), ("cnn_epochs.csv", epoch_rows),
                          ("cnn_angles.csv", summary), ("both_planes.csv", planes)):
        write_csv(args.output, name, records)
    print("Verified five games, 615 CNN epochs, all six classifier rows and the short-segment checks.")


if __name__ == "__main__":
    main()
