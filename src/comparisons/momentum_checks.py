"""Weight returns in the five CNN runs with momentum over all 200 epochs.

    python -B comparisons/momentum_checks.py . [--output DIR]

Reads momentum/all_epochs/cos90_221401.npz to cos90_221405.npz. Each file has the
distances between the 99 states of every epoch (200 rows of 4,851 values). The script
first compares the 41 matched epochs with momentum/records/. It then prints the numbers in
Section 5.2, Section 5.4 and Appendix C.3 and compares them with momentum_expected.txt.
With --output it writes one row per epoch, the summary and the rows of Table C.3.
"""
import argparse
import csv
import json
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
from math import exp, lgamma
from multiprocessing import Pool
from pathlib import Path
from statistics import median

import gudhi
import numpy as np

N = 99
TOL = 1e-6                                   # smallest relative fall that counts
SEEDS = range(221401, 221406)
SCHEDULED = [0, 10, 20, 29, 39, 49, 59, 69, 78, 88, 98]
PERIODS = [("1-54", lambda e: e <= 54),
           ("matched", lambda e: 55 <= e <= 75 or 91 <= e <= 110),
           ("76-90", lambda e: 76 <= e <= 90),
           ("111-179", lambda e: 111 <= e <= 179),
           ("180-200", lambda e: e >= 180),
           ("all", lambda e: True)]
UPPER = np.triu_indices(N, 1)


def drawdowns(D):
    peak = np.maximum.accumulate(np.triu(D), axis=1)
    return np.triu(1 - np.divide(D, peak, out=np.ones_like(D), where=peak > 0), 1)


def log_binomial(n, k):
    return -np.inf if k < 0 or k > n else lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def scores(D):
    centre = np.eye(N) - 1/N
    gram = -centre @ D**2 @ centre / 2
    values, vectors = np.linalg.eigh((gram + gram.T)/2)
    return vectors[:, ::-1][:, :3]*np.sqrt(values[::-1][:3].clip(0))


def loops(P):
    """Retained loops, strongest first, at the exact plotted distances."""
    tree = gudhi.RipsComplex(distance_matrix=P).create_simplex_tree(max_dimension=2)
    tree.compute_persistence(homology_coeff_field=2)
    lengths = P[UPPER]
    bars = [(b, d) for b, d in tree.persistence_intervals_in_dimension(1)
            if 1 - b/d > TOL and d - b > 1e-9]
    return [tuple(lengths[abs(lengths - x).argmin()] for x in bar)
            for bar in sorted(bars, key=lambda z: (z[0]/z[1], z[0]))]


def epoch(job):
    seed, number, values = job
    D = np.zeros((N, N))
    D[UPPER] = values
    D += D.T
    fall = drawdowns(D)
    returned = fall > TOL
    start, end = np.unravel_index(fall.argmax(), fall.shape)
    row = dict(seed=seed, epoch=number, weight_return=int(returned.any()), largest_drawdown=fall.max(),
               span=int(end - start) if returned.any() else 0,
               scheduled_return=int((drawdowns(D[np.ix_(SCHEDULED, SCHEDULED)]) > TOL).any()))
    X = scores(D)
    for plane, part in (("12", slice(0, 2)), ("23", slice(1, 3))):
        Y = X[:, part]
        P = np.linalg.norm(Y[:, None] - Y[None], axis=2)
        P = (P + P.T)/2
        peak = np.maximum.accumulate(np.triu(P), axis=1)
        bars, ratios = loops(P), []
        for rank, (b, d) in enumerate(bars):
            starts, ends = np.where(np.triu((P <= b) & (peak >= d), 1))
            hidden = (D[starts, ends]**2 - P[starts, ends]**2).clip(0)
            ratios.append(float(np.sqrt(hidden.min()/(d*d - b*b))))
            if rank or plane == "12":
                continue
            farthest = np.array([D[i, i+1:k][P[i, i+1:k] >= d].max() for i, k in zip(starts, ends)])
            spans, missed = ends - starts, 0.
            for length in np.unique(spans):
                total = N - length
                hits = int(returned[np.arange(total), np.arange(total) + length].sum())
                chosen = int((spans == length).sum())
                missed += log_binomial(total - hits, chosen) - log_binomial(total, chosen)
            row.update(bound=1 - b/d, qualifying=len(starts),
                       qualifying_returns=int(returned[starts, ends].sum()),
                       marked_returns=int((1 - D[starts, ends]/farthest > TOL).sum()),
                       smallest_excess=float((D[starts, ends]/farthest - 1).min()),
                       chance=1 - exp(missed))
        row["loops_" + plane] = len(bars)
        row["ratio_" + plane] = min(ratios, default="")
    return row


def check_records(package, seed, distances, losses):
    """The matched epochs and the logged mean losses must agree with the stored records."""
    folder = package/f"momentum/records/{seed}"
    with np.load(folder/"windows.npz", allow_pickle=False) as data:
        if len(data["epochs"]) != 41:
            raise SystemExit(f"Expected 41 matched epochs for seed {seed}")
        np.testing.assert_allclose(distances[data["epochs"] - 1], data["distances"], rtol=1e-10, atol=1e-12)
    logged = [record["training_loss"] for record in json.loads((folder/"epochs.json").read_text())]
    np.testing.assert_allclose(losses.mean(axis=1), logged, rtol=1e-5, atol=1e-6)


def table(rows):
    """Table C.3."""
    names = {"matched": "55--75 and 91--110 (matched)", "all": "All"}
    for name, inside in PERIODS:
        part = [r for r in rows if inside(r["epoch"])]
        falls = [100*r["largest_drawdown"] for r in part if r["weight_return"]]
        if name == "all":
            yield r"\midrule"
        yield " & ".join([names.get(name, name.replace("-", "--")), f"{len(part):,}", str(len(falls)),
                          str(sum(r["qualifying_returns"] > 0 for r in part)),
                          str(sum(r["marked_returns"] > 0 for r in part)),
                          *([f"{median(falls):.2f}", f"{max(falls):.2f}"] if falls else ["---"]*2)]) + r"\\"


def report(rows):
    lines = ["period | epochs | weight return | on a qualifying segment | relative to a marked checkpoint"
             " | median and maximum of the largest drawdown (%)"]
    for name, inside in PERIODS:
        part = [r for r in rows if inside(r["epoch"])]
        falls = [100*r["largest_drawdown"] for r in part if r["weight_return"]]
        lines.append(" | ".join([name, str(len(part)), str(len(falls)),
                                 str(sum(r["qualifying_returns"] > 0 for r in part)),
                                 str(sum(r["marked_returns"] > 0 for r in part)),
                                 f"{median(falls):.2f} {max(falls):.2f}" if falls else "-"]))
    hit = [r for r in rows if r["weight_return"]]
    for name, inside in (PERIODS[0], PERIODS[4]):
        part = [r for r in hit if inside(r["epoch"])]
        spans = [r["span"] for r in part]
        lines.append(f"{name}: spans {min(spans)}-{max(spans)}, median {median(spans):g}, by seed "
                     + " ".join(str(sum(r["seed"] == s for r in part)) for s in SEEDS))
    lines.append("epochs with a return by seed: " + " ".join(str(sum(r["seed"] == s for r in hit)) for s in SEEDS))
    lines.append(f"visible at the scheduled states: {sum(r['scheduled_return'] for r in rows)}")
    lines.append("epochs with a return on a qualifying segment: "
                 + ", ".join(f"{r['seed']}/{r['epoch']}" for r in rows if r["qualifying_returns"]))
    lines.append(f"expected for random segments: {sum(r['chance'] for r in rows):.1f}")
    lines.append(f"PC2-PC3 bounds (%): {100*min(r['bound'] for r in rows):.2f}-{100*max(r['bound'] for r in rows):.2f}")
    lines.append(f"qualifying segments: {sum(r['qualifying'] for r in rows)}, smallest excess over the farthest "
                 f"marked checkpoint (%): {100*min(r['smallest_excess'] for r in rows):.2f}")
    lines.append(f"loops: {sum(r['loops_23'] for r in rows)} in PC2-PC3 and {sum(r['loops_12'] for r in rows)} in PC1-PC2")
    lines.append(f"smallest ratio to the threshold: {min(r[k] for r in rows for k in ('ratio_12', 'ratio_23') if r[k] != ''):.2f}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", type=Path, help="extracted trajectory_returns directory")
    parser.add_argument("--output", type=Path, help="folder for momentum_epochs.csv, the summary and tables/")
    args = parser.parse_args()
    jobs = []
    for seed in SEEDS:
        with np.load(args.package/f"momentum/all_epochs/cos90_{seed}.npz", allow_pickle=False) as data:
            distances = data["distances"]
            if distances.shape != (200, N*(N - 1)//2) or list(data["epochs"]) != list(range(1, 201)):
                raise SystemExit(f"Unexpected contents for seed {seed}")
            check_records(args.package, seed, distances, data["losses"])
        jobs += [(seed, e, v) for e, v in enumerate(distances, 1)]
    with Pool(min(6, os.cpu_count() or 1)) as pool:
        rows = pool.map(epoch, jobs, chunksize=10)
    text = report(rows)
    print(text, end="")
    if args.output:
        (args.output/"tables").mkdir(parents=True, exist_ok=True)
        with (args.output/"momentum_epochs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.output/"momentum_summary.txt").write_text(text)
        (args.output/"tables/momentum_periods.tex").write_text("\n".join(table(rows)) + "\n")
    if Path(__file__).with_name("momentum_expected.txt").read_text() != text:
        raise SystemExit("The summary differs from momentum_expected.txt")
    print("Verified 1,000 epochs with momentum. The 205 matched epochs agree with momentum/records/.")


if __name__ == "__main__":
    main()
