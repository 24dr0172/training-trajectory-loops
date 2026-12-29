"""Check the endpoint test and the measured comparisons with marked checkpoints."""
import argparse
import csv
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.spatial.distance import pdist, squareform

PLAIN, CONTROL, INITIAL = "plain 0.01", "plain 0.10", "first five"
TOL = 1e-6
KEY = ("group", "seed", "epoch", "plane")
PERIODS = ((55, 75), (91, 110))


def observations(package, release):
    """Read recorded weight distances and reconstruct scores in each projection."""
    for group, seed, epoch, D, _ in release.jobs(package):
        for plane, scores in release.projections(D).items():
            yield (group, str(seed), str(epoch), plane), D, scores
    with np.load(package / "minmax/checkpoints.npz", allow_pickle=False) as f:
        for seed in range(5):
            points = f["gan" + str(seed)]
            centred = points - points.mean(axis=0)
            scores = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
            yield ("GAN", str(seed), "", "12"), squareform(pdist(points)), scores


def fall(end, reference):
    """Fractional fall, truncated at zero. The references used here are positive."""
    assert np.all(reference > 0)
    return np.maximum(0, 1 - end / reference)


def peak_baseline(D, A):
    """Weight drawdown bounds from the peak test on all pairs in the recorded order, without filtering by Q."""
    i, k = np.triu_indices(len(D), 1)
    positive = A[i, k] > 0
    bounds = np.zeros(len(i))
    bounds[positive] = fall(D[i[positive], k[positive]], A[i[positive], k[positive]])
    bounds[bounds <= TOL] = 0
    two = bounds[k - i == 2]
    assert (len(two), len(bounds)) == (97, 4851)
    return dict(peak_two=float(two.max()), peak_all=float(bounds.max()),
                positive_two=int(sum(two > 0)), positive_all=int(sum(bounds > 0)))


def measure(key, D, scores, release, ref):
    """One row per plot. Count each criterion once if some qualifying segment passes."""
    group, _, _, plane = key
    row = dict(zip(KEY, key))
    P = squareform(pdist(scores))
    bar = release.strongest(P)
    row["loop"] = int(bar is not None)
    if bar is None:
        assert not ref["b"] and not ref["d"], key
        return row

    b, d = bar
    np.testing.assert_allclose([b, d], [float(ref["b"]), float(ref["d"])],
                               atol=1e-12, rtol=0, err_msg=str(key))
    A = release.peaks(P)
    i, k = np.where(np.triu((P <= b) & (A >= d), 1))
    t = np.arange(len(P))
    J = (i[:, None] < t) & (t < k[:, None]) & (P[i] >= d)
    assert J.any(axis=1).all() and len(i) == int(ref["pairs"]), key
    multiple = J.sum(axis=1) >= 2

    # Each test needs only the plotted segment and the weight distance at its end.
    end = D[i, k]
    residual_squared = (end**2 - P[i, k]**2).clip(0)
    marked_plot = np.where(J, P[i], np.inf).min(axis=1)
    residual = fall(np.sqrt(b*b + residual_squared), d)
    death = fall(end, d)
    endpoint = fall(end, marked_plot)
    peak = fall(end, A[i, k])

    # Direct measurements also use weight distances at intervening checkpoints.
    weight_peaks = release.peaks(D)
    ordinary = fall(end, weight_peaks[i, k])
    some = fall(end, np.where(J, D[i], 0).max(axis=1))
    every = fall(end, np.where(J, D[i], np.inf).min(axis=1))
    assert np.all(residual <= death + 1e-11) and np.all(death <= endpoint + 1e-11)
    assert np.all(endpoint <= peak + 1e-11) and np.all(endpoint <= every + 1e-11)
    assert np.all(every <= some) and np.all(some <= ordinary)
    assert np.all(peak <= ordinary + 1e-11)
    assert not np.any((endpoint > TOL) & (every <= TOL))

    # Compare shared outcomes with v1.5.0 only after computing them from distances.
    for name, values in (("residual", residual), ("peak_test", peak),
                         ("ordinary", ordinary), ("some", some), ("every", every),
                         ("every_multiple", every[multiple]), ("every_three", every[k-i >= 3])):
        assert abs(values.max(initial=0) - float(ref[name])) < 1e-9, (key, name)

    row.update(B_pct=100*(1-b/d), qualifying_segments=len(i),
               residual=int(residual.max() > TOL), death=int(death.max() > TOL),
               endpoint=int(endpoint.max() > TOL), peak=int(peak.max() > TOL),
               ordinary=int(ordinary.max() > TOL), some=int(some.max() > TOL),
               every=int(every.max() > TOL), eligible_multiple=int(multiple.any()),
               every_multiple=int(np.any((every > TOL) & multiple)),
               endpoint_multiple=int(np.any((endpoint > TOL) & multiple)),
               endpoint_two=int(np.any((endpoint > TOL) & (k-i == 2))),
               peak_segments=int(sum(peak > TOL)),
               endpoint_segments=int(sum(endpoint > TOL)),
               every_segments=int(sum(every > TOL)),
               peak_without_every=int(sum((peak > TOL) & (every <= TOL))),
               best_endpoint=float(endpoint.max()), best_every=float(every.max()))
    assert row["every_segments"] == int(ref["every_count"]), key
    # Section 5.3 illustrates the first success with several marked checkpoints in seed/epoch order.
    if key == (PLAIN, "221401", "67", "23"):
        idx = np.flatnonzero(multiple & (endpoint > TOL))[0]
        assert (i[idx], k[idx]) == (1, 5)
        marks = np.flatnonzero(J[idx])
        assert list(marks) == [2, 4]
        a, b_mark = P[i[idx], marks]
        row["example"] = (f"Seed 221401, epoch 67, updates 1 to 5: d={d:.5f}, "
                          f"end={end[idx]:.5f}, plotted distances at marked checkpoints 2 and 4={a:.5f} and {b_mark:.5f}, "
                          f"endpoint={endpoint[idx]:.2%}, measured={every[idx]:.2%}")
    if plane == "23" and group in (PLAIN, INITIAL):
        row.update(peak_baseline(D, A))
    row["best_every_three"] = float(every[k-i >= 3].max(initial=0))
    row["residual_ratio"] = float(np.sqrt(residual_squared.min() / (d*d - b*b)))
    if plane == "95" and group in (PLAIN, CONTROL):
        # Report the released per-epoch gamma, after verifying it from the distances.
        vertices = release.select_cycle(P, b)
        gamma, _ = release.cycle_bound(P, d, vertices, lambda u, v: D[u, v])
        row["cycle_from_release"] = float(ref["gamma"])
        assert abs(gamma - row["cycle_from_release"]) < 1e-10, key
    if key == (PLAIN, "221402", "58", "12"):
        # The original comparison in README.md compares the sole qualifying segment with the full epoch.
        assert i.tolist() == [1] and k.tolist() == [4]
        a, c = np.triu_indices(len(D), 1)
        plot_max = fall(P[a, c], A[a, c]).max()
        weight_max = fall(D[a, c], weight_peaks[a, c]).max()
        assert ordinary[0] < 1-b/d-TOL and weight_max >= plot_max-TOL
        row["maxima_example"] = (f"Seed 221402, epoch 58, PC1-PC2, updates 1 to 4: "
                                 f"plot={fall(P[1, 4], A[1, 4]):.2%}, weights={ordinary[0]:.2%}, "
                                 f"epoch maxima plot={plot_max:.2%}, weights={weight_max:.2%}")
    return row


def total(rows, *fields):
    return tuple(sum(r.get(field, 0) for r in rows) for field in fields)


def classifier_census(package):
    """Count bars in the two planar views using the stored v1.5.0 summaries."""
    with (package / "analysis/residual_threshold.csv").open(newline="") as f:
        original = [int(r["bars"]) for r in csv.DictReader(f) if r["setting"] != "game"]
    with (package / "step_size/expected/plain_0.10.csv").open(newline="") as f:
        control = [int(r[field]) for r in csv.DictReader(f) for field in ("bars_12", "bars_23")]
    lines = ["Classifier census from stored v1.5.0 planar counts",
             "Group | Plots | Plots with a loop | Retained loops"]
    for group, bars in (("Excluding control", original), ("Control", control),
                        ("All classifiers", original + control)):
        lines.append(f"{group} | {len(bars)} | {sum(n > 0 for n in bars)} | {sum(bars)}")
    return lines


def report(rows, package):
    def select(group, plane):
        return [r for r in rows if r["group"] == group and r["plane"] == plane]

    lines = ["Training | Projection | With loop | B (%) | Residual | Death | Endpoint | Peak | Weight return in Q | At least one marked checkpoint | Every marked checkpoint"]
    conditions = [("momentum", "23"), (CONTROL, "23"), (PLAIN, "23"),
                  (PLAIN, "12"), ("GAN", "12"), ("momentum", "12"), (CONTROL, "12"),
                  (INITIAL, "12"), (INITIAL, "23"), ("momentum", "95"),
                  (CONTROL, "95"), (PLAIN, "95"), (INITIAL, "95")]
    for group, plane in conditions:
        plots = select(group, plane)
        assert len(plots) == (5 if group == "GAN" else 205)
        valid = [r for r in plots if r["loop"]]
        B = [r["B_pct"] for r in valid]
        span = f"{min(B):.2f}-{max(B):.2f}" if B else "-"
        values = total(valid, "residual", "death", "endpoint", "peak", "ordinary", "some", "every")
        fields = [group, plane, f"{len(valid)}/{len(plots)}", span]
        fields.extend(map(str, values) if B else ["-"] * len(values))
        lines.append(" | ".join(fields))

    plain = select(PLAIN, "23")
    lines += ["", "Matched plain SGD, PC2-PC3",
              "Seed | Epochs | Endpoint | Measured | Endpoint, >=2 marked checkpoints | Measured, >=2 marked checkpoints"]
    for seed in sorted({r["seed"] for r in plain}):
        sample = [r for r in plain if r["seed"] == seed]
        assert len(sample) == 41
        values = total(sample, "endpoint", "every", "endpoint_multiple", "every_multiple")
        lines.append(" | ".join(map(str, (seed, len(sample), *values))))

    for title, field in (
        ("Qualifying segments", "qualifying_segments"),
        ("Segments certified by the peak test", "peak_segments"),
        ("Segments certified by the endpoint test", "endpoint_segments"),
        ("Segments with a measured weight return relative to every marked checkpoint", "every_segments"),
        ("Segments certified by the peak test that failed the measured criterion", "peak_without_every"),
        ("Epochs passing the endpoint test on a qualifying two-update segment", "endpoint_two"),
        ("Epochs passing the endpoint test on a segment with >=2 marked checkpoints", "endpoint_multiple"),
        ("Epochs with a measured weight return relative to every marked checkpoint on a segment with >=2 marked checkpoints", "every_multiple"),
    ):
        lines.append(f"{title} = {sum(r[field] for r in plain)}")
    assert all(r["peak"] == r["endpoint"] == r["endpoint_two"] for r in plain)

    # The unrestricted baseline uses the peak test, which is defined outside Q.
    lines += ["", "Peak test on 97 two-update and 4,851 total segments per epoch",
              "Group | Positive segments, two / all | Positive epochs, two / all | Equal maxima"]
    for group in (PLAIN, INITIAL):
        sample = select(group, "23")
        two, all_pairs = total(sample, "positive_two", "positive_all")
        positive = [sum(r[key] > TOL for r in sample) for key in ("peak_two", "peak_all")]
        equal = sum(r["peak_two"] == r["peak_all"] for r in sample)
        lines.append(f"{group} | {two} / {all_pairs} | {positive[0]} / {positive[1]} | {equal}")

    # Hold seed and epoch fixed across planes, then vary the allowed segments.
    planes = [{(r["seed"], r["epoch"]): r for r in select(PLAIN, p) if r["loop"]}
              for p in ("12", "23")]
    paired = planes[0].keys() & planes[1].keys()
    eligible = {k for k in paired if all(p[k]["eligible_multiple"] for p in planes)}

    def hits(subset, field):
        success = [{k for k in subset if p[k][field]} for p in planes]
        return len(success[0]), len(success[1]), len(success[0] & success[1])

    lines += ["", "Matched plain SGD, same epochs across planes",
              "Epochs | Marked checkpoints required | Total | PC1-PC2 | PC2-PC3 | Both"]
    for label, subset, field in (("Loop in both planes", paired, "every"),
                                 ("Two or more possible in both", eligible, "every"),
                                 ("Same epochs", eligible, "every_multiple")):
        hits12, hits23, both = hits(subset, field)
        rule = "At least one" if field == "every" else "At least two"
        lines.append(f"{label} | {rule} | {len(subset)} | {hits12} | {hits23} | {both}")
    assert next((r["seed"], r["epoch"]) for r in sorted(plain, key=lambda r:
                (int(r["seed"]), int(r["epoch"]))) if r["endpoint_multiple"]) == ("221401", "67")
    lines.append("")
    lines.extend(r["example"] for r in plain if "example" in r)
    lines.extend(r["maxima_example"] for r in select(PLAIN, "12") if "maxima_example" in r)

    # The two analyses use different denominators. The 142-epoch subset is paired
    # on eligibility, before checking the observed returns in either plane.
    lines += ["", "Matched plain SGD by training period",
              "Period | Paired eligible | >=2 marked checkpoints PC1-PC2 | >=2 marked checkpoints PC2-PC3 | Both | "
              "All PC2-PC3 epochs | Measured | Endpoint"]
    periods = []
    for lo, hi in PERIODS:
        paired_keys = {k for k in eligible if lo <= int(k[1]) <= hi}
        sample = [r for r in plain if lo <= int(r["epoch"]) <= hi]
        assert len(sample) == 5 * (hi - lo + 1)
        periods.append((f"{lo}-{hi}", paired_keys, sample))
    periods.append(("Pooled", eligible, plain))
    for label, paired_keys, sample in periods:
        counts = (len(paired_keys), *hits(paired_keys, "every_multiple"),
                  len(sample), *total(sample, "every", "endpoint"))
        lines.append(" | ".join(map(str, (label, *counts))))

    # Check that the same epochs succeed even under the three-update, 1% rule.
    assert all(bool(r["every"]) == (r["best_every_three"] > .01) for r in plain)
    strong = sum(r["best_every_three"] > .01 for r in plain)
    certified = [r["best_endpoint"] for r in plain if r["endpoint"]]
    lines += ["", "Matched plain SGD, PC2-PC3",
              f"Measured fall in weight distance >1% relative to every marked checkpoint on a segment of >=3 updates = {strong} epochs",
              f"Median best bound from the endpoint test among {len(certified)} certified epochs = {np.median(certified):.2%}",
              "", "Minimum residual divided by threshold for each plot's strongest loop",
              "Group | Projection | Plots | Minimum | Maximum"]
    for group, plane in ((PLAIN, "23"), ("momentum", "23"), ("GAN", "12")):
        ratios = [r["residual_ratio"] for r in select(group, plane)]
        lines.append(f"{group} | {plane} | {len(ratios)} | {min(ratios):.2f} | {max(ratios):.2f}")

    lines += ["", "Cycle bounds at 95% explained variance from v1.5.0 plot_results.csv, verified from distances",
              "Group | All epochs | Positive | Median over all epochs"]
    for group in (CONTROL, PLAIN):
        gamma = np.array([r["cycle_from_release"] for r in select(group, "95")])
        assert len(gamma) == 205
        lines.append(f"{group} | {len(gamma)} | {sum(gamma > TOL)} | {np.median(gamma):.2%}")
    lines += ["", *classifier_census(package)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="extracted trajectory_returns directory from v1.5.0")
    parser.add_argument("--csv", type=Path, help="optional output CSV with one row per plot")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without optimisation to enable numerical checks.")
    package = args.release.resolve()
    comparisons = package / "comparisons"
    if not all((comparisons / p).is_file() for p in ("cycle_checks.py", "segment_checks.py", "plot_results.csv")):
        parser.error("Expected the extracted trajectory_returns directory from v1.5.0.")
    sys.path.insert(0, str(comparisons))
    import cycle_checks as release

    assert release.TOL == TOL
    with (comparisons / "plot_results.csv").open(newline="") as f:
        refs = {tuple(r[k] for k in KEY): r for r in csv.DictReader(f)}
    rows = [measure(key, D, scores, release, refs[key])
            for key, D, scores in observations(package, release)]
    assert len(rows) == len(refs) == 2465
    assert {tuple(r[k] for k in KEY) for r in rows} == refs.keys()

    output = report(rows, package)
    print(output)
    expected = Path(__file__).with_name("expected.txt")
    if output != expected.read_text(encoding="utf-8").rstrip():
        raise SystemExit("A comparison differs from expected.txt.")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
