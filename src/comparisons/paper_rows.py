"""Export rows of Tables 1, 2, 3 and D.1 from observations.csv and plot_results.csv.

    python -B comparisons/paper_rows.py work/paper
"""
import argparse
import csv
from pathlib import Path
from statistics import median

PLAIN, CONTROL, UNMATCHED = "plain 0.01", "plain 0.10", "unmatched 0.01"
TOL = 1e-6


def read_plots(path):
    plots = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            key = tuple(record[field] for field in ("group", "seed", "epoch", "plane"))
            if key in plots:
                raise ValueError(f"Duplicate plot {key} in {path}")
            plots[key] = record
    return plots


def tex(*fields):
    return " & ".join(map(str, fields)) + r"\\"


def count(rows, *fields):
    return [sum(int(row[field]) for row in rows) for field in fields]


def returns(plots):
    """Table 1 counts each eligible plot at most once per outcome."""
    for group, plane, label in (
        ("momentum", "23", "Momentum 0.90, rate 0.01"),
        (CONTROL, "23", "Plain SGD, rate 0.10"),
        (PLAIN, "23", "Plain SGD, rate 0.01"),
        ("momentum", "12", "Momentum 0.90, rate 0.01"),
        (CONTROL, "12", "Plain SGD, rate 0.10"),
        (PLAIN, "12", "Plain SGD, rate 0.01"),
        ("GAN", "12", "Adversarial game"),
    ):
        subset = [r for (g, _, _, p), r in plots.items() if g == group and p == plane]
        if len(subset) != (5 if group == "GAN" else 205):
            raise ValueError(f"Incomplete sample for {group}, {plane}")
        valid = [r for r in subset if int(r["loop"])]
        if not valid:
            # No retained loop means there are no qualifying segments to check.
            yield tex(label, f"PC{plane[0]}--PC{plane[1]}", f"0/{len(subset)}",
                      "---", "---", "---", "---")
            continue
        bounds = [float(r["B_pct"]) for r in valid]
        yield tex(label, f"PC{plane[0]}--PC{plane[1]}", f"{len(valid)}/{len(subset)}",
                  f"{min(bounds):.2f}--{max(bounds):.2f}",
                  *count(valid, "residual", "endpoint", "every"))


def paired(plots):
    """Table 2 pairs the two planes on seed and epoch before filtering for success."""
    planes = [{(s, e): r for (g, s, e, p), r in plots.items()
               if g == PLAIN and p == plane and int(r["loop"])} for plane in ("12", "23")]
    common = planes[0].keys() & planes[1].keys()
    eligible = {k for k in common if all(int(p[k]["eligible_multiple"]) for p in planes)}

    def comparison(label, keys, field):
        a, b = [{k for k in keys if int(p[k][field])} for p in planes]
        rule = "At least one" if field == "every" else "At least two"
        return tex(label, rule, len(keys), len(a), len(b), len(a & b))

    yield comparison("Loop in both planes", common, "every")
    yield comparison("Two or more possible in both", eligible, "every")
    yield comparison("Same epochs", eligible, "every_multiple")
    for lo, hi in ((55, 75), (91, 110)):
        sample = {k for k in eligible if lo <= int(k[1]) <= hi}
        yield comparison(rf"\quad Epochs {lo}--{hi}", sample, "every_multiple")


def projection(plots, cycles):
    """Table 3 gives positive epoch counts and median weight-distance queries."""
    for group, label in ((PLAIN, "Matched, rate 0.01"), (CONTROL, "Control, rate 0.10"),
                         (UNMATCHED, "Unmatched, rate 0.01")):
        keys = [k for k in plots if k[0] == group and k[3] == "95"]
        if len(keys) != 205 or any(not int(plots[k]["loop"]) for k in keys):
            raise ValueError(f"Missing 95% projection results for {group}")
        # All three conditions in training order use one weight pair per segment.
        costs = median(int(cycles[k]["pairs"]) for k in keys)
        counts = count([plots[k] for k in keys], "residual", "endpoint", "peak")
        cells = [f"{n} ({costs})" for n in counts]
        for bound, queries in (("gamma", "queries"), ("subset_PH", "subset_pairs")):
            n = sum(float(cycles[k][bound]) > TOL for k in keys)
            costs = median(int(cycles[k][queries]) for k in keys)
            cells.append(f"{n} ({costs})")
        yield tex(label, *cells)


def by_seed(plots):
    """Table D.1 includes all matched plain PC2--PC3 epochs."""
    rows = [r for (g, _, _, p), r in plots.items() if g == PLAIN and p == "23"]
    fields = ("endpoint", "every", "endpoint_multiple", "every_multiple")
    for seed in sorted({r["seed"] for r in rows}, key=int):
        subset = [r for r in rows if r["seed"] == seed]
        if len(subset) != 41:
            raise ValueError(f"Expected 41 epochs for seed {seed}")
        yield tex(seed, *count(subset, *fields))
    yield r"\midrule"
    yield tex("All seeds", *count(rows, *fields))


def export(folder):
    plots = read_plots(folder / "observations.csv")
    cycles = read_plots(folder / "plot_results.csv")
    if len(plots) != 4*205*3 + 5 or plots.keys() != cycles.keys():
        raise ValueError("Expected the same 2,465 plots in both CSV files")
    for k, r in plots.items():
        if r["qualifying_segments"] != cycles[k]["pairs"]:
            raise ValueError(f"Inconsistent qualifying segment counts for {k}")
    tables = folder / "tables"
    tables.mkdir(exist_ok=True)
    for name, rows in (("returns", returns(plots)), ("paired", paired(plots)),
                       ("projection", projection(plots, cycles)), ("by_seed", by_seed(plots))):
        lines = list(rows)
        (tables / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}.tex generated from plot records ({sum('&' in s for s in lines)} rows).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory containing both CSV files")
    export(parser.parse_args().folder)
