"""Summarise both projections on all 45 runs, before rounding."""
from statistics import median
from metrics import rows, write, OUT


def planes(records):
    valid = {x["name"] for x in records}
    assert len(valid) == 45
    for method in ("PC12", "PC23"):
        chosen = [x for x in records if x["name"] in valid and x["method"] == method]
        assert len(chosen) == len(valid) and all(x["status"] == "ok" for x in chosen)
        g = [float(x["gap_pp"]) for x in chosen]
        h = [float(x["direct_pp"]) for x in chosen]
        yield dict(method=method, runs=len(valid),
                   B_above_tolerance=sum(int(x["nontrivial"]) for x in chosen),
                   gap=sum(int(x["gap"]) for x in chosen),
                   direct=sum(int(x["direct"]) for x in chosen),
                   median_G_pp=median(g), min_G_pp=min(g), max_G_pp=max(g), median_H_pp=median(h))


if __name__ == "__main__":
    write(OUT / "common.csv", planes(rows(OUT / "intervals.csv")))
