"""Duration matching without looking at logits. All scheduled indices start at one."""
from collections import Counter
import numpy as np
from scipy.spatial.distance import squareform
from metrics import DATA, OUT, rows, write
from supervised import COHORT1

TIMES = np.array([98*e+round(98*j/10) for e in range(200) for j in range(1,11)])


def select(seed, d, source):
    """Top weight drops, preserving the number of intervals per exact duration."""
    selected = [r for r in rows(source/"cnn_pairs.csv") if int(r["seed"]) == seed]
    originals = {(int(r["start"]),int(r["end"])) for r in selected}
    requested = Counter(int(r["updates"]) for r in selected)
    assert set(requested) <= {19,20,30}
    for length, count in sorted(requested.items()):
        starts = np.arange(len(TIMES))
        ends = np.searchsorted(TIMES, TIMES+length)
        ok = ends < len(TIMES)
        i, k = starts[ok], ends[ok]
        exact = TIMES[k]-TIMES[i] == length
        i, k = i[exact], k[exact]
        assert (k-i == (3 if length==30 else 2)).all() and len(i) >= count
        peak = np.maximum.reduce([d[i, i+j] for j in range(1,int(k[0]-i[0])+1)])
        draw = 1-d[i,k]/peak
        for rank, n in enumerate(np.argsort(-draw, kind="stable")[:count], 1):
            pair = (i[n]+1,k[n]+1)
            yield dict(seed=seed, updates=length, rank=rank, start=pair[0], end=pair[1],
                       weight_pct=100*draw[n], also_eligible=int(pair in originals))


def distances(name):
    return squareform(np.load(DATA/"dense"/(name+".npy")))[1:,1:]


def main():
    scans = []
    controls = []
    for name in COHORT1:
        seed = int(name[-6:])
        d = distances(name)
        controls.extend(select(seed, d, OUT))
        pc, = [a for a in rows(OUT/"cnn_planes.csv") if int(a["seed"]) == seed and
               a["rate"] == "10" and a["plane"] == "PC23"]
        assert int(pc["eligible"]) == 1
        gap = int(pc["best_eligible_end"])-int(pc["best_eligible_start"])
        peak = np.maximum.accumulate(np.triu(d), axis=1)
        i,k = np.where(peak>d)
        scans.append(dict(seed=seed, pc23_gaps=gap, equal_length_intervals=len(d)-gap,
                          positive_at_length=int(np.sum(k-i==gap)), longest_drop_gaps=max(k-i),
                          largest_peak_with_drop_pct=100*max(peak[i,k])/d.max()))
    write(OUT/"length_checks.csv", scans)
    write(OUT/"matched_selection.csv", controls)


if __name__ == "__main__":
    main()
