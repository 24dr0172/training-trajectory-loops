"""Construct a representative cycle and check which qualifying edges it contains."""
from collections import deque
from itertools import combinations
import numpy as np
from scipy.sparse.csgraph import connected_components
from metrics import OUT, rows, write
from scheduled_checks import distances
from supervised import COHORT1


def edges(triple):
    return set(combinations(sorted(triple), 2))


def shortest_path(g, start, end):
    """BFS before the last birth edge, break ties by increasing checkpoint index."""
    pred, queue = {start: None}, deque([start])
    while queue and end not in pred:
        u = queue.popleft()
        for v in np.flatnonzero(g[u]):
            if v not in pred:
                pred[v] = u
                queue.append(v)
    path = [end]
    while path[-1] != start:
        path.append(pred[path[-1]])
    return path[::-1]+[start]


def parity(d, path, death):
    # A triangle touching u uses two incident edges to the same link component.
    for j, u in enumerate(path[:-1]):
        left, right = path[j-1] if j else path[-2], path[j+1]
        near = np.flatnonzero((d[u] < death) & (d[u] > 0))
        _, group = connected_components(d[np.ix_(near,near)] < death, directed=False)
        label = dict(zip(near,group,strict=True))
        if label[left] != label[right]:
            take = group == label[min(left,right)]
            assert np.all(d[np.ix_(near[take],near[~take])] >= death)
            return u, near[take]
    raise ValueError("The parity check could not verify that the cycle survives to the chosen scale.")


def filling(d, path, death, cycle):
    # Eliminate triangle boundaries on these vertices over F_2, retaining a chain.
    basis = {}
    for tri in combinations(range(min(path),max(path)+1), 3):
        column = edges(tri)
        if any(d[x] > death for x in column):
            continue
        chain = {tri}
        while column:
            pivot = max(column)
            if pivot not in basis:
                basis[pivot] = column,chain
                break
            base, used = basis[pivot]
            column ^= base
            chain ^= used
    column, result = cycle.copy(), set()
    while column:
        base, used = basis[max(column)]
        column ^= base
        result ^= used
    boundary = set()
    for tri in result:
        assert all(d[x] <= death for x in edges(tri))
        boundary ^= edges(tri)
    assert boundary == cycle and result
    return sorted(result)


def indices(values):
    return " ".join(str(n+1) for n in values)


def main():
    details, witnesses = [], []
    for name in COHORT1:
        seed = name[-6:]
        d = distances(name)
        bar, = [w for w in rows(OUT/"weight_bars.csv") if w["seed"] == seed and w["bar"] == "1"]
        b, t = float(bar["birth"]), float(bar["death"])
        (i,k), = np.argwhere(np.triu(d==b,1))
        path = shortest_path(d<b,i,k)
        cycle = {tuple(sorted((a,z))) for a,z in zip(path,path[1:])}
        assert len(path)-1 == len(cycle) >= 4 and max(d[x] for x in cycle) == b < t
        assert set(np.flatnonzero((d[i]<=b)&(d[k]<=b))) == {i,k}
        u, part = parity(d,path,t)
        fill = filling(d,path,t,cycle)
        _, comp = connected_components(d<=b,directed=False)
        # Determine the representative's qualifying edges before reading predictions.
        chosen = [(a,z) for a,z in cycle if d[a,a:z+1].max() >= t]
        assert len(chosen) == 1
        panel = [w for w in rows(OUT/"panel_intervals.csv") if w["seed"] == seed]
        for w in panel:
            if w["kind"] != "lead":
                continue
            a, z = int(w["start"])-1, int(w["end"])-1
            assert d[a,z] <= b and d[a,a:z+1].max() >= t and comp[a] == comp[z]
            neighbours = [float(x["prediction_pct"]) for x in panel if x["kind"]=="nearby"
                          and int(x["anchor_start"])==a+1]
            assert len(neighbours) == 10
            row = dict(seed=seed, start=a+1, end=z+1, birth_component=int(comp[a]==comp[i]),
                       on_cycle=int((a,z) in chosen), prediction_pct=float(w["prediction_pct"]),
                       nearby_median_pct=np.median(neighbours))
            details.append(row)
            if row["on_cycle"]:
                assert row["birth_component"] and row["prediction_pct"] > row["nearby_median_pct"]
                witnesses.append(dict(**row, birth=b, death=t, birth_edge=indices([i,k]),
                                      cycle=indices(path), parity_vertex=u+1,
                                      link_part=indices(part), filling=" | ".join(map(indices,fill))))
    assert len(details)==11 and len(witnesses)==5
    write(OUT/"cycle_membership.csv", details)
    write(OUT/"cycle_certificates.csv", witnesses)


if __name__ == "__main__":
    main()
