"""Exhaustive small dissimilarity checks, independent of the module proof."""
from itertools import combinations, product
from collections import Counter
import numpy as np
from metrics import bars, OUT, write


def diagram(d):
    """Reduce boundary columns over F2, including faces before cofaces on ties."""
    cells = []
    for size in (1,2,3):
        for face in combinations(range(len(d)),size):
            weight = max((int(d[i,j]) for i,j in combinations(face,2)), default=0)
            cells.append((weight, size, face))
    cells.sort()
    index = {face:i for i,(_,_,face) in enumerate(cells)}
    pivots = {}
    pairs = []
    for t,size,face in cells:
        if size == 1:
            continue
        col = sum(1<<index[x] for x in combinations(face,size-1))
        while col:
            pivot = col.bit_length()-1
            if pivot in pivots:
                col ^= pivots[pivot]
                continue
            pivots[pivot] = col
            if size == 3 and cells[pivot][0] < t:
                pairs.append((cells[pivot][0],t))
            break
    return sorted(pairs)


def verify(d):
    z = diagram(d)
    assert z == sorted(map(tuple,bars(d)))
    segments = [(int(d[i,k]),int(max(d[i,i:k+1])))
                for i,k in combinations(range(len(d)),2)]
    # Distinct positions in this list mean distinct index pairs, even for ties.
    choices = [{h for h,(e,p) in enumerate(segments) if e<=b<death<=p}
               for b,death in z]
    assert any(len(set(assignment))==len(z) for assignment in product(*choices))
    # At each distinct lower bound verify the count by integer cross-products.
    for b,death in z:
        count = sum(c*death <= b*t for c,t in z)
        assert count <= sum(p>0 and e*death<=b*p for e,p in segments)
    return z


def exhaustive(n, levels):
    c = Counter()
    d = np.zeros((n,n), dtype=int)
    upper = np.triu_indices(n,1)
    for values in product(range(levels),repeat=len(upper[0])):
        d[upper] = values
        d[upper[::-1]] = values
        z = verify(d)
        c['cases'] += 1
        c['empty'] += not z
        c['repeated'] += len(set(z)) < len(z)
        c['zero_birth'] += any(b==0 for b,_ in z)
        c['different'] += len(set(z))>1
        c['largest'] = max(c['largest'],len(z))
    assert c['cases']==levels**(n*(n-1)//2)
    return dict(points=n,levels=levels,**c)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    OUT.mkdir(exist_ok=True)
    write(OUT/"matching_checks.csv",[exhaustive(5,3),exhaustive(6,2)])
