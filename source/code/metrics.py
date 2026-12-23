"""Distances and persistence summaries shared by the geometric checks."""
from pathlib import Path
import csv
import numpy as np
from scipy.linalg import eigh, solve
from scipy.spatial.distance import pdist, squareform
from gudhi._ripser_ext import _full

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
TABLES = PROJECT / "tables"
OUT = PROJECT / "work"


def anchored(g):
    """D(i,j)^2 is the sum of G[i:j,i:j]. Accumulate outward for short lags."""
    n = len(g)
    end = np.zeros(n, dtype=np.longdouble)
    d = np.zeros((n + 1, n + 1))
    for i in range(n - 1, -1, -1):
        end[i] = g[i, i]
        end[i + 1 :] += 2 * g[i, i + 1 :]
        d[i, i + 1 :] = np.sqrt(np.maximum(0, np.cumsum(end[i:])))
    return d + d.T


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def write(path, records):
    count=0
    with open(path,'w',newline='') as f:
        for r in records:
            if not count:
                writer=csv.DictWriter(f,fieldnames=list(r))
                writer.writeheader()
            writer.writerow(r)
            count+=1
    print(path.name,count,flush=True)

def dist(x):
    return squareform(pdist(x))

def gram(d):
    a=-.5*d**2
    b=a.mean(0)
    return a-b[:,None]-b[None,:]+b.mean()

def from_gram(g):
    d=g.diagonal()
    sq=d[:,None]+d[None,:]-(g+g.T)
    np.fill_diagonal(sq,0)
    return np.maximum(sq,0)

def bars(d):
    assert np.array_equal(d,d.T) and np.all(np.diag(d)==0)
    return _full(np.ascontiguousarray(d,dtype=float),1,np.inf,2)[1]
