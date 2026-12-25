"""Finite Euclidean clouds, chronological bounds and complete Vietoris–Rips H1 over F2."""

import csv
from pathlib import Path

import numpy as np
from gudhi._ripser_ext import _full
from ripser import ripser
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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


def step_gram(x):
    gram = np.zeros((len(x) - 1, len(x) - 1), dtype=float)
    for j in range(0, x.shape[1], 8192):
        steps = np.diff(np.asarray(x[:, j : j + 8192], dtype=float), axis=0)
        gram += steps @ steps.T
    return gram


def prediction(z):
    x = softmax(z.astype(float), axis=-1).reshape(len(z), -1)
    return anchored(step_gram(x)) / np.sqrt(z.shape[1])


def h1(d, single=False):
    if not np.isfinite(d).all() or not np.allclose(d, d.T, atol=1e-12, rtol=0):
        raise ValueError("Expected a finite symmetric distance matrix")
    if single:
        bars = ripser(d, distance_matrix=True, maxdim=1)["dgms"][1].astype(float)
    else:
        bars = _full(np.ascontiguousarray(d, dtype=float), 1, float("inf"), 2)[1]
    if not np.isfinite(bars).all():
        raise ValueError("Unexpected infinite H1 lifetime")
    return bars[bars[:, 1] > bars[:, 0]]


def normalized(d, bars):
    longest = np.diff(bars, axis=1).max(initial=0.0)
    return longest / np.median(d[np.triu_indices(len(d), 1)])


def delta(d):
    """Maximum violation of interval inclusion, and its outer endpoints."""
    up = np.triu(d, 1)
    envelope = np.maximum.accumulate(np.maximum.accumulate(up[::-1], axis=0)[::-1], axis=1)
    excess = np.triu(envelope - d, 1)
    i, j = np.unravel_index(excess.argmax(), d.shape)
    return float(excess[i, j]), i, j


def span(d, pair, indices):
    """Temporal proxy based on unique lengths of two critical edges."""
    ends = []
    for value in pair:
        a, _ = np.nonzero(np.abs(d - value) <= 1e-13 * max(1, abs(value)))
        if len(a) != 2:
            raise ValueError(f"Nonunique critical distance {value}")
        ends.extend(a)
    i, j = min(ends), max(ends)
    recovery = 1 - d[i, j] / d[i, i : j + 1].max()
    local, s, t = delta(d[i : j + 1, i : j + 1])
    return indices[i], indices[j], recovery, local, indices[i + t] - indices[i + s]
