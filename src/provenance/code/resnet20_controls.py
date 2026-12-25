"""Paired synthetic controls for the proposed recovery-gap test. No training."""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from gudhi._ripser_ext import _full
from ripser import ripser


def distances(x):
    return squareform(pdist(x))


def project(x):
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return u[:, :2] * s[:2]


def bars(d):
    # Compare double-precision Rips persistence with an independent backend.
    h = _full(np.ascontiguousarray(d), 1, np.inf, 2)[1]
    other = ripser(d, distance_matrix=True, maxdim=1, coeff=2)["dgms"][1]
    np.testing.assert_allclose(h[h[:, 0].argsort()], other[other[:, 0].argsort()],
                               atol=1e-6, rtol=1e-6)
    return h


def best(d):
    return max(1 - d[i, k] / d[i, i:k+1].max()
               for i in range(len(d)) for k in range(i+1, len(d))
               if d[i, i:k+1].max() > 0)


def compare(x):
    d = distances(x)
    p = distances(project(x))
    full, plot = bars(d), bars(p)
    bound = max((1 - b / death for b, death in plot if b > 0), default=0.)
    original = best(d)
    assert bound <= best(p) + 1e-10
    return len(full), len(plot), bound, original, bound - original


def main():
    t = np.arange(8) * np.pi / 4
    height = np.zeros(8)
    height[0], height[-1] = 1.7, -1.7
    positive = np.column_stack((np.cos(t), np.sin(t), height))
    # The two records have the same number of coordinates and the same PCA plot.
    negative = np.column_stack((project(positive), np.zeros(8)))
    np.testing.assert_allclose(distances(project(positive)),
                               distances(project(negative)), atol=1e-12)
    for label, x, expected in [
        ("Positive", positive, (0, 1, .252163374085, .157548673201)),
        ("Negative", negative, (1, 1, .252163374085, .402025577236)),
    ]:
        full, plot, bound, original, gap = compare(x)
        np.testing.assert_allclose((full, plot, bound, original), expected, atol=1e-9)
        assert (gap > 1e-6) == (label == "Positive")
        print(f"{label}: full bars {full}, plotted bars {plot}, "
              f"bound {bound:.2%}, best full {original:.2%}, gap {100*gap:+.2f} pp")


if __name__ == "__main__":
    main()
