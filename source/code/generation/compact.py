"""Turn newly generated weight records into compact arrays in a separate directory."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import anchored
import numpy as np
from scipy.spatial.distance import squareform


def step_gram(x):
    gram = np.zeros((len(x) - 1, len(x) - 1), dtype=float)
    for j in range(0, x.shape[1], 8192):
        steps = np.diff(np.asarray(x[:, j : j + 8192], dtype=float), axis=0)
        gram += steps @ steps.T
    return gram


def rebuild(p):
    # Float64 increment Gram plus anchored long-double accumulation.
    d = anchored(step_gram(p))
    assert np.isfinite(d).all() and np.all(np.diag(d,1)>0)
    # Direct coordinate checks include late, very small displacements.
    for i,k in [(0,1),(0,1999),(3,195),(999,1000),(1989,1999),(1998,1999)]:
        np.testing.assert_allclose(d[i,k], np.linalg.norm(p[i].astype(float)-p[k]),
                                   rtol=1e-9, atol=1e-11)
    return squareform(d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    matrix = np.load(args.weights, mmap_mode="r", allow_pickle=False)
    if matrix.ndim != 2 or len(matrix) not in (200, 2000):
        parser.error("Expected 200 or 2,000 rows of parameters.")
    if len(matrix) == 200:
        output = args.destination / "cohort" / (args.weights.stem + "__stepgram.npy")
        values = step_gram(matrix)
    else:
        output = args.destination / "resnet20" / args.weights.parent.name / "distances.npy"
        values = rebuild(matrix)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite training measurements")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as f:
        np.save(f, values, allow_pickle=False)
    print(output)


if __name__ == "__main__":
    main()
