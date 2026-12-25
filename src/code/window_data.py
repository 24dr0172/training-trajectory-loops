"""Package only weight distances from the complete auxiliary CNN epochs."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import squareform
from metrics import DATA, PROJECT
from supervised import COHORT1, validate_log

EPOCHS = list(range(55, 76)) + list(range(91, 111))


def pack(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for name in COHORT1:
        folder = root / "new_cnn" / name
        meta = validate_log(name)
        assert meta["targets"] == EPOCHS
        distances = []
        for epoch in EPOCHS:
            with np.load(folder / f"epoch{epoch}.npz", allow_pickle=False) as w:
                d = w["weight"]
            assert d.dtype == np.float64 and d.shape == (99, 99)
            distances.append(squareform(d, checks=True))
        np.savez_compressed(dest / f"{meta['seed']}.npz",
                            epochs=np.asarray(EPOCHS), distances=np.stack(distances))
        print(name, "stored", len(distances), "epochs")


def windows(name):
    meta = validate_log(name)
    seed = meta["seed"]
    slots = [0, *meta["steps"]]
    scheduled = squareform(np.load(DATA / "dense" / (name + ".npy")))
    with np.load(PROJECT / "provenance/supervised" / (name + ".npz")) as u:
        norms = u["norms"]
    with np.load(DATA / "windows" / f"{seed}.npz") as u:
        assert list(u["epochs"]) == meta["targets"] == EPOCHS
        packed = u["distances"]
    assert packed.shape == (41, 4851) and packed.dtype == np.float64
    assert np.isfinite(packed).all() and packed.min() > 0
    for epoch, triangle in zip(EPOCHS, packed, strict=True):
        d = squareform(triangle)
        start = 10*(epoch-1)
        np.testing.assert_allclose(d[np.ix_(slots,slots)],
                                   scheduled[start:start+11, start:start+11],
                                   rtol=1e-8, atol=2e-10)
        np.testing.assert_allclose(np.diag(d, 1), norms[epoch-1], rtol=5e-5, atol=1e-7)
        yield seed, epoch, d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path, help="Root of the optional raw archive")
    ap.add_argument("destination", type=Path, help="Scratch output directory")
    args = ap.parse_args()
    pack(args.raw, args.destination)
