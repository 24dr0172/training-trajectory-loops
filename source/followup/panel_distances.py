"""Distances between predictions for the optional fixed-panel analyses."""
import numpy as np
from scipy.special import softmax


def distances(logits):
    """Euclidean distances between concatenated probability vectors / sqrt(2000)."""
    n = len(logits)
    assert logits.shape == (n, 2000, 10) and np.isfinite(logits).all()
    probabilities = softmax(logits.astype(float), axis=-1).reshape(n, 20000)
    result = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        delta = probabilities[i+1:] - probabilities[i]
        result[i, i+1:] = np.linalg.norm(delta, axis=1) / np.sqrt(2000)
        result[i+1:, i] = result[i, i+1:]
    return result


def save_window(path, D, keep, logits):
    panel = distances(logits)
    extra = {}
    if len(D) == 200 and 199 in keep:
        # Independently cross-check this panel row against the final-model archive.
        import hashlib
        row = logits[np.flatnonzero(keep == 199)[0]]
        extra['final_sha256'] = hashlib.sha256(row.tobytes()).hexdigest()
    np.savez(path, D=D, keep=keep, panel=panel, **extra)


def add_panel(pairs, steps, keep, panel):
    """Compute each drawdown from all intermediate distances on its segment."""
    assert panel.shape == (len(keep), len(keep))
    assert np.isfinite(panel).all() and (panel >= 0).all()
    np.testing.assert_array_equal(panel, panel.T)
    assert (panel.diagonal() == 0).all()
    positions = {int(steps[j]): i for i, j in enumerate(keep)}
    for row in pairs:
        ids = [positions[k] for k in range(int(row['start']), int(row['end'])+1)]
        curve = panel[ids[0], ids]
        peak = curve.max()
        if peak > 0:
            row['panel'] = 1 - curve[-1] / peak
