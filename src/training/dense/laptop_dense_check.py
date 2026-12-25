"""Step 1. Recheck the report's numbers on the four archived dense runs. No training.

Run from rebuild/dense:
    python PATH/laptop_dense_check.py out

For each run it reads out/<run>/distances.npz (written by geometry.py: row 0 = initialisation,
rows 1..2000 = the ten saves per epoch). If that file is missing it rebuilds the weight distances
from weights.npy. Save s in the report is row s.

Prints: diameter, R* at 10 saves and at epoch ends, the leading bar's death as a share of the diameter,
the CNN-SGD values (saves 354-356, 351-355, 1969-1979) and the prediction-space values
(class probabilities on the 2,000-image panel at saves 354-356 and 351-355; report: 56.87% and 57.14%).
Writes out/scale_curve.csv: for several minimum sizes s (0 and shares of the diameter), the strongest bound
from bars whose death is at least s, and the largest relative drawdown over segments whose peak is at least s.
The sizes were chosen after seeing the data (decision D9), so label the curve that way in the paper.
"""
import sys, csv, numpy as np
from pathlib import Path

RUNS = ['mlp2_mnist__adamw', 'mlp2_mnist__sgd', 'smallcnn_cifar10__adamw', 'smallcnn_cifar10__sgd']
SHARES = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]   # minimum size as a share of the diameter

def gram_distances(W, block=8192):
    n = W.shape[0]; G = np.zeros((n, n))
    for c in range(0, W.shape[1], block):
        X = np.asarray(W[:, c:c+block], dtype=np.float64); X -= X.mean(0); G += X @ X.T
    sq = np.diag(G); D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * G, 0)); np.fill_diagonal(D, 0)
    return D

def load(run_dir):
    f = run_dir / 'distances.npz'
    if f.exists():
        z = np.load(f); return z['weight'], z['prediction']
    W = np.load(run_dir / 'weights.npy', mmap_mode='r')
    return gram_distances(W), None

def running_max(D):
    A = np.zeros_like(D)
    for i in range(len(D)): A[i, i:] = np.maximum.accumulate(D[i, i:])
    return A

def rd(D):
    A = running_max(D)
    with np.errstate(divide='ignore', invalid='ignore'):
        R = np.where(A > 0, 1 - D / A, 0.0)
    return np.triu(R, 1), A

def bars10(run_dir):
    rows = [r for r in csv.DictReader(open(run_dir / 'bars.csv'))
            if r['space'] == 'weight' and r['span'] == 'full' and r['density'] == '10']
    return np.array([[float(r['birth']), float(r['death'])] for r in rows]).reshape(-1, 2)

out = Path(sys.argv[1]); curve = []
for run in RUNS:
    Dw, Dp = load(out / run)
    D = Dw[1:, 1:]                                   # saves 1..2000, initialisation left out
    R, A = rd(D); diam = D.max()
    i, k = np.unravel_index(np.argmax(R), R.shape)
    ends = np.arange(9, 2000, 10); Re, _ = rd(D[np.ix_(ends, ends)])
    bars = bars10(out / run)
    print(f'\n{run}: diameter {diam:.6f}, bars at 10 saves: {len(bars)}')
    print(f'  R* at 10 saves {100*R[i,k]:.2f}% over saves {i+1}-{k+1}: peak {A[i,k]:.6g}, final {D[i,k]:.6g}, {k-i} saves')
    print(f'  R* at epoch ends {100*Re.max():.2f}%')
    if len(bars):
        j = np.argmax(1 - bars[:, 0] / bars[:, 1]); b, d = bars[j]
        print(f'  leading bar [{b:.6f}, {d:.6f}): bound {100*(1-b/d):.2f}%, death = {100*d/diam:.4f}% of diameter')
        Rq = np.where(A >= d, R, 0); i2, k2 = np.unravel_index(np.argmax(Rq), Rq.shape)
        print(f'  largest drawdown with peak >= that death: {100*Rq[i2,k2]:.2f}% over saves {i2+1}-{k2+1}')
    for sh in SHARES:
        s = sh * diam
        keep = bars[bars[:, 1] >= s] if len(bars) else bars
        bound = float((1 - keep[:, 0] / keep[:, 1]).max()) if len(keep) else 0.0
        direct = float(np.where(A >= s, R, 0).max())
        curve.append(dict(run=run, share_of_diameter=sh, min_size=s, bars_kept=len(keep),
                          bound_pct=100*bound, direct_max_pct=100*direct))
    if run == 'smallcnn_cifar10__sgd':
        print('  sanity: D(355,356) =', D[354, 355], '(birth 0.044394)  D(354,355) =', D[353, 354], '(death 0.052791)')
        for s, e in [(354, 356), (351, 355), (1969, 1979)]:
            print(f'  weights, saves {s}-{e}: {100*R[s-1,e-1]:.2f}%, peak {A[s-1,e-1]:.6g}, final {D[s-1,e-1]:.6g}')
        if Dp is None and (out / run / 'logits.npy').exists():   # rebuild from saved logits (saves 351..356)
            Z = np.asarray(np.load(out / run / 'logits.npy', mmap_mode='r')[350:356], dtype=np.float64)
            Z = np.exp(Z - Z.max(-1, keepdims=True)); Z /= Z.sum(-1, keepdims=True)
            Z = Z.reshape(len(Z), -1); Dsub = np.linalg.norm(Z[:, None] - Z[None], axis=2)
            Dp = np.zeros((2001, 2001)); Dp[351:357, 351:357] = Dsub
        if Dp is not None:
            P = Dp[1:, 1:]; Rp, Ap = rd(P[350:356, 350:356])
            for s, e in [(354, 356), (351, 355)]:
                print(f'  prediction, saves {s}-{e}: {100*Rp[s-351,e-351]:.2f}% (peak {Ap[s-351,e-351]:.5f})')
with open(out / 'scale_curve.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, curve[0]); w.writeheader(); w.writerows(curve)
print('\nScale curve (bound % / direct max %):')
for r in curve:
    print(f"  {r['run']:<26} size {100*r['share_of_diameter']:>5.2f}% of diameter: {r['bound_pct']:6.2f} / {r['direct_max_pct']:6.2f}  (bars kept {r['bars_kept']})")
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for a, run in zip(ax, ['mlp2_mnist__adamw', 'smallcnn_cifar10__sgd']):
        rr = [r for r in curve if r['run'] == run]; x = [max(r['share_of_diameter'], 3e-5) * 100 for r in rr]
        a.plot(x, [r['bound_pct'] for r in rr], 'o-', label='Bound from the bars')
        a.plot(x, [r['direct_max_pct'] for r in rr], 's--', label='Direct maximum')
        a.set_xscale('log'); a.set_title(run); a.set_xlabel('Minimum size (% of diameter; leftmost point = 0)')
    ax[0].set_ylabel('Relative drawdown (%)'); ax[0].legend()
    fig.tight_layout(); fig.savefig(out / 'scale_curve.png', dpi=200); print('Wrote', out / 'scale_curve.png')
except ImportError:
    pass
