"""Exploratory within-epoch PCA, checks on all qualifying segments and endpoint bounds."""
import numpy as np
from scipy.linalg import eigh
from metrics import OUT, bars, gram, dist, write
from check_intervals import EPS, cohort, transforms, intervals
from supervised import COHORT1, leading
from resnet20 import collapsed_h1
from window_data import windows


def diagram(d):
    """Verify agreement between the complete and collapsed filtrations."""
    full = bars(d)
    full = full[full[:,1] > full[:,0]]
    small = collapsed_h1(d)
    assert len(full) == len(small)
    np.testing.assert_allclose(sorted(map(tuple, full)), sorted(map(tuple, small)),
                               rtol=1e-9, atol=1e-10)
    return full


def same_pairs(d, projected, b, death):
    a, view = intervals(projected)
    i, k = np.where(np.triu((projected <= b) & (a >= death), 1))
    assert len(i) and (view[i,k] >= 1-b/death-1e-10).all()
    peaks, full = intervals(d)
    # Pythagoras gives the squared norm of the discarded endpoint difference.
    r2 = d[i,k]**2 - projected[i,k]**2
    assert r2.min() > -1e-10
    r2 = np.maximum(r2, 0)
    cert = np.maximum(0, 1-np.sqrt(b*b+r2)/death)
    measured = np.maximum(0, 1-d[i,k]/a[i,k])
    assert (cert <= measured+1e-9).all() and (measured <= full[i,k]+1e-9).all()
    for n, (s, t) in enumerate(zip(i,k,strict=True)):
        yield dict(start=s, end=t, projected_peak=a[s,t], projected_final=projected[s,t],
                   projected_pct=100*view[s,t], full_peak=peaks[s,t], full_final=d[s,t],
                   full_pct=100*full[s,t], residual=np.sqrt(r2[n]),
                   prop6_pct=100*cert[n], measured_pct=100*measured[n])


def analyse():
    records, details = [], []
    for name in COHORT1:
        for seed, epoch, d in windows(name):
            w = diagram(d)
            _, _, full_B = leading(w)
            full_best = intervals(d)[1].max()
            grid = np.rint(np.arange(11)*98/10).astype(int)
            coarse = diagram(d[np.ix_(grid, grid)])
            m = gram(d)
            eig, vec = eigh(m)
            assert eig[0] > -1e-10 and np.all(np.diff(eig[-4:]) > 1e-12)
            coords = vec[:,-3:] * np.sqrt(eig[-3:])
            for plane, cols in (("PC12",[2,1]), ("PC23",[1,0])):
                tags = dict(seed=seed, epoch=epoch, plane=plane)
                p = dist(coords[:,cols])
                z = diagram(p)
                b, death, B = leading(z)
                direct = intervals(p)[1].max()
                G, H = B-full_best, direct-full_best
                assert G <= H+1e-10
                assert not len(z) or B > EPS  # Whenever a bar exists, the largest bound exceeds the tolerance in these data.
                row = dict(**tags, coarse_bars=len(coarse), weight_bars=len(w),
                           full_B_pct=100*full_B, full_best_pct=100*full_best,
                           variance_pct=100*eig[-3:][cols].sum()/np.trace(m),
                           projected_bars=len(z), birth=b, death=death, B_pct=100*B,
                           projected_best_pct=100*direct, G_pp=100*G, H_pp=100*H,
                           eligible=0, full_on_best_pct="", shortfall_pp="", prop6_best_pct="",
                           all_below="", missed_G="", missed_both="")
                if len(z):
                    pairs = list(same_pairs(d,p,b,death))
                    details.extend(dict(**tags, **r) for r in pairs)
                    best = max(x["full_pct"] for x in pairs)
                    shortfall = 100*B-best
                    fail = shortfall > 100*EPS
                    assert G <= EPS or fail
                    row.update(eligible=len(pairs), full_on_best_pct=best,
                               shortfall_pp=shortfall,
                               prop6_best_pct=max(x["prop6_pct"] for x in pairs),
                               all_below=int(fail), missed_G=int(fail and G<=EPS),
                               missed_both=int(fail and H<=EPS and G<=EPS))
                records.append(row)
    assert len(records) == 410
    write(OUT/"per_update.csv", records)
    write(OUT/"update_pairs.csv", details)
    groups = []
    for plane in ("PC12","PC23"):
        for s in [*range(171301,171306), "all"]:
            group = [r for r in records if r["plane"] == plane and s in ("all", r["seed"])]
            present = [r for r in group if r["eligible"]]
            groups.append(dict(plane=plane, seed=s, windows=len(group), with_bar=len(present),
                               G_above=sum(x["G_pp"] > 100*EPS for x in present),
                               all_below=sum(x["all_below"] for x in present),
                               missed_G=sum(x["missed_G"] for x in present),
                               missed_both=sum(x["missed_both"] for x in present),
                               prop6_positive=sum(x["prop6_best_pct"]>0 for x in present)))
    write(OUT/"update_summary.csv", groups)


def epoch_end():
    """Recompute the bound in Theorem 2 using exact endpoint residuals for each qualifying segment."""
    items = []
    for name, d in cohort():
        for plane, view in transforms(d):
            scale = view.max()
            b, death, B = leading(bars(view/scale))
            if B <= EPS:
                continue
            # Use the original edges to preserve equality at the thresholds.
            i,j = np.unravel_index(np.abs(view/scale-b).argmin(), view.shape)
            k,l = np.unravel_index(np.abs(view/scale-death).argmin(), view.shape)
            data = list(same_pairs(d, view, view[i,j], view[k,l]))
            items.append(dict(run=name, plane=plane, B_pct=100*B, eligible=len(data),
                              min_ratio=min(x["residual"] for x in data)/np.sqrt(view[k,l]**2-view[i,j]**2),
                              full_best_pct=max(x["full_pct"] for x in data),
                              prop6_best_pct=max(x["prop6_pct"] for x in data),
                              measured_best_pct=max(x["measured_pct"] for x in data)))
    assert len(items) == 44
    write(OUT/"endpoint_bounds.csv", items)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    analyse()
    epoch_end()
