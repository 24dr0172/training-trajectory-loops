"""Exploratory short-segment and projection analyses of the simulated controls. The protocol specifies the primary comparisons."""
import numpy as np
from scipy.spatial.distance import pdist, squareform
from resnet20 import collapsed_h1, pca
from supervised import leading


def extra(d, peak, bars, source):
    """Use the same distance matrix, before discarding the simulated path."""
    name = source["process"]
    # Two or three checkpoint intervals cover the 19--30 updates on segments qualifying for each CNN’s maximally persistent weight bar.
    short = [100 * (1 - np.diag(d, lag) / np.diag(peak, lag)) for lag in (2, 3)]
    row = {k: source[k] for k in ("seed", "process", "replicate")}
    row.update(step_pct=100*source["median_step"]/source["diameter"],
               first_gaps="", first_peak="", qualifying="", short_pairs="",
               triple_positive=int(np.sum(short[0] > 1e-6)),
               triple_max_pct=short[0].max(), four_max_pct=short[1].max(),
               short_max_pct=max(z.max() for z in short),
               pc23_variance_pct="", pc23_bars="", pc23_B_pct="", pc23_G_pp="")
    if len(bars):
        b, death, B = leading(bars)
        i, k = np.where((d <= b) & (peak >= death))
        assert len(i) and (k > i+1).all()
        assert (i[0]+1, k[0]+1) == (source["start"], source["end"])
        assert np.all(1-d[i,k]/peak[i,k] >= B-1e-12)
        count = int(np.sum(k-i <= 3))
        if count:
            assert 100*B <= row["short_max_pct"]+1e-9
        row.update(first_gaps=k[0]-i[0], first_peak=peak[i[0],k[0]],
                   qualifying=len(i), short_pairs=count)
    # The five CNN projections are already produced independently by cnn_checks.py.
    if name in ("quadratic", "walk"):
        scores, ratios = pca(d)
        plane = squareform(pdist(scores[:, 1:3]))
        z = collapsed_h1(plane)
        _, _, bound = leading(z)
        row.update(pc23_variance_pct=100*ratios[1:3].sum(), pc23_bars=len(z),
                   pc23_B_pct=100*bound, pc23_G_pp=100*bound-source["direct_pct"])
    # Reuse the complete bar lists before releasing the full distance matrices.
    cutoff=.01*d.max()
    keep=bars[bars[:,1]>=cutoff]
    filtered=leading(keep)[2] if len(keep) else 0.
    screen=dict(seed=source['seed'], process=name, replicate=source['replicate'],
                weight_bars=len(keep),weight_bound=filtered,plot_bars='',plot_bound='',gap='')
    if name in ('quadratic','walk'):
        retained=z[z[:,1]>=.01*plane.max()]
        B=leading(retained)[2] if len(retained) else 0.
        screen.update(plot_bars=len(retained),plot_bound=B,gap=int(B-source['direct_pct']/100>1e-6))
    row['scale_screen']=screen
    return row
