"""Apply both residual bounds to the strongest projected bar."""
import numpy as np
from minmax import measure, verify
from metrics import OUT, write, dist

def compare(path):
    centered = path-path.mean(axis=0)
    axes = np.linalg.svd(centered,full_matrices=False)[2][:2]
    plane = centered@axes.T
    residual = np.linalg.norm(centered-plane@axes,axis=1)
    row = measure(plane)
    verify(plane,row)
    b,d = row['birth'],row['death']
    def transfer(r):
        return max(0,1-np.hypot(b,r)/d) if d else 0
    i,k = row['start'],row['end']
    distances = np.linalg.norm(path[i:k+1]-path[i],axis=1)
    # The pair with largest drawdown may not qualify for the selected bar. Check every qualifying segment.
    projected = dist(plane)
    peak = np.maximum.accumulate(np.triu(projected),axis=1)
    eligible = np.triu((projected<=b)&(peak>=d),1)
    assert d>b and eligible.any()
    full = dist(path)
    full_peak = np.maximum.accumulate(np.triu(full),axis=1)
    least = (1-full[eligible]/full_peak[eligible]).min()
    assert least+1e-12>=transfer(2*residual.max())
    assert least+1e-12>=transfer(np.sqrt(2)*np.linalg.norm(residual))
    return dict(**row,full_on_plane_best=1-distances[-1]/distances.max(),
                sum_bound=transfer(np.sqrt(2)*np.linalg.norm(residual)),
                max_bound=transfer(2*residual.max()))

if __name__=='__main__':
    out = OUT/'minmax'
    with np.load(out/'checkpoints.npz') as paths:
        write(out/'projection.csv',(dict(run=name,**compare(paths[name]))
              for name in paths if name.startswith('gan')))
