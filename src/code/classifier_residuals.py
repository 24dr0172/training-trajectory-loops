"""Check both uniform bounds on every PCA bar at epoch ends."""
from check_intervals import cohort
import numpy as np
from metrics import OUT, bars, dist, gram, rows, write

def thresholds():
    records = rows(OUT/'intervals.csv')
    for method in ('PC12','PC23'):
        valid = [r for r in records if r['method']==method and r['status']=='ok']
        for t in (.0001,1,5):
            yield dict(method=method,n=len(valid),threshold_pp=t,
                       G=sum(float(r['gap_pp'])>t for r in valid),
                       H=sum(float(r['direct_pp'])>t for r in valid))

def results():
    reference = {(r['name'],r['method']):float(r['B']) for r in rows(OUT/'intervals.csv') if r['B']}
    for name,D in cohort():
        G = gram(D)
        values, vectors = np.linalg.eigh(G)
        scores = vectors[:,-3:]*np.sqrt(values[-3:])
        for method,X in [('PC12',scores[:,1:]),('PC23',scores[:,:2])]:
            residual_sq = G.diagonal()-(X**2).sum(axis=1)
            assert residual_sq.min()>=0
            z = bars(dist(X))
            def bound(sq):
                return max([0.]+[1-np.sqrt(b*b+sq)/d for b,d in z])
            assert abs(bound(0)-reference[name,method]) < 1e-6
            yield dict(name=name,method=method,B=bound(0),sum_bound=bound(2*residual_sq.sum()),
                       max_bound=bound(4*residual_sq.max()))

if __name__=='__main__':
    records = list(results())
    assert len(records)==90
    write(OUT/'minmax'/'classifier_residuals.csv',records)
    write(OUT/'minmax'/'thresholds.csv',thresholds())
    assert all(r['sum_bound']==r['max_bound']==0 for r in records)
