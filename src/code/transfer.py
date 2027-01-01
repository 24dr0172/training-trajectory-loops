"""Measure pairwise distance ratios and check how sensitive the selected span is to rounding."""
from metrics import rows, OUT
import numpy as np

records = rows(OUT/'intervals.csv')


def percent(val,digits=2):
    return f"{float(val)*100:.{digits}f}"

def check_transfer():
    """Recompute pairwise distance ratios and the selected interval from the distance data."""
    from check_intervals import cohort, transforms, intervals, EPS
    from metrics import bars, write
    saved={(x['name'],x['method']):x for x in records}
    measures=[]
    pc12_hits=[]
    for name,d in cohort():
        upper=np.triu_indices(len(d),1)
        assert d[upper].min()>0
        for method,m in transforms(d):
            if m is None:
                continue
            f=m/m.max()
            diag=bars(f)
            assert np.all(diag[:,0]>0)
            b,e=max(diag, key=lambda u:(1-u[0]/u[1],-u[0]), default=(0.,0.))
            score=1-b/e if e else 0.
            assert abs(score-float(saved[name,method]['B'])) < EPS
            if method=='PC12':
                full=intervals(d)[1].max()
                view=intervals(m)[1].max()
                delta=view-full
                if delta>EPS:
                    pc12_hits.append((name,view,full))
            if score<=EPS:
                continue
            ratios=m[upper]/d[upper]
            a,c=ratios.min(),ratios.max()
            assert a>0
            q=e/b
            assert q<=c/a
            measures.append(dict(name=name,method=method,ratio=q,a=a,c=c,distortion=c/a,
                                 lower_bound=max(0.,1-(c/a)/q)))
            if (name,method)==('19001','PC23'):
                assert (round(q,2),round(c/a,2))==(5.45,24.68)
    # Identify the sole PC1-PC2 excess hidden at three decimal places in percent.
    assert len(pc12_hits)==10
    hidden=[(name,x,y) for name,x,y in pc12_hits if percent(x,3)==percent(y,3)]
    (name,x,y),=hidden
    assert name=='smallcnn_cifar10__adamw__seed12342' and y==0 and percent(x,6)=='0.000142'
    print('PC1-PC2: 10 hits, hidden by rounding:',name,'H =',x-y)
    assert len(measures)==44
    assert sum(x['method']=='PC23' and x['name']=='19001' for x in measures)==1
    write(OUT/'transfer.csv',measures)
    print('Checked 44 cases above tolerance. Every lower bound on weight drawdown is zero.')


if __name__ == '__main__':
    check_transfer()
