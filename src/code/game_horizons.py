"""Horizon, scale, pair and threshold summaries for the recorded GAN trajectories."""
from metrics import PROJECT, OUT, dist, rows, write, bars
from check_intervals import intervals
from sensitivity import crosscheck
import numpy as np


def results():
    ref = {r['run']:r for r in rows(PROJECT/'minmax'/'results.csv')}
    wit = {r['run']:r for r in rows(PROJECT/'minmax'/'segments.csv')}
    with np.load(PROJECT/'minmax'/'checkpoints.npz') as archive:
        for seed in range(5):
            name='gan'+str(seed)
            for end in (100,200,300,400):
                x=archive[name][:end+1]
                d=dist(x)
                z=bars(d)
                peak,score=intervals(d)
                b,t=max(z,key=lambda p:(1-p[0]/p[1],-p[0]),default=(0.,0.))
                B=1-b/t if t else 0.
                crosscheck(d,B)
                u,v=np.unravel_index(score.argmax(),score.shape)
                details=dict(seed=seed,last=end,bars=len(z),birth=b,death=t,B=B,diameter=d.max(),
                             R=score[u,v],start=u,end=v,duration=v-u,peak=peak[u,v],
                             peak_share=peak[u,v]/d.max(),final=d[u,v],
                             bars_gt05=sum(1-a/s>.05 for a,s in z),
                             pairs_gt05=int((score>.05).sum()),eligible=0,
                             bar_start='',bar_end='',bar_R='',bar_peak='',bar_final='')
                if t:
                    pairs=np.argwhere(np.triu((d<=b)&(peak>=t),1))
                    i,k=pairs[0]
                    details.update(eligible=len(pairs),bar_start=i,bar_end=k,bar_R=score[i,k],
                                   bar_peak=peak[i,k],bar_final=d[i,k])
                if end==400:
                    assert len(pairs)==1
                    assert (i,k)==tuple(int(wit[name][q]) for q in ['first_start','first_end'])
                    np.testing.assert_allclose([B,score[u,v],peak[u,v],d[u,v]],
                        [float(ref[name][q]) for q in ('bound','direct','maximum','final')],atol=1e-12,rtol=0)
                assert B<=details['R']+1e-12 and details['bars_gt05']<=details['pairs_gt05']
                yield details


if __name__=='__main__':
    (OUT/'minmax').mkdir(exist_ok=True,parents=True)
    write(OUT/'minmax'/'gan_horizons.csv',results())
