"""Apply one relative death screen to the other empirical comparisons.
Column gap1 retains the unfiltered weight maximum; peak1 filters peaks separately.
"""
from windows import ROOT, OUT, data, read, write, EPS, np, pdist, squareform, scan
from resnet20 import pca
from metrics import bars
from metrics import anchored
import noise
def profile(d):
    g=bars(d)
    peak,r=scan(d)
    limit=.01*d.max()
    kept=g[g[:,1]>=limit]
    def B(z):return max((1-b/t for b,t in z),default=0.)
    return dict(bar=int(len(g)>0),bar1=int(len(kept)>0),B=B(g),B1=B(kept),max_death=max(g[:,1],default=0)/d.max(),
                peak=r.max(),peak1=r[peak>=limit].max())
def compare(arm,name,d,planes=('12','23')):
    scores,v=pca(d)
    base=profile(d)
    for mode in planes:
        i=int(mode[0])-1
        p=squareform(pdist(scores[:,i:i+2]))
        z=profile(p)
        yield dict(arm=arm,name=name,plane=mode,variance=v[i:i+2].sum(),**z,**{'weight_'+k:r for k,r in base.items()},
                   gap=int(z['B']-base['peak']>EPS),gap1=int(z['B1']-base['peak']>EPS),
                   direct=int(z['peak']-base['peak']>EPS),direct1=int(z['peak1']-base['peak1']>EPS))
def complete():
    rows=[]
    for f in sorted((ROOT/'data/cohort').glob('*__stepgram.npy')):
        rows.extend(compare('epoch',f.name.split('__stepgram')[0],anchored(np.load(f))))
    for seed in range(19001,19004):
        d=squareform(np.load(ROOT/f'data/resnet20/{seed}/distances.npy'))
        rows.extend(compare('epoch',seed,d[9::10,9::10]))


    for f in sorted((ROOT/'followup/records').glob('*/input-200.npz')):
        arm,seed=f.parent.name.split('_')
        if arm!='plain':rows.extend(compare(arm,seed,np.load(f)['D'],['12']))
    for _,seed,ep,d in data('original'):
        rows.extend(compare('within23',f'{seed}_{ep}',d,['23']))
    with np.load(ROOT/'minmax/checkpoints.npz') as z:
        for j in range(5):rows.extend(compare('game',j,squareform(pdist(z[f'gan{j}'])),['12']))
    write(OUT/'scale.csv',rows)
    # Each dense projected diagram has zero or one bar, so screening
    # its recorded death is equivalent to filtering the entire diagram.
    dense=[]
    for typ in ('resnet20','cnn_planes'):
        cache={}
        for r in read(ROOT/f'tables/{typ}.csv'):
            seed=int(r['seed'])
            k=int(r.get('per_epoch',r.get('rate')))
            key=seed,k
            if key not in cache:
                path=squareform(np.load(ROOT/f'data/resnet20/{seed}/distances.npy')) if typ=='resnet20' else noise.original(seed)[1:,1:]
                step=10//k
                d=path[step-1::step,step-1::step]
                cache[key]=pca(d)[0]
            j=0 if r['plane'] in ('PC12','PC1-PC2') else 1
            diam=pdist(cache[key][:,j:j+2]).max()
            nb=int(r.get('plot_bars',r.get('bars')))
            assert nb<=1
            death=float(r.get('plot_death',r.get('lead_death')))
            dense.append(dict(seed=seed,rate=k,plane=r['plane'],bars=nb,relative_death=death/diam,retained=int(death>=.01*diam)))
    write(OUT/'dense_screen.csv',dense)
    for arm,plane in sorted(set((r['arm'],r['plane']) for r in rows)):
        group=[r for r in rows if (r['arm'],r['plane'])==(arm,plane)]
        print(arm,plane,len(group),[sum(r[k] for r in group) for k in ('bar','bar1','gap','gap1','direct','direct1','weight_bar1')],flush=True)
if __name__=='__main__':complete()
