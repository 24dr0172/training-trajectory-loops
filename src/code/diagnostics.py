"""Check training loss, test accuracy, distances in omitted directions and GAN fit from saved data."""
import json
import numpy as np
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance
from metrics import DATA, OUT, dist, rows, write
from minmax import network, measure
from update_windows import same_pairs

def check_resnet18_logs(folder):
    """Check the training logs against saved path lengths, net displacements and final scores."""
    runs = {r['run'] for r in rows(DATA/'cohort/recipes.csv') if r['model']=='resnet18'}
    found = {p.name.removesuffix('__metrics.npy') for p in folder.glob('resnet18*__metrics.npy')}
    refs = rows(DATA.parent/'provenance/resnet18_metrics.csv')
    assert len(refs)==len(runs)==12 and found==runs=={r['run'] for r in refs}
    for ref in refs:
        run = ref['run']
        a = np.load(folder/(run+'__metrics.npy'), allow_pickle=False)
        assert a.shape == (200,2) and int(ref['epochs'])==len(a)
        assert np.isfinite(a).all() and (a[:,0]>=0).all()
        assert ((a[:,1]>=0) & (a[:,1]<=100)).all()
        np.testing.assert_allclose(a[-1], [float(ref['train_loss']),float(ref['test_accuracy_pct'])],
                                   rtol=1e-12, atol=1e-14)
        g = np.load(DATA/'cohort'/(run+'__stepgram.npy'), allow_pickle=False)
        assert g.shape == (199,199)
        np.testing.assert_allclose([np.sqrt(np.diag(g)).sum(), np.sqrt(g.sum())],
                                   [float(ref['path_length']), float(ref['net_displacement'])],
                                   rtol=1e-10, atol=1e-10)
    print('Verified 12 ResNet-18 logs, epoch-200 scores, path lengths and net displacements.')

def classifiers():
    folder=DATA/'learning'
    check_resnet18_logs(folder)
    labels=np.load(folder/'labels.npy')
    assert np.array_equal(np.bincount(labels),np.full(10,1000))
    for f in sorted(folder.glob('*__metrics.npy'))+sorted(folder.glob('*_logits.npy')):
        a=np.load(f)
        assert np.isfinite(a).all()
        best=late_min=late_max=test_loss=train_acc=repeat=delta=''
        if 'metrics' in f.name:
            name=f.name.split('__metrics')[0]
            loss=a[:,0]
            acc=a[-1,-1]
            best=a[:,-1].max()
            late_min=a[-20:,-1].min()
            late_max=a[-20:,-1].max()
            if a.shape[1]==3:test_loss=a[-1,1]
            if name.startswith("smallcnn"):
                pred=np.load(folder/(name+"__predictions.npy"))
                assert pred.shape==labels.shape and np.all(pred<10)
                correct=int(np.count_nonzero(pred==labels))
                repeat=correct/100
                delta=correct-round(float(acc)*100)
        else:
            name=f.name.split('_')[0]
            assert a.shape==(10000,10)
            acc=(a.argmax(axis=1)==labels).sum()/100
            z=a.astype(float)
            test_loss=np.mean(logsumexp(z,axis=1)-z[np.arange(len(labels)),labels])
            if name.startswith('19'):
                log=json.loads((DATA/'resnet20'/name/'epochs.json').read_text())
                loss=np.array([r['loss'] for r in log])
                train_acc=100*log[-1]['train_accuracy']
            else:
                loss=np.load(folder/(name+'_loss.npy'))
        assert len(loss)==200 and np.isfinite(loss).all()
        yield dict(run=name,initial_epoch_loss=loss[0],loss55=loss[54],loss110=loss[109],
                   final_loss=loss[-1],late_min_loss=loss[-20:].min(),late_max_loss=loss[-20:].max(),
                   train_accuracy_pct=train_acc,test_loss=test_loss,test_pct=acc,
                   best_test_pct=best,last20_min_pct=late_min,last20_max_pct=late_max,
                   cpu_repeat_pct=repeat,cpu_minus_logged_count=delta)

def games():
    # Independent evaluation draws shared across checkpoints and runs.
    rng=np.random.default_rng(123456)
    x=np.repeat([-.1,.1],4096)+.02*rng.standard_normal(8192)
    z=.1*rng.standard_normal(8192)
    def gap(theta):
        generated=network(theta[:13],z)[0]
        v=np.abs(np.sort(generated)-np.sort(x)).mean()
        np.testing.assert_allclose(v,wasserstein_distance(x,generated))
        return v
    with np.load(OUT/'minmax/checkpoints.npz') as paths:
        for seed in range(5):
            path=paths['gan'+str(seed)]
            c=path-path.mean(0)
            axes=np.linalg.svd(c,full_matrices=False)[2][:2]
            plane=c@axes.T
            rho=(plane**2).sum()/(c**2).sum()
            row=measure(plane)
            b,d=row['birth'],row['death']
            pairs=list(same_pairs(dist(path),dist(plane),b,d))
            observed=[r['full_pct'] for r in pairs]
            eps=2*np.linalg.norm(c-plane@axes,axis=1).max()
            bound=100*max(0,1-np.hypot(b,eps)/d)
            assert min(observed)>=bound-1e-8
            yield dict(seed=seed,rho_pct=100*rho,pairs=len(pairs),min_pct=min(observed),
                       max_pct=max(observed),cert_pct=bound,
                       **{'gap'+str(j):gap(path[j]) for j in range(0,401,100)})

def windows():
    pairs={}
    for r in rows(OUT/'update_pairs.csv'):
        if r['plane']=='PC12':
            pairs.setdefault((r['seed'],r['epoch']),[]).append(float(r['residual']))
    for r in rows(OUT/'per_update.csv'):
        if r['plane']!='PC12' or not int(r['eligible']):continue
        s,e=r['seed'],r['epoch']
        b,d=float(r['birth']),float(r['death'])
        assert len(pairs[s,e])==int(r['eligible'])
        yield dict(seed=s,epoch=e,min_ratio=min(pairs[s,e])/np.sqrt(d*d-b*b))

if __name__=='__main__':
    for name,fn,count in [('learning',classifiers,50),('gan_fit',games,5),('window_ratios',windows,175)]:
        result=list(fn())
        assert len(result)==count
        write(OUT/(name+'.csv'),result)
    for name in ['endpoint_bounds','window_ratios']:
        a=[float(r['min_ratio']) for r in rows(OUT/(name+'.csv'))]
        assert min(a)>=1
        print(name,np.percentile(a,[0,25,50,75,100]))
