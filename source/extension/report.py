"""Create Table 3 and Table D.4B and audit the thresholds on the archived inputs."""
from windows import *
from statistics import median
from check_windows import leading
from ripser import ripser
def line(fields):
    return ' & '.join(map(str,fields))+r' \\'+'\n'
def total(rows,key):
    return sum(int(x[key]) for x in rows)
def triple(rows,tag=''):
    return '/'.join(str(total(rows,k+tag)) for k in ['bar','short','miss'])
def tex(name,lines):
    d=OUT.parent/'tex'
    d.mkdir(parents=True,exist_ok=True)
    (d/(name+'.tex')).write_text(''.join(lines))
def audit():
    # Independent PCA from coordinates anchored at state 0; use Ripser
    # in single precision only for the independent existence check.
    obs=read(OUT/'cos90.csv')
    ends=[]
    for r,(g,s,e,d) in zip(obs,data('cos90'),strict=True):
        assert (int(r['seed']),int(r['epoch']))==(s,e)
        J=d[0,1:]**2
        gram=(J[:,None]+J[None,:]-d[1:,1:]**2)/2
        C=np.linalg.cholesky(gram)
        X=np.vstack((np.zeros(98),C))
        X-=X.mean(0)
        u,v,_=np.linalg.svd(X,full_matrices=False)
        p=squareform(pdist(u[:,:2]*v[:2]))
        np.testing.assert_allclose(project(d),p,rtol=1e-7,atol=1e-10)
        h=ripser(p/p.max(),distance_matrix=True)['dgms'][1]
        b,t,B=leading(p)
        assert int(r['bar'])==bool(len(h))==bool(B)
        np.testing.assert_allclose(B,float(r['bound']),rtol=1e-6,atol=1e-9)
        if B:
            ww=scan(d)[1]
            c,pp=scan(p)
            q=np.triu((p<=b)&(c>=t),1)
            assert int(r['short'])==(B-ww[q].max()>EPS)
            assert int(r['miss'])==((B-ww[q].max()>EPS) and max(B,pp.max())-ww.max()<=EPS)
    for s in range(221401,221406):
        d=squareform(np.load(HERE/f'records/{s}/ends.npy'))
        a=measure(d)
        ends.append(dict(seed=s,accuracy=matched(s),weightbars=len(bars(d)),**a))
    write(OUT/'cos90_epoch_ends.csv',ends)
    print('All 205 momentum windows independently checked with anchored coordinates, SVD and Ripser.')
def report():
    panels=[]; nulls=[]; seeds=[]; summary=[]
    labels={'original':'Plain 1','plain':'Plain 2','cos90':'Momentum'}
    kinds={'iid':'Independent','lag':'Correlated','rank':'Reduced dimension','shuffle':'Shuffled'}
    groups={g:read(OUT/(g+'.csv')) for g in labels}
    sims={g:read(OUT/(g+'_controls.csv')) for g in labels}
    for g,label in labels.items():
        rows=groups[g]
        assert len(rows)==205
        assert all(int(r['short'])<=int(r['component'])<=int(r['cycle']) and int(r['component'])<=int(r['reverse']) for r in rows)
        var=[float(r['variance']) for r in rows]
        ids=lambda k:{(r['seed'],r['epoch']) for r in rows if int(r[k])}
        if g!='cos90':
            assert ids('miss')==ids('miss1')==ids('miss_peak1')
        print(label,'variance %',np.round(np.percentile(var,[0,50,100])*100,4),'missed',sorted(ids('miss')),'positive certificates',sum(float(x['prop6'])>0 for x in rows),sum(float(x['prop5'])>0 for x in rows),flush=True)
        panels.append(line([label,f'{100*median(var):.2f}',*[total(rows,k) for k in ('bar','short','miss','component','cycle','reverse')],triple(rows,'1')]))
        for seed in sorted(set(r['seed'] for r in rows)):
            rr=[r for r in rows if r['seed']==seed]
            assert len(rr)==41
            summary.append(dict(group=g,seed=seed,windows=len(rr),**{k:total(rr,k) for k in ('bar','short','miss','bar1','short1','miss1','component','cycle','reverse')},variance=median(float(r['variance']) for r in rr)))
    for k,name in kinds.items():
        vals=[]
        for g in groups:
            r=[x for x in sims[g] if x['kind']==k]
            assert len(r)==205*REPS
            vals.extend([triple(r),triple(r,'1')])
        nulls.append(line([name,*vals]))
    for s in range(221401,221406):
        a,b=[[x for x in groups[g] if x['seed']==str(s)] for g in ['plain','cos90']]
        acc=json.loads((ROOT/f'followup/records/plain_{s}/epochs.json').read_text())[-1]['accuracy_pct']
        seeds.append(line([s,f'{acc:.2f}',triple(a),f'{matched(s):.2f}',triple(b)]))
    write(OUT/'per_seed.csv',summary)
    tex('window_groups',panels)
    tex('nulls',nulls)
    tex('matched',seeds)
    for name,rows in [('groups',panels),('controls',nulls),('matched',seeds)]:print(name,*rows,sep='\n')
if __name__=='__main__':
    audit()
    report()
