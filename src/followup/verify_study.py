"""CPU replay of the locally frozen 28-run study. Requires no images or GPU."""
import csv,hashlib,json,math,sys
from pathlib import Path
from collections import Counter
from statistics import median
import numpy as np
from ripser import ripser
from scipy.spatial.distance import squareform,pdist
from panel_distances import add_panel
from score import analyse,controls,EPS,writefile

HERE=Path(__file__).resolve().parent
JOBS=([('plain',s) for s in range(221401,221406)] +
      [(a,s) for s in range(221201,221211) for a in ('m99','m90')] +
      [('resnet',s) for s in range(221301,221304)])
EPOCHS=[*range(55,76),*range(91,111)]
SAVES=[10,20,29,39,49,59,69,78,88,98]
def digest(f):
    with f.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def read(f):return json.loads(f.read_text())
def rows(f):
    if not f.exists():return []
    with f.open(newline='') as handle:return list(csv.DictReader(handle))
def compare(expected,actual):
    assert len(expected)==len(actual),(len(expected),len(actual))
    for r,v in zip(expected,actual,strict=True):
        assert set(r)==set(v)
        for key,x in r.items():
            y=v[key]
            if x==str(y): continue
            assert x!='' and y!='' and math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=2e-8),(key,x,y)
def verify_hashes(base,manifest):
    for line in manifest.read_text().splitlines():
        sha,name=line.split('  ',1)
        assert digest(base/name)==sha,name
def check_primary(d,r):
    # Second implementation of the unrestricted scan and a separate anchored
    # coordinate reconstruction, SVD and single-precision persistence check.
    np.testing.assert_array_equal(d,d.T)
    assert np.all(np.diag(d)==0) and np.isfinite(d).all() and d.min()==0
    gram=(d[:1,:]**2+d[:,:1]**2-d*d)/2
    eig,u=np.linalg.eigh(gram)
    z=u*np.sqrt(np.maximum(eig,0))
    z-=z.mean(axis=0)
    a,s,_=np.linalg.svd(z,full_matrices=False)
    p=squareform(pdist(a[:,:2]*s[:2]))
    pairs=[]
    for D,col in [(d,'weight_best'),(p,'view_best')]:
        best=0.
        for i in range(len(D)-1):
            a=D[i,i+1:]
            q=np.maximum.accumulate(a)
            if np.any(q>0):best=max(best,float(np.max(1-a[q>0]/q[q>0])))
        assert abs(best-r[col])<2e-7,(best,r[col])
    # Ripser converts edge lengths to float32. Restore the nearest exact scale.
    b= ripser(p,distance_matrix=True,maxdim=1,coeff=2)['dgms'][1]
    b=[(p.flat[np.argmin(abs(p-l))],p.flat[np.argmin(abs(p-h))]) for l,h in b if h>l]
    if not b:
        assert r['B']<EPS
        return
    birth,death=max(b,key=lambda z:1-z[0]/z[1])
    B=1-birth/death
    assert abs(B-r['B'])<2e-6,(B,r['B'])
    assert int(B-r['weight_best']>EPS)==r['flag']
    A=np.maximum.accumulate(np.triu(p),axis=1)
    for i,k in zip(*np.where(np.triu((p<=birth)&(A>=death),1)),strict=True):
        pairs.append(1-d[i,k]/max(d[i,i:k+1]))
    assert len(pairs)==r['pairs'] and abs(max(pairs)-r['M'])<2e-7
    assert int(B-max(pairs)>EPS)==r['shortfall']
def verify_seed(folder, dest=None):
    meta=read(folder/'start.json')
    history=read(folder/'epochs.json')
    arm,seed=meta['arm'],meta['seed']
    assert (arm,seed) in JOBS and not meta['trial']
    assert meta['saves']==(SAVES if arm=='plain' else [98])
    assert meta['momentum']==dict(plain=0,m99=.99,m90=.90,resnet=.99)[arm]
    assert len(history)==200 and [q['epoch'] for q in history]==list(range(1,201))
    for v in history:
        rate=.005*(1+math.cos(math.pi*(v['epoch']-1)/200)) if arm=='plain' else .03
        assert math.isclose(v['rate'],rate,abs_tol=1.e-12) and 0<=v['accuracy_pct']<=100
        assert all(np.isfinite(v[x]) for x in ('training_loss','test_loss'))
    results=[];pairs=[];diagrams=[]
    for epoch in EPOCHS if arm=='plain' else [200]:
        n=99 if arm=='plain' else 200
        index=np.arange(n) if arm=='plain' else np.arange(1,201)
        with np.load(folder/f'input-{epoch}.npz') as data:
            D=data['D']
            assert D.shape==(n,n)
            saved=data['keep']
            panel=data['panel']
        options=[('full',index),('omit_first',index[1:]),('omit_last',index[:-1]),('omit_both',index[1:-1]),('scheduled',np.array([0,*SAVES]))] if arm=='plain' else [('ends',np.arange(n))]
        for name,idx in options:
            primary=name in ('full','ends')
            r,ps,bs=analyse(D[np.ix_(idx,idx)],index[idx],dict(arm=arm,seed=seed,epoch=epoch,variant=name))
            if primary:
                check_primary(D,r)
                needed=sorted({j-index[0] for t in ps for j in range(int(t['start']),int(t['end'])+1)})
                np.testing.assert_array_equal(saved,needed)
                add_panel(ps,index,saved,panel)
            results.append(r);pairs.extend(ps);diagrams.extend(bs)
    for name,data in [('results',results),('pairs',pairs),('diagrams',diagrams)]:
        compare(rows(folder/(name+'.csv')),data)
        if dest:
            dest.mkdir(parents=True,exist_ok=True)
            writefile(dest/(name+'.csv'),data)
    primary=[r for r in results if r['variant'] in ('full','ends')]
    summary=read(folder/'summary.json')
    derived=dict(observed=len(primary),with_bar=sum(r['plot_bars']>0 for r in primary),
                 shortfalls=sum(int(r['shortfall'] or 0) for r in primary),
                 missed_both=sum(int(r['missed_both'] or 0) for r in primary))
    if arm!='plain':derived.update({key:primary[0][key] for key in ('G','H','flag','large')})
    compare([summary],[derived])
    if dest:
        (dest/'epochs.json').write_bytes((folder/'epochs.json').read_bytes())
        (dest/'summary.json').write_text(json.dumps(derived,default=float,indent=2)+'\n')
    print(arm,seed,'verified',len(results),'records',len(pairs),'pairs',flush=True)
    return results,pairs
def verify_pair(base,seed):
    a,b=[base/f'{arm}_{seed}' for arm in ('m99','m90')]
    assert read(a/'start.json')['initial_hash']==read(b/'start.json')['initial_hash']
    for m,n in zip(read(a/'epochs.json'),read(b/'epochs.json'),strict=True):
        assert all(m[k]==n[k] for k in ['epoch','order','augmentation'])

def aggregate(complete,contrasts,failed):
    out=dict(completed=len(complete),failed=failed,paired=len(contrasts))
    for arm in ('plain','m99','m90','resnet'):
        group=[r for r in complete if r['arm']==arm]
        v=dict(completed=len(group),with_bar=sum(r['with_bar'] for r in group))
        if arm=='plain':
            v.update(shortfalls=sum(r['shortfalls'] for r in group),both_missed=sum(r['missed_both'] for r in group),
                     seeds_with_any=sum(r['missed_both']>0 for r in group))
        elif group:
            v.update(G_positive=sum(int(r['flag']) for r in group),joint_pattern=sum(int(r['large']) for r in group))
            for f in ('G','H'):
                v[f]=[fn([r[f] for r in group]) for fn in (min,median,max)]
        out[arm]=v
    if contrasts:
        out['paired_counts_m99_m90']={f'{a}{b}':sum((r['m99'],r['m90'])==(a,b) for r in contrasts) for a in range(2) for b in range(2)}
        for f in ('delta_G','delta_H'):
            out[f]=[fn([r[f] for r in contrasts]) for fn in (min,median,max)]
    return out

def equal_values(expected,observed):
    if isinstance(expected,dict):
        assert set(expected)==set(observed)
        for name in expected:equal_values(expected[name],observed[name])
    elif isinstance(expected,list):
        np.testing.assert_allclose(expected,observed,atol=2.e-8,rtol=1.e-7)
    else:assert expected==observed,(expected,observed)

def replay(out):
    import report_study,article_rows
    controls()
    base=HERE/'records'
    roster=rows(HERE/'outcomes.csv')
    assert [(r['arm'],int(r['seed'])) for r in roster]==JOBS
    assert {p.name for p in base.iterdir() if p.is_dir()}=={f'{a}_{s}' for a,s in JOBS}
    out.mkdir(exist_ok=True,parents=True)
    complete=[]; rebuilt=[]
    for row,(arm,seed) in zip(roster,JOBS,strict=True):
        folder=base/f'{arm}_{seed}'
        if row['status']=='failed':
            assert (folder/'failed.json').exists()
            print('Retained failed attempt',folder.name)
            rebuilt.append(row)
            continue
        assert row['status']=='complete'
        start=read(folder/'start.json')
        assert start['arm']==arm and start['seed']==seed
        assert start['code_sha256']==digest(HERE/'train.py')
        assert start['epochs']==200 and start['batch']==512 and start['deterministic']
        target=out/'records'/folder.name
        verify_seed(folder,target)
        history=read(folder/'epochs.json')
        summary=read(target/'summary.json')
        result=dict(arm=arm,seed=seed,status='complete',epochs=len(history),loss=history[-1]['training_loss'],
                    accuracy_pct=history[-1]['accuracy_pct'])
        result.update({k:summary.get(k,'') for k in ['observed','with_bar','shortfalls','missed_both','G','H','flag','large']})
        complete.append(result)
        rebuilt.append(result)
    compare(roster,rebuilt)
    writefile(out/'outcomes.csv',rebuilt)
    contrasts=[]
    for seed in range(221201,221211):
        pair=[x for x in complete if int(x['seed'])==seed]
        if len(pair)!=2:continue
        verify_pair(base,seed)
        a,b=pair
        contrasts.append(dict(seed=seed,m99=int(float(a['flag'])),m90=int(float(b['flag'])),
                              delta_G=float(a['G'])-float(b['G']),delta_H=float(a['H'])-float(b['H'])))
    compare(rows(HERE/'contrasts.csv'),contrasts)
    writefile(out/'contrasts.csv',contrasts)
    stats=aggregate(complete,contrasts,len(rebuilt)-len(complete))
    equal_values(read(HERE/'aggregate.json'),stats)
    (out/'aggregate.json').write_text(json.dumps(stats,indent=2)+'\n')
    report_study.ROOT=out
    report_study.BASE=out/'records'
    report_study.report()
    article_rows.ROOT=out
    article_rows.main()
    for name in ('panel_shortfalls','window_sensitivity','window_outcomes','epoch_ends'):
        compare(rows(HERE/(name+'.csv')),rows(out/(name+'.csv')))
    report=out/'RESULTS.md'
    if (HERE/'RESULTS.md').is_file():
        assert report.read_bytes()==(HERE/'RESULTS.md').read_bytes()
    else:
        # The recorded report is regenerated, not bundled a second time.
        assert digest(report)=="1bc8b5bc65dd95dc9d68316b7f30fcb503171a1c4f4ce7832a6bae8fb1c00702"
    if out.resolve()==(HERE.parent/'work/followup').resolve():
        report.write_text(report.read_text().replace('](protocol.md)', '](../../followup/protocol.md)'))
    assert len((out/'followup.tex').read_text().splitlines())==3
    print('Study verified, including',len(contrasts),'complete matched pairs, tables and numerical report.')

def main():
    import argparse,tempfile
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,help='save the new CPU results in this output directory')
    args=cli.parse_args()
    verify_hashes(HERE,HERE/'SHA256SUMS')
    verify_hashes(HERE,HERE/'frozen.sha256')
    if args.output is None:
        with tempfile.TemporaryDirectory() as temp:replay(Path(temp))
    else:
        if args.output.resolve() in (HERE,HERE/'records'):raise SystemExit('Choose a separate output directory.')
        replay(args.output)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions must be enabled.')
    main()
