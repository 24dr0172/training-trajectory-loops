"""Serial, resumable study runner. A directory lock prevents concurrent launches."""
from train import OUT,ROOT,JOBS,save,report,stamp,inputs,train
from score import controls,score,writefile
from statistics import median
import fcntl, json, hashlib, shutil, traceback
def read(p):return json.loads(p.read_text())
def path(a,s):return OUT/f'{a}_{s}'
def verify_pair(seed):
    left,right=path('m99',seed),path('m90',seed)
    assert read(left/'start.json')['initial_hash']==read(right/'start.json')['initial_hash']
    for m,n in zip(read(left/'epochs.json'),read(right/'epochs.json')):
        for k in ('epoch','order','augmentation'):
            assert m[k]==n[k]
def update():
    rows=[]; contrasts=[]
    for a,s in JOBS:
        d=path(a,s)
        log=read(d/'epochs.json') if (d/'epochs.json').exists() else []
        summary=read(d/'summary.json') if (d/'summary.json').exists() else {}
        status='failed' if (d/'failed.json').exists() else 'complete' if summary else 'scoring' if (d/'trained.json').exists() else 'started' if d.exists() else 'queued'
        r=dict(arm=a,seed=s,status=status,epochs=len(log),loss=log[-1]['training_loss'] if log else '',
               accuracy_pct=log[-1]['accuracy_pct'] if log else '')
        r.update({k:summary.get(k,'') for k in ['observed','with_bar','shortfalls','missed_both','G','H','flag','large']})
        rows.append(r)
        if a=='m90' and status=='complete' and rows[-2]['status']=='complete':
            prev=rows[-2]
            verify_pair(s)
            contrasts.append(dict(seed=s,m99=int(prev['flag']),m90=int(r['flag']),delta_G=prev['G']-r['G'],delta_H=prev['H']-r['H']))
    writefile(ROOT/'outcomes.csv',rows)
    writefile(ROOT/'contrasts.csv',contrasts)
    complete=[r for r in rows if r['status']=='complete']
    stats=dict(completed=len(complete),failed=sum(r['status']=='failed' for r in rows),paired=len(contrasts))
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
        stats[arm]=v
    if contrasts:
        stats['paired_counts_m99_m90']={f'{a}{b}':sum((r['m99'],r['m90'])==(a,b) for r in contrasts) for a in range(2) for b in range(2)}
        for f in ('delta_G','delta_H'):
            stats[f]=[fn([r[f] for r in contrasts]) for fn in (min,median,max)]
    save(ROOT/'aggregate.json',stats)
def main():
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    lock=(ROOT/'runner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for line in (ROOT/'frozen.sha256').read_text().splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    assert list((ROOT/'preflight').glob('*/success.json'))
    controls()
    ds=inputs()
    report('Initial controls passed. Beginning serial queue.')
    OUT.mkdir(exist_ok=True)
    update()
    for i,(arm,seed) in enumerate(JOBS,1):
        d=path(arm,seed)
        if (d/'summary.json').exists():continue
        if (d/'failed.json').exists() and not (d/'epochs.json').exists():continue
        report(f'Run {i}/28 {arm} {seed}')
        save(ROOT/'current.json',dict(run=i,arm=arm,seed=seed,start=stamp()))
        if not (d/'trained.json').exists() and not (d/'failed.json').exists():
            assert shutil.disk_usage(ROOT).free>12*10**9
            train(arm,seed,ds,d)
        if arm=='m90' and (path('m99',seed)/'epochs.json').exists() and (d/'epochs.json').exists():
            verify_pair(seed)
        update()
        if (d/'epochs.json').exists():
            try:save(d/'summary.json',score(d))
            except Exception:
                # Keep training subsequent arms even if a secondary analysis fails.
                report(f'Scoring failure in {d.name}')
                (d/'analysis_error.txt').write_text(traceback.format_exc())
        update()
    save(ROOT/'current.json',dict(status='finished',end=stamp(),**read(ROOT/'aggregate.json')))
    report('Serial queue finished. Inspect outcomes.csv for every status.')
if __name__=='__main__':
    main()
