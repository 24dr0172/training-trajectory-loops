"""Create a CPU replay package from frozen jobs. Run after scoring. Does not modify a run."""
from pathlib import Path
import shutil,sys,hashlib,os,subprocess,zipfile
import numpy as np
from scipy.spatial.distance import pdist,squareform
from panel_distances import save_window
from verify_study import HERE,JOBS,EPOCHS,SAVES,digest,read,rows,verify_hashes,verify_seed,verify_pair
OUT=HERE.parent/'trajectory_followup_2026-12-22'
def export(arm,seed):
    src=HERE/f'runs/{arm}_{seed}'
    target=OUT/f'records/{arm}_{seed}'
    assert src.is_dir()
    target.mkdir(parents=True,exist_ok=True)
    for f in src.iterdir():
        if f.suffix in {'.csv','.json','.txt'}:shutil.copyfile(f,target/f.name)
    if (src/'failed.json').exists():return
    assert (src/'summary.json').exists() and (src/'trained.json').exists()
    initial=np.load(src/'initial.npy')
    assert hashlib.sha256(initial.tobytes()).hexdigest()==read(src/'start.json')['initial_hash']
    history=read(src/'epochs.json')
    ps=rows(src/'pairs.csv')
    vec=[];panel=[]
    prev=None
    def store(d,z,epoch):
        needed=sorted({j-(arm!='plain') for r in ps if r['variant'] in ('ends','full') and int(r['epoch'])==epoch for j in range(int(r['start']),int(r['end'])+1)})
        ids=np.array(needed,dtype=np.int64)
        save_window(target/f'input-{epoch}.npz',d,ids,z[ids])
    for epoch in range(1,201):
        with np.load(src/f'epoch{epoch:03d}.npz') as data:
            full=arm=='plain' and epoch in EPOCHS
            steps=np.arange(99) if full else (SAVES if arm=='plain' else [98])
            np.testing.assert_array_equal(data['steps'],steps)
            w=data['weights']
            assert w.shape==(len(steps),len(initial)) and np.isfinite(w).all()
            losses=data['losses']
            assert losses.shape==(98,) and abs(float(np.mean(losses))-history[epoch-1]['training_loss'])<1.e-5
            if arm=='resnet':
                assert data['buffers'].shape==(1,1395) and np.isfinite(data['buffers']).all()
            if full:
                np.testing.assert_array_equal(prev,w[0])
                d=data['distances']
                # Independently check every distance, using a separate FP64 Gram computation.
                x=w.astype(float)-w[0]
                g=x@x.T
                actual=np.sqrt(np.maximum(0,np.diag(g)[:,None]+np.diag(g)[None,:]-2*g))
                np.testing.assert_allclose(d,actual,rtol=2.e-8,atol=1.e-9)
                store(d,data['logits'],epoch)
            if arm!='plain':
                vec.append(w[-1].copy())
                panel.append(data['logits'][-1].copy())
            prev=w[-1].copy()
    if arm!='plain':
        d=np.load(src/'distances.npy')
        np.testing.assert_allclose(d,squareform(pdist(np.stack(vec).astype(float))),rtol=1.e-9,atol=1.e-10)
        store(d,np.stack(panel),200)
    verify_seed(target)
    if arm=='m90' and (OUT/f'records/m99_{seed}/trained.json').exists():
        verify_pair(OUT/'records',seed)
def main():
    if not __debug__:raise SystemExit('Use assertions.')
    verify_hashes(HERE,HERE/'frozen.sha256')
    OUT.mkdir(exist_ok=True)
    for arg in sys.argv[1:]:
        if arg=='--finalize':continue
        arm,seed=arg.split('_')
        assert (arm,int(seed)) in JOBS
        export(arm,int(seed))
    if '--finalize' not in sys.argv:return
    assert read(HERE/'current.json')['status']=='finished'
    assert all(r['status'] in ('complete','failed') for r in rows(HERE/'outcomes.csv'))
    for arm,seed in JOBS:
        if not (OUT/f'records/{arm}_{seed}/start.json').exists():export(arm,seed)
    for line in (HERE/'frozen.sha256').read_text().splitlines():
        name=line.split('  ',1)[1]
        (OUT/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(HERE/name,OUT/name)
    for name in ['frozen.sha256','preflight.log','training.log','outcomes.csv','contrasts.csv','aggregate.json','verify_study.py','panel_distances.py','export_study.py','report_study.py','article_rows.py','README.md']:
        if (HERE/name).exists():shutil.copyfile(HERE/name,OUT/name)
    req=HERE/'requirements.txt'
    if not req.is_file():req=HERE.parent/'requirements.txt'
    shutil.copyfile(req,OUT/'requirements.txt')
    subprocess.run([sys.executable,'-B',str(OUT/'report_study.py')],check=True,cwd=OUT)
    subprocess.run([sys.executable,'-B',str(OUT/'article_rows.py')],check=True,cwd=OUT)
    files=sorted(f for f in OUT.rglob('*') if f.is_file() and f.name!='SHA256SUMS' and '__pycache__' not in f.parts)
    sums=OUT/'SHA256SUMS'
    sums.write_text(''.join(f'{digest(f)}  {f.relative_to(OUT)}\n' for f in files))
    subprocess.run([sys.executable,'-B',str(OUT/'verify_study.py')],check=True,cwd=OUT)
    with zipfile.ZipFile(OUT.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in files+[sums]:z.write(f,f.relative_to(OUT.parent))
    print('Final release',OUT.with_suffix('.zip'),digest(OUT.with_suffix('.zip')))
if __name__=='__main__':main()
