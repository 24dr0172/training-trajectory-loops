"""Optional export from raw checkpoints. The numerical reproduction uses the supplied outputs."""
import csv, sys
from pathlib import Path
import numpy as np
folder = Path(__file__).resolve().parent
root = folder.parent
sys.path.insert(0,str(root/'followup'))
from panel_distances import distances
raw = Path(sys.argv[1])
def table(base):
    with (root / 'tables' / (base + '.csv')).open() as f:
        return list(csv.DictReader(f))
def index(r): return int(r["seed"]),int(r["epoch"])
fail={index(r) for r in table('per_update') if r["plane"]=='PC12' and r["all_below"]=='1'}
q=[r for r in table("update_pairs") if r["plane"]=='PC12' and index(r) in fail]
indices=sorted({(*index(r),k) for r in q for k in range(int(r['start']),int(r['end'])+1)})
assert len(fail)==14 and len(q)==89 and len(indices)==199
def directory(seed):
    return raw / 'new_cnn' / f'smallcnn_cifar10__sgd__seed{seed}'
with np.load(root/'data/panels/panel.npz') as desc:
    logits=[]
    for seed,e in sorted(fail):
        with np.load(directory(seed)/'panel.npz') as p:
            for k in ('ids','steps','labels'): np.testing.assert_array_equal(desc[k],p[k])
        with np.load(directory(seed)/f'epoch{e}.npz') as a:
            z=a['logits']
        logits.extend(z[k] for s,h,k in indices if (s,h)==(seed,e))
    np.savez(folder/'panel_rows.npz',index=np.array(indices),panel=distances(np.stack(logits)))
# Actual parameter vectors. Rows are one-based epoch ends or scheduled save IDs.
dst=folder/'examples'
dst.mkdir(exist_ok=True)
def sample(path,name,ids,offset,buffer=None):
    state=np.load(path,mmap_mode='r')[np.array(ids)+offset]
    extra={} if buffer is None else {'buffers':np.load(buffer,mmap_mode='r')[np.array(ids)+offset]}
    np.savez(dst/(name+'.npz'),ids=ids,weights=state,**extra)
for r in table("intervals"):
    if r['method']!='PC12': continue
    name=r['name']
    if 'extreme_momentum' in name or name=='smallcnn_cifar10__sgd__seed10042':
        sample(raw/'cohort'/(name+'.npy'),name,sorted({1,int(r['start_epoch']),int(r['end_epoch']),200}),-1)
base=raw/'resnet20/19001'
sample(base/'weights.npy','19001',[1,1000,2000],-1,base/'buffers.npy')
sample(directory(171301)/'weights.npy','171301',[350,351,352],0)
sample(directory(171304)/'weights.npy','171304',[660,661,670],0)
print("Exported",len(indices),"panel rows and",len(list(dst.glob('*.npz'))),"checkpoint subsets")
