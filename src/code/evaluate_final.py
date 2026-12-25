"""Optional regeneration: python -B code/evaluate_final.py RAW CIFAR_ROOT DEST"""
from pathlib import Path
import sys,json
import numpy as np
import torch
from torchvision.datasets import CIFAR10
from generation.models import SmallCNN
from generation.train_resnet20 import network
raw,base,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(5)
torch.manual_seed(0)
ds=CIFAR10(str(base),train=False,download=False)
x=((torch.tensor(ds.data).float()/255-torch.tensor([.4914,.4822,.4465]))/
   torch.tensor([.247,.2435,.2616])).permute(0,3,1,2).contiguous()
y=np.array(ds.targets)
assert len(y)==10000
np.save(out/'labels.npy',y)
for f in sorted((raw/'cohort').glob('*__metrics.npy')):
    a=np.load(f)
    assert a.shape in [(200,2),(200,3)]
    np.save(out/f.name,a)
for group in ['new_cnn','resnet20']:
    for path in sorted((raw/group).glob('*/weights.npy')):
        folder=path.parent
        seed=folder.name.split('seed')[-1]
        model=network() if group=='resnet20' else SmallCNN()
        model.eval()
        w=np.load(path,mmap_mode='r')[-1].copy()
        assert w.size==sum(p.numel() for p in model.parameters())
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w),model.parameters())
        with torch.inference_mode():
            if group=='resnet20':
                b=np.load(folder/'buffers.npy',mmap_mode='r')[-1].copy()
                j=0
                for name,t in model.named_buffers():
                    t.copy_(torch.from_numpy(b[j:j+t.numel()]).reshape(t.shape))
                    if name.endswith('num_batches_tracked'): assert t.item()==20000
                    j+=t.numel()
                assert j==len(b)
            else:
                records=json.loads((folder/'dense.json').read_text())['epochs']
                assert [r['epoch'] for r in records]==list(range(1,201))
                np.save(out/(seed+'_loss.npy'),np.array([r['mean_loss'] for r in records]))
            z=torch.cat([model(t) for t in x.split(128)]).numpy()
            print(seed,(z.argmax(1)==y).mean(),flush=True)
            np.save(out/(seed+'_logits.npy'),z)
