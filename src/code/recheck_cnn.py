"""Optional CPU check of all 18 historical CNN test sets at the final checkpoint."""
from pathlib import Path
import sys
import numpy as np
import torch
from torchvision.datasets import CIFAR10
from generation.models import SmallCNN
raw,base,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(3)
torch.manual_seed(0)
ds=CIFAR10(str(base),train=False,download=False)
x=torch.tensor(ds.data).permute(0,3,1,2).contiguous().float().div_(255)
x.sub_(torch.tensor([.4914,.4822,.4465])[None,:,None,None]).div_(torch.tensor([.247,.2435,.2616])[None,:,None,None])
y=np.array(ds.targets)
assert len(y)==10000
files=sorted((raw/'cohort').glob('smallcnn*__metrics.npy'))
assert len(files)==18
for f in files:
    log=np.load(f)
    w=np.load(f.with_name(f.name.replace('__metrics','')),mmap_mode='r')
    model=SmallCNN().eval()
    with torch.inference_mode():
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w[-1].copy()),model.parameters())
        z=torch.cat([model(v) for v in x.split(256)]).numpy()
    pred=z.argmax(1).astype(np.uint8)
    np.save(dest/f.name.replace('__metrics','__predictions'),pred)
    print(f.name,round(float(log[-1,-1])*100),int((pred==y).sum()),flush=True)
