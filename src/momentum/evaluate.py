"""Optional CPU replay of final model accuracy with CIFAR-10 and PyTorch."""
import sys,json
from pathlib import Path
import numpy as np
import torch as t
from torchvision.datasets import CIFAR10
from source.models import SmallCNN
root=Path(__file__).resolve().parent
t.set_num_threads(2)
ds=CIFAR10(sys.argv[1],train=False,download=False)
x=((t.from_numpy(ds.data).float()/255-t.tensor([.4914,.4822,.4465]))/t.tensor([.2470,.2435,.2616])).permute(0,3,1,2).contiguous()
with t.no_grad():
    for folder in sorted((root/'records').iterdir()):
        net=SmallCNN().eval()
        net.f[-1]=t.nn.AvgPool2d(2)
        t.nn.utils.vector_to_parameters(t.from_numpy(np.load(folder/'final.npy')),net.parameters())
        n=int((t.cat([net(b) for b in x.split(128)]).argmax(1)==t.tensor(ds.targets)).sum())
        logged=round(json.loads((folder/'epochs.json').read_text())[-1]['accuracy_pct']*100)
        print(folder.name,'CPU correct',n,'logged GPU',logged,'out of 10000',flush=True)
