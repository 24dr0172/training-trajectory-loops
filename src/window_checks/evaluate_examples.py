"""Optional CPU evaluation with PyTorch and a local CIFAR-10 test set."""
from pathlib import Path
import sys
import numpy as np
import torch
from torchvision.datasets import CIFAR10
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'code'))
from generation.models import SmallCNN
from generation.train_resnet20 import network

def main(dataset):
    torch.set_num_threads(3)
    torch.manual_seed(0)
    ds=CIFAR10(str(dataset), train=False, download=False)
    with np.load(root/'data/panels/panel.npz') as data:
        ids=data['ids']
        labels=data['labels']
    np.testing.assert_array_equal(np.array(ds.targets)[ids],labels)
    x=torch.from_numpy(ds.data[ids]).float()/255
    x=(x-torch.tensor([.4914,.4822,.4465]))/torch.tensor([.247,.2435,.2616])
    x=x.permute(0,3,1,2).contiguous()
    dest=root/'work/example_logits'
    dest.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        for f in sorted((root/'window_checks/examples').glob('*.npz')):
            model=(network() if f.stem=='19001' else SmallCNN()).eval()
            outputs=[]
            with np.load(f) as record:
                for i,w in enumerate(record['weights']):
                    assert w.size==sum(p.numel() for p in model.parameters())
                    torch.nn.utils.vector_to_parameters(torch.from_numpy(w.copy()),model.parameters())
                    if 'buffers' in record.files:
                        b=torch.from_numpy(record['buffers'][i])
                        j=0
                        for t in model.buffers():
                            t.copy_(b[j:j+t.numel()].reshape(t.shape))
                            j+=t.numel()
                        assert j==b.numel()
                    z=torch.cat([model(chunk) for chunk in x.split(128)]).numpy()
                    assert z.shape==(2000,10) and np.isfinite(z).all()
                    outputs.append(z)
                np.savez(dest/f.name, ids=ids, labels=labels, saves=record['ids'], logits=np.stack(outputs))
                print(f.stem,record['ids'],flush=True)
if __name__=='__main__':
    main(Path(sys.argv[1]))
