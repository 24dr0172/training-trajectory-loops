"""Verify the recorded CIFAR-10 training plans against the supplied dataset and run directories on a GPU. This check does not train or evaluate models, download data or change model files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torchvision.datasets import CIFAR10

project = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project/'training'))
from train_dense_resumable import get_model, epoch_seed

def digest(t):
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()

def verify(dataset, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    labels = CIFAR10(str(dataset),train=True,download=False).targets
    y = torch.tensor(labels,device='cuda',dtype=torch.long)
    n = len(y)
    assert n==50000
    for seed in range(171301,171306):
        folder=out/('smallcnn_cifar10__sgd__seed'+str(seed))
        meta=json.loads((folder/'dense.json').read_text())
        assert len(meta['epochs'])==200 and seed==meta['seed']
        torch.manual_seed(seed)
        model=get_model('smallcnn_cifar10')
        initial=torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
        np.testing.assert_array_equal(initial,np.load(folder/'weights.npy',mmap_mode='r')[0])
        for epoch,row in enumerate(meta['epochs'],1):
            assert row['epoch']==epoch
            g = torch.Generator(device='cuda').manual_seed(epoch_seed(seed,epoch))
            order=torch.randperm(n,device='cuda',generator=g)
            assert digest(torch.stack([order,y[order]]))==row['order']
            crop=torch.randint(9,(n,2),device='cuda',generator=g)
            flip=torch.randint(2,(n,),device='cuda',generator=g)
            assert digest(torch.cat([crop,flip[:,None]],1))==row['aug']
        print('Verified',seed,'initial weights and 200 order, label, crop and flip records.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    verify(args.dataset,args.out)
