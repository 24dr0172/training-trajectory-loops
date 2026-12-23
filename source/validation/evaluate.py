"""Evaluate the archived final states on a local CIFAR-10 test split."""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import CIFAR10

def main(data):
    folder=Path(__file__).resolve().parent
    root=folder.parent/'followup'
    states=folder/'states'
    if not __debug__:
        raise SystemExit('Use Python with assertions enabled.')
    sys.path.insert(0,str(root.resolve()))
    from source.models import SmallCNN
    from source.train_resnet20 import network
    torch.set_num_threads(2)
    test=CIFAR10(str(data),train=False,download=False)
    x=torch.from_numpy(test.data).float()/255
    x=((x-torch.tensor([.4914,.4822,.4465]))/torch.tensor([.2470,.2435,.2616])).permute(0,3,1,2).contiguous()
    y=np.asarray(test.targets)
    with np.load(root/'panel.npz') as panel:
        ix=panel['ids'].astype(int)
        np.testing.assert_array_equal(y[ix],panel['labels'])
    def evaluate(model,checkpoint,slot,inputs):
        weights=torch.from_numpy(checkpoint['weights'][slot].copy())
        assert weights.numel()==sum(p.numel() for p in model.parameters())
        torch.nn.utils.vector_to_parameters(weights,model.parameters())
        if 'buffers' in checkpoint:
            stored=torch.from_numpy(checkpoint['buffers'][slot])
            j=0
            for buf in model.buffers():
                buf.copy_(stored[j:j+buf.numel()].reshape_as(buf))
                j+=buf.numel()
            assert j==stored.numel()
        else:
            assert len(list(model.buffers()))==0
        return torch.cat([model(a) for a in inputs.split(128)]).numpy()
    with (root/'outcomes.csv').open(newline='') as handle: roster=list(csv.DictReader(handle))
    assert len(roster)==28
    print('arm,seed,logged_correct,cpu_correct,difference,changed_panel_labels,max_panel_logit_error',flush=True)
    with torch.inference_mode():
        for r in roster:
            assert r['status']=='complete'
            arm,seed=r['arm'],r['seed']
            folder=root/'records'/(arm+'_'+seed)
            meta=json.loads((folder/'start.json').read_text())
            model=network() if arm=='resnet' else SmallCNN()
            if arm!='resnet':model.f[-1]=torch.nn.AvgPool2d(2)
            model.eval()
            assert [[k,list(v.shape)] for k,v in model.named_parameters()]==meta['params']
            assert [[k,list(v.shape)] for k,v in model.named_buffers()]==meta['buffers']
            with np.load(states/(arm+'_'+seed+'.npz')) as record:
                assert record['steps'][-1]==98
                z=evaluate(model,record,-1,x)
                ref=record['logits'][-1]
                assert np.isfinite(z).all()
                error=np.max(np.abs(z[ix]-ref))
                changed=np.count_nonzero(z[ix].argmax(1)!=ref.argmax(1))
                old=round(float(r['accuracy_pct'])*100)
                new=int((z.argmax(1)==y).sum())
                print(arm,seed,old,new,new-old,changed,error,sep=',',flush=True)

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Use python -B validation/evaluate.py /path/to/CIFAR_ROOT')
    main(Path(sys.argv[1]))
