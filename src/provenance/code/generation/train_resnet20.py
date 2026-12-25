"""CIFAR-10 ResNet-20. CUDA training only. The offline reproduction does not import torch."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from datetime import datetime
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torchvision

SEEDS = (19001, 19002, 19003)
BATCH, EPOCHS = 500, 200
ROOT = Path(__file__).resolve().parents[2]


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.down = a != b
        self.seq = nn.Sequential(
            nn.Conv2d(a,b,3,2 if self.down else 1,1,bias=False), nn.BatchNorm2d(b),
            nn.ReLU(inplace=True), nn.Conv2d(b,b,3,1,1,bias=False), nn.BatchNorm2d(b))

    def forward(self,x):
        residual = x
        if self.down:
            pad = x.size(1)//2
            residual = F.pad(x[:,:,::2,::2], (0,0,0,0,pad,pad))
        return F.relu(self.seq(x) + residual)


def network():
    layers = [nn.Conv2d(3,16,3,1,1,bias=False),nn.BatchNorm2d(16),nn.ReLU(inplace=True)]
    a = 16
    for b in (16,32,64):
        for _ in range(3):
            layers.append(Block(a,b))
            a = b
    net = nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,10))
    for layer in net.modules():
        if isinstance(layer,nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight,mode='fan_out',nonlinearity='relu')
    return net


def filehash(f):
    with f.open('rb') as g:
        return hashlib.file_digest(g,'sha256').hexdigest()


def save_json(f,d):
    tmp = f.with_suffix('.part')
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(f)


def time_now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def tensors(data):
    # Torchvision verifies the batch checksums before use. No network calls during training.
    a,b = [torchvision.datasets.CIFAR10(str(data), train=t, download=False) for t in (True,False)]
    x = F.pad(torch.as_tensor(a.data,device='cuda'),(0,0,4,4,4,4))
    y = torch.tensor(a.targets,device='cuda')
    v = torch.as_tensor(b.data,device='cuda')
    w = torch.tensor(b.targets,device='cuda')
    assert x.shape==(50000,40,40,3) and len(v)==10000
    return x,y,v,w


def train(seed,folder,arrays,lock):
    dest = folder/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():
        assert json.loads((dest/'complete.json').read_text())['lock']==lock
        print('Already complete',seed,flush=True)
        return
    start = time.monotonic()
    x,y,v,w = arrays
    torch.manual_seed(seed)
    model = network().to(device='cuda',memory_format=torch.channels_last)
    params = list(model.parameters())
    buffers = list(model.buffers())
    D = sum(p.numel() for p in params)
    C = sum(p.numel() for p in buffers)
    assert D == 269722, D
    state = dest/'resume.pt'
    resume = state.exists()

    def record(name,width):
        f = dest/name
        if f.exists() and not resume:
            if not (dest/'start.json').exists() or json.loads((dest/'start.json').read_text())['lock']!=lock:
                raise RuntimeError('Use a fresh output folder')
        return np.lib.format.open_memmap(f,mode='r+' if resume else 'w+',dtype='float32',
                                         shape=(2000,width))
    if not resume:
        save_json(dest/'start.json',dict(seed=seed,lock=lock,start=time_now(),weights=D,buffers=C,
                      parameters=[(k,list(a.shape)) for k,a in model.named_parameters()],
                      named_buffers=[(k,list(a.shape)) for k,a in model.named_buffers()],
                      torch=str(torch.__version__),torchvision=str(torchvision.__version__),
                      numpy=np.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                      gpu=torch.cuda.get_device_name(),precision='FP32 parameters, BF16 autocast'))
    else:
        assert json.loads((dest/'start.json').read_text())['lock']==lock
    hist, bn = record('weights.npy',D), record('buffers.npy',C)
    lr = torch.tensor(.001,device='cuda')
    opt = torch.optim.AdamW(params,lr=lr,weight_decay=.01,capturable=True,fused=True)
    norm = torch.tensor([.4914,.4822,.4465],device='cuda')
    sd = torch.tensor([.2470,.2435,.2616],device='cuda')
    pix = torch.arange(32,device='cuda')
    spec = torch.zeros((4,BATCH),device='cuda',dtype=torch.long)
    spec[0].copy_(torch.arange(BATCH,device='cuda'))
    saved = {k:t.clone() for k,t in model.state_dict().items()}

    def step():
        opt.zero_grad(set_to_none=True)
        ix,dy,dx,flip = spec.unbind(0)
        row = dy[:,None,None]+pix[None,:,None]
        col = dx[:,None,None]+torch.where(flip[:,None,None]>0,31-pix,pix)
        crops = x[ix[:,None,None],row,col]
        inputs = ((crops.float()/255 - norm)/sd).permute(0,3,1,2)
        labels = y[ix]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(inputs)
            loss = F.cross_entropy(logits,labels)
        loss.backward()
        opt.step()
        return torch.stack([loss.detach(),(logits.detach().argmax(1)==labels).float().mean()])

    # Allocate the graph once. Restore every parameter, running buffer and optimizer state
    # in place after warmup, so no warmup update or BN statistic affects training.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(4):
            step()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g):
        metrics = step()
    model.load_state_dict(saved)
    for p in params:
        for t in opt.state[p].values():
            t.zero_()
    first,logs = 0,[]
    if resume:
        prior = torch.load(state,map_location='cuda',weights_only=True)
        assert prior['lock']==lock
        model.load_state_dict(prior['model'])
        for p,values in zip(params,prior['optimizer'],strict=True):
            for key,t in values.items():
                opt.state[p][key].copy_(t)
        first,logs = prior['epoch'],prior['logs']
        del prior
    del saved
    meters = torch.empty((100,2),device='cuda')
    snapshots = torch.empty((10,D),device='cuda')
    stats = torch.empty((10,C),device='cuda')
    def pack(output,ts):
        torch.cat([p.detach().reshape(-1) for p in ts],out=output)
    print(time_now(),'starting',seed,'at epoch',first+1,'parameters',D,flush=True)
    for e in range(first,EPOCHS):
        before = time.monotonic()
        rate = .0005*(1+math.cos(math.pi*e/EPOCHS))
        lr.fill_(rate)
        rng = np.random.default_rng([seed,e+1])
        plan = np.vstack([rng.permutation(50000),rng.integers(9,size=(2,50000)),
                          rng.integers(2,size=50000)]).astype('<i8')
        order = torch.as_tensor(plan.reshape(4,100,BATCH).transpose(1,0,2).copy(),device='cuda')
        for j in range(100):
            spec.copy_(order[j])
            g.replay()
            meters[j].copy_(metrics)
            if j%10==9:
                pack(snapshots[j//10],params)
                pack(stats[j//10],buffers)
        values = meters.mean(0).cpu().tolist()
        assert math.isfinite(values[0]) and int(opt.state[params[0]]['step'].item())==100*(e+1)
        assert all(int(a.item())==100*(e+1) for k,a in model.named_buffers() if k.endswith('num_batches_tracked'))
        offset=e*10
        hist[offset:offset+10]=snapshots.cpu().numpy()
        bn[offset:offset+10]=stats.cpu().numpy()
        assert np.isfinite(hist[offset:offset+10]).all() and np.isfinite(bn[offset:offset+10]).all()
        logs.append(dict(epoch=e+1,rate=rate,loss=values[0],train_accuracy=values[1],
                         order_and_crop_sha256=hashlib.sha256(plan.tobytes()).hexdigest()))
        if (e+1)%5==0 or e==0:
            hist.flush()
            bn.flush()
            temp = dest/'next.pt'
            torch.save(dict(lock=lock,epoch=e+1,model=model.state_dict(),
                            optimizer=[opt.state[p] for p in params],logs=logs),temp)
            temp.replace(state)
            save_json(dest/'epochs.json',logs)
            print(time_now(),seed,e+1,'loss %.5f accuracy %.4f'%(values[0],values[1]),
                  'epoch %.2fs elapsed %.1fs'%(time.monotonic()-before,time.monotonic()-start),flush=True)

    model.eval()
    correct = 0
    with torch.inference_mode():
        for i in range(0,len(v),BATCH):
            test=((v[i:i+BATCH].float()/255-norm)/sd).permute(0,3,1,2)
            correct += (model(test).argmax(1)==w[i:i+BATCH]).sum().item()
    info = dict(seed=seed,lock=lock,end=time_now(),test_correct=correct,test_size=len(w),
                epoch_count=len(logs),weights_sha256=filehash(dest/'weights.npy'),
                buffers_sha256=filehash(dest/'buffers.npy'),epochs_sha256=filehash(dest/'epochs.json'),
                max_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
    save_json(dest/'complete.json',info)
    print(time_now(),seed,'test correct',correct,'of',len(w),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    folder=args.run_dir.resolve()
    lock={f.name:filehash(f) for f in [Path(__file__),ROOT/'docs/resnet20_protocol.md',
                                       ROOT/'code/resnet20_controls.py']}
    arrays=tensors(folder/'datasets')
    for seed in SEEDS if args.seed is None else (args.seed,):
        train(seed,folder,arrays,lock)
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
