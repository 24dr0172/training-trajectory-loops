"""Train one declared study at a time. Only local, integrity-checked CIFAR-10 is used."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from pathlib import Path
import hashlib, json, math, platform, random, time, sys
from datetime import datetime
import numpy as np
import torch as t
import torch.nn.functional as F
import torchvision
from torch.nn.utils import parameters_to_vector as flat
from source.models import SmallCNN
from source.train_resnet20 import network

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"runs"
SLOTS=[10,20,29,39,49,59,69,78,88,98]
TARGETS=list(range(55,76))+list(range(91,111))
JOBS=([('plain',s) for s in range(221401,221406)] +
      [(a,s) for s in range(221201,221211) for a in ('m99','m90')] +
      [('resnet',s) for s in range(221301,221304)])
assert len(JOBS)==len(set(JOBS))==28

def stamp():
    return datetime.now().astimezone().isoformat()
def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()
def save(p,o):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
    q.replace(p)
def report(message):
    print(stamp(),message,flush=True)
def inputs():
    t.set_num_threads(2)
    t.use_deterministic_algorithms(True)
    t.backends.cudnn.benchmark=False
    t.backends.cudnn.deterministic=True
    t.backends.cuda.matmul.allow_tf32=False
    data=ROOT.parent/'rebuild/data'
    train,test=[torchvision.datasets.CIFAR10(str(data),train=v,download=False) for v in (True,False)]
    mean=t.tensor([.4914,.4822,.4465],device='cuda')
    sd=t.tensor([.2470,.2435,.2616],device='cuda')
    with np.load(ROOT/'panel.npz') as a:
        ids=a['ids'].astype(np.int64)
        np.testing.assert_array_equal(a['labels'],np.array(test.targets)[ids])
        assert len(np.unique(ids))==2000
    x=F.pad(t.as_tensor(train.data,device='cuda'),(0,0,4,4,4,4))
    y=t.as_tensor(train.targets,device='cuda')
    v=((t.as_tensor(test.data,device='cuda').float()/255-mean)/sd).permute(0,3,1,2).contiguous()
    w=t.as_tensor(test.targets,device='cuda')
    assert x.shape==(50000,40,40,3) and v.shape==(10000,3,32,32)
    return x,y,v,w,v[ids],mean,sd

def model_for(arm):
    if arm=='resnet':
        return network().cuda()
    m=SmallCNN()
    m.f[-1]=t.nn.AvgPool2d(2)
    return m.cuda()

def train(arm,seed,ds,folder,trial=False):
    assert (arm,seed) in JOBS or (trial and seed==919101)
    folder.mkdir(parents=True,exist_ok=True)
    x,y,v,w,panel,mean,sd=ds
    t.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model=model_for(arm)
    params=list(model.parameters())
    init=flat(params).detach().cpu().numpy()
    width=len(init)
    assert width==(269722 if arm=='resnet' else 321290)
    mom={'plain':0.,'m99':.99,'m90':.9,'resnet':.99}[arm]
    plain=arm=='plain'
    opt=t.optim.SGD(params,lr=.01 if plain else .03,momentum=mom)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200) if plain else None
    grid=t.arange(32,device='cuda')
    meta=dict(seed=seed,arm=arm,start=stamp(),device=t.cuda.get_device_name(),torch=str(t.__version__),
              python=platform.python_version(),numpy=np.__version__,torchvision=str(torchvision.__version__),
              cuda=t.version.cuda,cudnn=t.backends.cudnn.version(),cudnn_tf32=t.backends.cudnn.allow_tf32,
              deterministic=t.are_deterministic_algorithms_enabled(),initial_hash=digest(init),
              params=[(k,list(a.shape)) for k,a in model.named_parameters()],
              buffers=[(k,list(a.shape)) for k,a in model.named_buffers()],momentum=mom,
              epochs=1 if trial else 200,batch=512,saves=SLOTS if plain else [98],
              trial=trial,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    state=folder/'resume.pt'
    log=[]
    if (folder/'start.json').exists():
        saved=json.loads((folder/'start.json').read_text())
        for name in ('initial_hash','arm','seed','trial','torch','code_sha256'):
            assert meta[name]==saved[name],name
        if state.exists():
            ck=t.load(state,map_location='cpu',weights_only=True)
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            if plain:sched.load_state_dict(ck['schedule'])
            t.set_rng_state(ck['cpu_rng'])
            t.cuda.set_rng_state(ck['gpu_rng'])
            log=ck['epochs']
            report(f"Resuming {folder.name} after epoch {len(log)}")
    else:
        np.save(folder/'initial.npy',init)
        save(folder/'start.json',meta)
    t.cuda.reset_peak_memory_stats()
    for e in range(len(log)+1,meta['epochs']+1):
        start=time.monotonic()
        full=plain and (trial or e in TARGETS)
        lr=opt.param_groups[0]['lr']
        g=t.Generator(device='cuda').manual_seed((seed*1_000_003+e*7_919)%(2**63-1))
        order=t.randperm(len(y),device='cuda',generator=g)
        crop=t.randint(9,(len(y),2),device='cuda',generator=g)
        flip=t.randint(2,(len(y),),device='cuda',generator=g)
        order_hash=digest(t.stack([order,y[order]]).cpu().numpy())
        aug_hash=digest(t.cat([crop,flip[:,None]],1).cpu().numpy())
        capture=set(range(99) if full else meta['saves'])
        model.train()
        losses=t.empty(98,device='cuda')
        states=[]; scores=[]; buffers=[]
        @t.no_grad()
        def record():
            model.eval()
            states.append(flat(params))
            scores.append(t.cat([model(vb) for vb in panel.split(500)]))
            if arm=='resnet':buffers.append(flat([buf.float().reshape(-1) for buf in model.buffers()]))
            model.train()
        if full:record()
        for j,idx in enumerate(order.split(512)):
            sl=slice(512*j,512*j+len(idx))
            yy=crop[sl,0,None]+grid
            xx=crop[sl,1,None]+t.where(flip[sl,None].bool(),31-grid,grid)
            xb=x[idx[:,None,None],yy[:,:,None],xx[:,None,:]]
            xb=((xb.float()/255-mean)/sd).permute(0,3,1,2).contiguous()
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(xb),y[idx])
            loss.backward()
            opt.step()
            losses[j]=loss.detach()
            if j+1 in capture:record()
        assert j==97 and len(idx)==336 and len(states)==len(capture)
        if plain:sched.step()
        model.eval()
        with t.no_grad():
            pred=t.cat([model(batch) for batch in v.split(500)])
            acc=float((pred.argmax(1)==w).sum().item()/100)
            test_loss=float(F.cross_entropy(pred,w))
            W=t.stack(states)
            Z=t.stack(scores)
            if not all(t.isfinite(a).all().item() for a in [losses,W,Z,pred]):
                save(folder/'failed.json',dict(epoch=e,time=stamp(),reason='Nonfinite weights, loss or scores'))
                return
            aux={}
            if buffers:aux['buffers']=t.stack(buffers).cpu().numpy()
            if full:
                h=(W.double()-W[0].double())
                gram=(h@h.T).cpu().numpy()
                diag=gram.diagonal()
                aux['distances']=np.sqrt(np.maximum(diag[:,None]+diag[None,:]-2*gram,0))
                np.fill_diagonal(aux['distances'],0.)
                del h
            tmp=folder/'epoch.tmp.npz'
            np.savez(tmp,weights=W.cpu().numpy(),logits=Z.cpu().numpy(),steps=sorted(capture),
                     losses=losses.cpu().numpy(),**aux)
            tmp.replace(folder/f'epoch{e:03d}.npz')
            del W,Z,states,scores
        log.append(dict(epoch=e,rate=lr,order=order_hash,augmentation=aug_hash,
                        training_loss=float(losses.mean()),test_loss=test_loss,accuracy_pct=acc,
                        seconds=round(time.monotonic()-start,3),peak_memory=t.cuda.max_memory_allocated()))
        tmp=folder/'state.tmp'
        t.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
                    schedule=sched.state_dict() if plain else None,epochs=log,
                    cpu_rng=t.get_rng_state(),gpu_rng=t.cuda.get_rng_state()),tmp)
        tmp.replace(state)
        save(folder/'epochs.json',log)
        if e==1 or e%5==0:report(f'{folder.name} {e}/{meta["epochs"]} epochs, {log[-1]["seconds"]} seconds')
    with np.load(folder/f'epoch{len(log):03d}.npz') as a:
        np.testing.assert_array_equal(a['weights'][-1],flat(params).detach().cpu().numpy())
        if arm=='resnet':
            assert a['buffers'].shape==(1,1395)
            np.testing.assert_array_equal(a['buffers'][-1],flat([b.float().reshape(-1) for b in model.buffers()]).cpu().numpy())
    check=model_for(arm)
    check.load_state_dict(t.load(state,map_location='cpu',weights_only=True)['model'])
    check.eval()
    with t.no_grad():t.testing.assert_close(check(panel[:500]),model(panel[:500]),rtol=0,atol=0)
    save(folder/'trained.json',dict(end=stamp(),epochs=len(log),max_gpu_bytes=t.cuda.max_memory_allocated()))
    report(f'Training completed for {folder.name}')
