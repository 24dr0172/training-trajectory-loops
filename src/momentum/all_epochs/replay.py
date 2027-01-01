"""Replay the local matched SGD momentum arm with the original deterministic CIFAR-10 stream.

Run from the project root using the original CUDA environment. No download.
Supply a new output directory. Every epoch is checked against *all* archived weights
and all 98 batch losses. This does not modify any original file.
"""
import os,sys,hashlib,random,json,time
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from datetime import datetime
base=Path('03_RAW_RESEARCH_DATA').resolve()
root=base/'Raw_trajectories/Follow_up_studies/5_matched_CNNs'
output=Path(sys.argv[1]).resolve()
output.mkdir(exist_ok=True)
os.environ['CIFAR_ROOT']=str(base/'rebuild/data')
for row in (root/'frozen.sha256').read_text().splitlines():
    h,f=row.split('  ')
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
sys.path.insert(0,str(root))
import train
from train import t,F,flat,digest,torchvision
assert __debug__ and t.cuda.is_available() and train.ROOT==root
def report(*args):
    print(datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
def scan(D):
    i,k=np.triu_indices(99,2)
    p=np.maximum.accumulate(np.triu(D),axis=1)[i,k]
    ratio=np.divide(D[i,k],p,out=np.ones(len(i)),where=p>0)
    q=ratio.argmin()
    return int((1.-ratio>1e-6).sum()),float(1-ratio[q]),int(i[q]),int(k[q])
def one(seed,data):
    folder=root/'runs'/f'cos90_{seed}'
    target=output/f'cos90_{seed}.npz'
    assert not target.exists()
    meta=json.loads((folder/'start.json').read_text())
    log=json.loads((folder/'epochs.json').read_text())
    assert len(log)==200
    for k,v in dict(device=t.cuda.get_device_name(),torch=str(t.__version__),torchvision=str(torchvision.__version__),
        cuda=t.version.cuda,cudnn=t.backends.cudnn.version(),cudnn_tf32=t.backends.cudnn.allow_tf32,
        deterministic=t.are_deterministic_algorithms_enabled(),seed=seed,momentum=.9).items():
        assert meta[k]==v,(k,meta[k],v)
    x,y,v,w,panel,mean,sd=data
    t.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model=train.model_for('cos90')
    params=list(model.parameters())
    init=flat(params).detach().cpu().numpy()
    assert digest(init)==meta['initial_hash'] and init.tobytes()==np.load(folder/'initial.npy').tobytes()
    assert not list(model.buffers())
    opt=t.optim.SGD(params,lr=.01,momentum=.90)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200)
    grid=t.arange(32,device='cuda')
    distances=[]
    matched=0
    losses_all=[]
    rows=[]
    ivals=np.triu_indices(99,1)
    report('Starting seed',seed)
    t0=time.monotonic()
    for e,ref in enumerate(log,1):
        assert ref['epoch']==e and opt.param_groups[0]['lr']==ref['rate']
        g=t.Generator(device='cuda').manual_seed((seed*1_000_003+e*7_919)%(2**63-1))
        order=t.randperm(len(y),device='cuda',generator=g)
        crop=t.randint(9,(len(y),2),device='cuda',generator=g)
        flip=t.randint(2,(len(y),),device='cuda',generator=g)
        assert digest(t.stack([order,y[order]]).cpu().numpy())==ref['order']
        assert digest(t.cat([crop,flip[:,None]],1).cpu().numpy())==ref['augmentation']
        model.train()
        losses=t.empty(98,device='cuda')
        states=[flat(params).detach()]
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
            states.append(flat(params).detach())
        assert j==97 and len(idx)==336 and len(states)==99
        sched.step()
        W=t.stack(states)
        del states
        with np.load(folder/f'epoch{e:03d}.npz',allow_pickle=False) as a:
            slots=a['steps']
            assert slots.tolist()==(list(range(99)) if e in train.TARGETS else train.SLOTS)
            original=a['weights']
            recovered=W[slots.tolist()].cpu().numpy()
            assert np.array_equal(original.view('uint32'),recovered.view('uint32')),(seed,e,'weight mismatch',float(np.max(abs(original-recovered))))
            assert np.array_equal(a['losses'].view('uint32'),losses.cpu().numpy().view('uint32')),(seed,e,'loss mismatch')
            matched+=len(slots)
            del original,recovered
            h=W.double()-W[0].double()
            gram=(h@h.T).cpu().numpy()
            diag=gram.diagonal()
            D=np.sqrt(np.maximum(diag[:,None]+diag[None,:]-2*gram,0))
            np.fill_diagonal(D,0.)
            assert np.isfinite(D).all() and np.max(abs(D-D.T))<1e-10
            if e in train.TARGETS:
                np.testing.assert_allclose(D,a['distances'],atol=1e-12,rtol=1e-10)
            del h
        distances.append(D[ivals].copy())
        losses_all.append(losses.cpu().numpy())
        number,R,i,k=scan(D)
        if number:
            j=i+int(D[i,i:k+1].argmax())
            z=W[[i,j,k]].cpu().numpy().astype('float64')
            before=float(np.linalg.norm(z[1]-z[0]))
            after=float(np.linalg.norm(z[2]-z[0]))
            assert abs(1-after/before-R)<1e-10,(e,i,j,k,before,after,R)
            rows.append((e,i,j,k,R,number,before,after))
            report('Weight return',seed,rows[-1])
        del W,losses
        if e==1 or e%20==0:report(seed,e,'of 200 verified',round(time.monotonic()-t0,1),'seconds',matched,'original weight states',len(rows),'positive epochs')
    assert matched==41*99+159*10 and len(distances)==200
    state=t.load(folder/'resume.pt',map_location='cpu',weights_only=True)
    assert len(state['epochs'])==200
    assert all(t.equal(a.cpu(),state['model'][k]) for k,a in model.state_dict().items())
    for k,dct in opt.state_dict()['state'].items():
        assert t.equal(dct['momentum_buffer'].cpu(),state['optimizer']['state'][k]['momentum_buffer'])
    np.savez(target,seed=seed,epochs=np.arange(1,201),steps=np.arange(99),distances=np.array(distances),
             losses=np.array(losses_all),archive_matches=matched,witnesses=np.array(rows).reshape(-1,8))
    report('Verified seed',seed,'positive epochs',len(rows),'elapsed',round(time.monotonic()-t0,1))
if __name__=='__main__':
    report('Exploratory replay',t.cuda.get_device_name(),t.__version__)
    data=train.inputs()
    for seed in [221404,221401,221402,221403,221405]:
        if not (output/f'cos90_{seed}.npz').exists():one(seed,data)
    report('Finished all seeds')
