"""Paired prospective runs. All evaluation is after the last update of each epoch."""

import hashlib
import json
import math
import os
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch as t
from models import (
    DATASETS,
    INPUTS,
    WORK,
    checkpoint_steps,
    epoch_seed,
    get_dataset,
    get_model,
    get_optimizer,
)
from torch.nn.utils import parameters_to_vector as flat

OUT = WORK / "sampling"
AR = ["mlp2_mnist", "smallcnn_cifar10"]


def save_json(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def hashbytes(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def mmap(p, shape, resume):
    return np.lib.format.open_memmap(p, mode="r+" if resume else "w+", dtype="f4", shape=shape)


def assign(model, vec):
    with t.no_grad():
        for p, x in zip(model.parameters(), vec.split([q.numel() for q in model.parameters()])):
            p.copy_(x.view_as(p))


def data(arch):
    root = str(DATASETS)
    tr = get_dataset(arch, True, root)
    te = get_dataset(arch, False, root)
    sel = np.load(INPUTS / "panels/A" / (arch + "_panelA.npz"))
    ids = sel["ids"]
    np.testing.assert_array_equal(np.asarray(te.targets)[ids], sel["labels"])
    xp = t.stack([te[int(i)][0] for i in ids]).cuda()
    y = t.as_tensor(tr.targets, device="cuda", dtype=t.long)
    x = t.as_tensor(tr.data, device="cuda")
    if arch == AR[0]:
        x = x[:, None].float().div_(255).sub_(0.1307).div_(0.3081)
    else:
        x = t.nn.functional.pad(x, (0, 0, 4, 4, 4, 4))
    return x, y, xp, sel["labels"], ids


def train(arch, optname, repeat, ds):
    cnn = arch == AR[1]
    seed = 171201 + int(cnn)
    x, y, xp, labels, ids = ds
    folder = OUT / (arch + "__" + optname)
    folder.mkdir(exist_ok=True)
    tag = "replay" if repeat else "dense"
    final = folder / (tag + ".json")
    if final.exists():
        return
    state = folder / (tag + ".pt")
    resume = state.exists()
    t.manual_seed(seed)
    model = get_model(arch).cuda()
    if cnn:
        assert isinstance(model.f[-1], t.nn.AdaptiveAvgPool2d)
        sample = t.randn(
            2, 64, 8, 8, device="cuda", generator=t.Generator(device="cuda").manual_seed(51)
        )
        new = t.nn.AvgPool2d(2)
        t.testing.assert_close(new(sample), model.f[-1](sample), rtol=1e-6, atol=1e-6)
        model.f[-1] = new
    params = list(model.parameters())
    opt = get_optimizer(optname, model)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
    N = len(y)
    n = math.ceil(N / 512)
    steps = checkpoint_steps(n, 10)
    targets = list(range(55, 76)) + (list(range(91, 111)) if cnn else [])
    D = sum(p.numel() for p in params)
    if not repeat:
        weights = mmap(folder / "weights.npy", (2001, D), resume)
        logits = mmap(folder / "logits.npy", (2000, 2000, 10), resume)
        np.savez(folder / "panel.npz", labels=labels, ids=ids, steps=steps)
        if not resume:
            weights[0] = flat(params).detach().cpu().numpy()
    else:
        weights = np.load(folder / "weights.npy", mmap_mode="r")
        record = json.loads((folder / "dense.json").read_text())
        old = np.load(folder / "dense_steps.npz")
        assert weights[0].tobytes() == flat(params).detach().cpu().numpy().tobytes()
    info = dict(
        arch=arch,
        optimizer=optname,
        seed=seed,
        device=t.cuda.get_device_name(),
        torch=str(t.__version__),
        cuda=t.version.cuda,
        cudnn=t.backends.cudnn.version(),
        parameters=D,
        n=n,
        steps=steps,
        targets=targets,
        epochs=[],
    )
    losses = np.zeros((200, n), "f4")
    norms = np.zeros_like(losses)
    if resume:
        ck = t.load(state, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        info = ck["info"]
        losses = ck["losses"]
        norms = ck["norms"]
        del ck
    if cnn:
        means = t.tensor([0.4914, 0.4822, 0.4465], device="cuda")
        std = t.tensor([0.2470, 0.2435, 0.2616], device="cuda")
        grid = t.arange(32, device="cuda")
    eval_model = get_model(arch).cuda().eval()
    if cnn:
        eval_model.f[-1] = t.nn.AvgPool2d(2)
    t.cuda.reset_peak_memory_stats()
    for epoch in range(len(info["epochs"]) + 1, 201):
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        g = t.Generator(device="cuda").manual_seed(epoch_seed(seed, epoch))
        order = t.randperm(N, device="cuda", generator=g)
        orderhash = hashbytes(t.stack([order, y[order]]).cpu().numpy())
        aughash = ""
        if cnn:
            crop = t.randint(9, (N, 2), device="cuda", generator=g)
            flip = t.randint(2, (N,), device="cuda", generator=g)
            aughash = hashbytes(t.cat([crop, flip[:, None]], 1).cpu().numpy())
        target = (epoch in targets) and not repeat
        with t.no_grad():
            prev = flat(params)
            snapshots = [prev] if target else []
        stats = t.empty(n, 2, device="cuda")
        for j, idx in enumerate(order.split(512)):
            if cnn:
                off = crop[j * 512 : j * 512 + len(idx)]
                rev = flip[j * 512 : j * 512 + len(idx)]
                yy = off[:, 0, None] + grid
                xx = off[:, 1, None] + t.where(rev[:, None].bool(), 31 - grid, grid)
                xb = x[idx[:, None, None], yy[:, :, None], xx[:, None, :]]
                xb = ((xb.float() / 255 - means) / std).permute(0, 3, 1, 2).contiguous()
            else:
                xb = x[idx]
            opt.zero_grad(set_to_none=True)
            loss = t.nn.functional.cross_entropy(model(xb), y[idx])
            loss.backward()
            opt.step()
            with t.no_grad():
                stats[j, 0] = loss
                if not repeat:
                    now = flat(params)
                    stats[j, 1] = (now - prev).norm()
                    prev = now
                    if target or j + 1 in steps:
                        snapshots.append(now)
        sched.step()
        losses[epoch - 1] = stats[:, 0].cpu().numpy()
        assert np.isfinite(losses[epoch - 1]).all()
        meta = dict(
            epoch=epoch,
            lr=lr,
            order=orderhash,
            aug=aughash,
            mean_loss=float(losses[epoch - 1].mean()),
        )
        if repeat:
            orig = record["epochs"][epoch - 1]
            assert all(orig[k] == v for k, v in meta.items()), (folder, epoch)
            assert losses[epoch - 1].tobytes() == old["losses"][epoch - 1].tobytes()
            assert flat(params).detach().cpu().numpy().tobytes() == weights[10 * epoch].tobytes(), (
                folder,
                epoch,
            )
        else:
            norms[epoch - 1] = stats[:, 1].cpu().numpy()
            assert np.isfinite(norms[epoch - 1]).all()
            with t.inference_mode():
                rng = t.cuda.get_rng_state()
                W = t.stack(snapshots)
                take = steps if target else list(range(10))
                i = (epoch - 1) * 10
                weights[i + 1 : i + 11] = W[take].cpu().numpy()
                zz = t.empty((len(W), 2000, 10), device="cuda")
                for k, vec in enumerate(W):
                    assign(eval_model, vec)
                    zz[k] = eval_model(xp)
                z = zz.cpu().numpy()
                assert np.isfinite(z).all()
                logits[i : i + 10] = z[take]
                meta["panel_accuracy"] = float(np.mean(z[-1].argmax(1) == labels))
                assert t.equal(rng, t.cuda.get_rng_state())
                if target:
                    h = W.double() - W[:1].double()
                    gram = (h @ h.T).cpu().numpy()
                    v = gram.diagonal()
                    dist = np.sqrt(np.maximum(v[:, None] + v[None, :] - 2 * gram, 0))
                    np.testing.assert_allclose(
                        np.diag(dist, 1), norms[epoch - 1], rtol=5e-5, atol=1e-7
                    )
                    np.savez(folder / f"epoch{epoch}.npz", logits=z, weight=dist)
                    del h
                del W, zz, vec, snapshots
        meta["seconds"] = time.monotonic() - start
        info["epochs"].append(meta)
        if epoch % 5 == 0 or epoch == 1:
            if not repeat:
                weights.flush()
                logits.flush()
            tmp = state.with_suffix(".tmp")
            t.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    info=info,
                    losses=losses,
                    norms=norms,
                ),
                tmp,
            )
            tmp.replace(state)
            print(
                folder.name,
                tag,
                epoch,
                round(meta["seconds"], 2),
                round(meta["mean_loss"], 4),
                flush=True,
            )
    info["max_gpu_bytes"] = t.cuda.max_memory_allocated()
    np.savez(folder / (tag + "_steps.npz"), losses=losses, **({} if repeat else dict(norms=norms)))
    save_json(final, info)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t.use_deterministic_algorithms(True)
    t.backends.cudnn.benchmark = False
    t.backends.cuda.matmul.allow_tf32 = False
    t.set_num_threads(2)
    for arch in AR:
        ds = data(arch)
        for opt in ("adamw", "sgd"):
            for repeat in (False, True):
                train(arch, opt, repeat, ds)
        del ds
