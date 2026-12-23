"""Run a selected 200-epoch training recipe."""

import argparse
import random

import numpy as np
import torch
from models import (
    DATASETS,
    INPUTS,
    WORK,
    get_dataset,
    get_model,
    get_optimizer,
)

STRESS = {"extreme_momentum": (512, 0.03, 0.99), "edge_of_stability": (2048, 0.08, 0.0)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def loaders(arch, batch, seed, stress):
    for train in (True, False):
        dataset = get_dataset(arch, train, str(DATASETS))
        g = torch.Generator().manual_seed(seed + (100 if train else 200)) if stress else None
        yield torch.utils.data.DataLoader(
            dataset,
            batch_size=batch,
            shuffle=train,
            num_workers=4,
            persistent_workers=True,
            pin_memory=DEVICE == "cuda",
            generator=g,
        )


def train(run):
    arch, recipe, seed_text = run.split("__")
    seed = int(seed_text.removeprefix("seed"))
    stress = recipe in STRESS
    if stress:
        arch = "smallcnn_cifar10"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = get_model(arch).to(DEVICE)
    if stress:
        batch, lr, momentum = STRESS[recipe]
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    else:
        batch = 512
        optimizer = get_optimizer(recipe, model)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    train_data, test_data = loaders(arch, batch, seed, stress)
    folder = WORK / "cohort"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / (run + ".npy")).exists():
        raise FileExistsError("Choose a fresh PH_WORK directory for this run.")
    n = sum(p.numel() for p in model.parameters())
    states = np.lib.format.open_memmap(
        folder / (run + ".npy"), mode="w+", dtype="f4", shape=(200, n)
    )
    metrics = []
    for epoch in range(200):
        model.train()
        total = 0.0
        for x, y in train_data:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            optimizer.step()
            total += loss.item()
        if not stress:
            schedule.step()
        with torch.no_grad():
            states[epoch] = torch.nn.utils.parameters_to_vector(model.parameters()).cpu().numpy()
            model.eval()
            correct = 0
            validation = 0.0
            for x, y in test_data:
                z = model(x.to(DEVICE))
                correct += int((z.argmax(1).cpu() == y).sum())
                validation += torch.nn.functional.cross_entropy(z, y.to(DEVICE)).item()
        metrics.append(
            [total / len(train_data)]
            + ([validation / len(test_data)] if stress else [])
            + [100 * correct / len(test_data.dataset)]
        )
        print(run, epoch + 1, metrics[-1], flush=True)
    states.flush()
    np.save(folder / (run + "__metrics.npy"), np.asarray(metrics, dtype="f4"))


if __name__ == "__main__":
    import csv
    with (INPUTS / "cohort/recipes.csv").open() as f:
        names = [r["run"] for r in csv.DictReader(f)]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=names)
    torch.set_num_threads(4)
    train(parser.parse_args().run)
