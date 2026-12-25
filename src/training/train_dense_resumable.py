import os
from pathlib import Path

import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

LR_SGD = 0.01
LR_ADAM = 1e-3


class MLP2(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10)
        )

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Linear(1024, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.c(self.f(x))


def get_model(arch: str) -> nn.Module:
    if arch == "mlp2_mnist":
        return MLP2()
    if arch == "smallcnn_cifar10":
        return SmallCNN()
    if arch == "resnet18_cifar10":
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Linear(512, 10)
        m.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        return m
    raise ValueError(arch)


def get_dataset(arch: str, train: bool, root: str):
    if arch == "mlp2_mnist":
        tfm = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
        )
        return torchvision.datasets.MNIST(root, train=train, download=True, transform=tfm)
    norm = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    if train:
        tfm = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                norm,
            ]
        )
    else:
        tfm = transforms.Compose([transforms.ToTensor(), norm])
    return torchvision.datasets.CIFAR10(root, train=train, download=True, transform=tfm)


def get_optimizer(name: str, model: nn.Module) -> optim.Optimizer:
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=LR_SGD, momentum=0.0)
    if name == "sgd_momentum":
        return optim.SGD(model.parameters(), lr=LR_SGD, momentum=0.9)
    if name == "adam":
        return optim.Adam(model.parameters(), lr=LR_ADAM)
    if name == "adamw":
        return optim.AdamW(model.parameters(), lr=LR_ADAM, weight_decay=1e-2)
    raise ValueError(name)


def epoch_seed(seed: int, epoch: int) -> int:
    # The data order and augmentation of each epoch depend only on (seed, epoch).
    return (seed * 1_000_003 + epoch * 7_919) % (2**63 - 1)


def checkpoint_steps(steps_per_epoch: int, k: int) -> list[int]:
    """1-based step indices within an epoch after which a checkpoint is taken.
    They are evenly spaced, and the last one is always the epoch end."""
    if k > steps_per_epoch:
        raise ValueError(f"K={k} exceeds steps per epoch={steps_per_epoch}")
    pts = sorted({int(round(j * steps_per_epoch / k)) for j in range(1, k + 1)})
    if len(pts) != k or pts[-1] != steps_per_epoch:
        raise RuntimeError(f"bad checkpoint schedule {pts}")
    return pts


ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "data"
WORK = Path(os.environ.get("PH_WORK", ROOT / "work")).resolve()
DATASETS = Path(os.environ.get("PH_DATASETS", WORK / "datasets")).resolve()
