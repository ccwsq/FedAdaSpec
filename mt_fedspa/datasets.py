# -*- coding: utf-8 -*-
"""Datasets and Dirichlet Non-IID partitioning for MT-FedSPA validation."""
import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class IndexedDataset(Dataset):
    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        return self.base[int(self.indices[i])]


def build_datasets(name, data_root, augment=False):
    name = str(name).lower()
    if name == "mnist":
        tf = transforms.Compose([
            transforms.Resize(32),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.1307] * 3, [0.3081] * 3),
        ])
        train_ds = datasets.MNIST(root=data_root, train=True, download=False, transform=tf)
        test_ds = datasets.MNIST(root=data_root, train=False, download=False, transform=tf)
    elif name in ("cifar10", "cifar-10"):
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2023, 0.1994, 0.2010)
        test_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        aug_ops = []
        if augment:
            aug_ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        train_tf = transforms.Compose(aug_ops + [transforms.ToTensor(), transforms.Normalize(mean, std)])
        train_ds = datasets.CIFAR10(root=data_root, train=True, download=False, transform=train_tf)
        test_ds = datasets.CIFAR10(root=data_root, train=False, download=False, transform=test_tf)
    else:
        raise ValueError("Unsupported dataset: " + name)
    targets = getattr(train_ds, "targets", None)
    if targets is None:
        targets = getattr(train_ds, "labels")
    return train_ds, test_ds, np.asarray(targets)


def dirichlet_partition(labels, num_clients, alpha=0.5, seed=42):
    rng = np.random.default_rng(int(seed))
    labels = np.asarray(labels)
    parts = [[] for _ in range(num_clients)]
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        p = rng.dirichlet(np.ones(num_clients, dtype=np.float64) * float(alpha))
        cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
        for j, arr in enumerate(np.split(idx, cuts)):
            parts[j].extend(arr.tolist())
    return [np.asarray(sorted(p), dtype=np.int64) for p in parts]
