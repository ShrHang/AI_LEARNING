from copy import copy

import torch
from torch.utils.data import DataLoader, Subset, random_split
import torchvision.datasets as datasets
import torchvision.transforms as transforms

SEED = 823

# 导入数据集
def load_cifar10(root="./data", *, train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    return datasets.CIFAR10(
        root=root, train=train, download=True, transform=transform
    )

# 划分数据集
def make_train_val_loaders(trainset, *, batch_size=64, seed=SEED, horizontal_flip=False):
    train_data, val_data = random_split(
        trainset,
        [45_000, 5_000],
        generator=torch.Generator().manual_seed(seed),
    )
    if horizontal_flip:
        # 与验证集共享原图，只给训练子集更换变换。
        augmented = copy(trainset)
        augmented.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            trainset.transform,
        ])
        train_data = Subset(augmented, train_data.indices)

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
