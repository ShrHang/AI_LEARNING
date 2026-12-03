import argparse
import csv
from pathlib import Path

import torch
from torch import nn, optim

from data import SEED, load_cifar10, make_train_val_loaders
from model import SimpleCNN


@torch.no_grad()
def validate(model, val_loader, loss_fn):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for images, labels in val_loader:
        scores = model(images)
        batch_size = labels.size(0)

        total_loss += loss_fn(scores, labels).item() * batch_size
        total_correct += (scores.argmax(dim=1) == labels).sum().item()
        total_images += batch_size

    return total_loss / total_images, total_correct / total_images

def train_one_epoch(model, train_loader, loss_fn, optimizer):
    model.train()
    num_batches = len(train_loader)
    total_loss = 0.0
    total_correct = 0
    total_images = 0

    for batch_number, (images, labels) in enumerate(train_loader, start=1):
        optimizer.zero_grad() # 清空梯度

        scores = model(images)
        loss = loss_fn(scores, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (scores.detach().argmax(dim=1) == labels).sum().item()
        total_images += batch_size

        if batch_number == 1 or batch_number % 100 == 0 or batch_number == num_batches:
            print(
                f"第 {batch_number}/{num_batches} 批，"
                f"当前批次损失: {loss.item():.4f}",
                flush=True,
            )
    return total_loss / total_images, total_correct / total_images


def main():
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 卷积神经网络")
    parser.add_argument("--out", type=Path, default=Path("results"), help="输出目录")
    parser.add_argument("--horizontal-flip", action="store_true", help="以 50%% 概率水平翻转训练图像")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train_loader, val_loader = make_train_val_loaders(
        load_cifar10(), horizontal_flip=args.horizontal_flip,
    )

    model = SimpleCNN()
    loss_fn = nn.CrossEntropyLoss() # 损失函数
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    args.out.mkdir(parents=True, exist_ok=True)
    epochs = 3

    with (args.out / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

        best_val_acc = -1.0

        for epoch in range(1, epochs + 1):
            print(f"\n第 {epoch}/{epochs} 轮", flush=True)
            train_loss, train_acc = train_one_epoch(
                model, train_loader, loss_fn, optimizer
            )
            val_loss, val_acc = validate(model, val_loader, loss_fn)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), args.out / "best_model.pt")
                print(f"已保存最佳模型，验证准确率: {best_val_acc:.2%}")

            writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc])
            print(f"训练准确率: {train_acc:.2%}，验证准确率: {val_acc:.2%}")

if __name__ == "__main__":
    main()
