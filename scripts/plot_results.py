import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_cifar10


def plot_curves(results):
    with (results / "history.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))

    epochs = [int(row["epoch"]) for row in history]
    for metric, ylabel, scale in [("loss", "Loss", 1), ("acc", "Accuracy (%)", 100)]:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for split, label in [("train", "Training"), ("val", "Validation")]:
            values = [float(row[f"{split}_{metric}"]) * scale for row in history]
            ax.plot(epochs, values, marker="o", label=label)

        ax.set(xlabel="Epoch", ylabel=ylabel, xticks=epochs)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.savefig(results / f"{metric}_curve.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def plot_confusion_matrix(results):
    with (results / "confusion_matrix.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        classes = next(reader)[1:]
        matrix = [[int(value) for value in row[1:]] for row in reader]

    fig, ax = plt.subplots(figsize=(7.2, 6))
    heatmap = ax.imshow(matrix, cmap="Blues")
    threshold = heatmap.norm.vmax / 2
    for actual, row in enumerate(matrix):
        for predicted, count in enumerate(row):
            ax.text(predicted, actual, count, ha="center", va="center", fontsize=8,
                    color="white" if count > threshold else "#172e42")
    ax.set_xticks(range(len(classes)), labels=classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), labels=classes)
    ax.set(xlabel="Predicted class", ylabel="Actual class")
    fig.colorbar(heatmap, ax=ax, label="Number of images")
    fig.savefig(results / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified(results):
    with (results / "misclassified.csv").open(newline="", encoding="utf-8") as file:
        samples = list(csv.DictReader(file))
    if not samples:
        return

    testset = load_cifar10(train=False)
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, sample in zip(axes.flat, samples):
        index = int(sample["index"])
        ax.imshow(testset.data[index], interpolation="nearest")
        ax.set_title(
            f"{sample['actual']} → {sample['predicted']}\n"
            f"#{index} · {float(sample['confidence']):.1%}",
            fontsize=10,
        )
    fig.savefig(results / "misclassified.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="绘制训练曲线、测试混淆矩阵和误分类样本")
    parser.add_argument("--out", type=Path, default=Path("results"), help="实验输出目录")
    args = parser.parse_args()
    plot_curves(args.out)
    plot_confusion_matrix(args.out)
    plot_misclassified(args.out)


if __name__ == "__main__":
    main()
