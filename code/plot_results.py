"""根据结果目录重绘图表，无需加载权重或语料。"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"gru": "GRU", "attention": "GRU + Attention", "transformer": "Transformer"}
COLORS = {"gru": "#166ca5", "attention": "#cc621a", "transformer": "#13806c"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def plot_curves(folder, names):
    smoke = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))["smoke"]
    title = "Validation subset · smoke test" if smoke else "Multi30k · DE → EN"
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for name in names:
        history = read_csv(folder / name / "history.csv")
        for ax, key, label in zip(axes.flat, ("train_loss", "val_loss", "val_bleu4", "grad_norm"),
                                  ("Training loss", "Validation loss", "Validation BLEU-4",
                                   "Gradient norm before clipping")):
            epochs = [int(r["epoch"]) for r in history]
            ax.plot(epochs, [float(r[key]) for r in history], color=COLORS[name],
                    label=LABELS[name], marker="o", markersize=3)
            ax.set(xlabel="Epoch", ylabel=label)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(folder / "curves.png", dpi=170)
    plt.close(fig)

    return title


def plot(folder):
    evaluated = (folder / "comparison.csv").exists()
    rows = read_csv(folder / ("comparison.csv" if evaluated else "training.csv"))
    names = list(dict.fromkeys(row["model"] for row in rows))
    title = plot_curves(folder, names)
    if not evaluated:
        return
    rows = read_csv(folder / "lengths.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, width in zip(axes, dict.fromkeys(r["beam"] for r in rows)):
        for name in names:
            subset = [r for r in rows if r["model"] == name and r["beam"] == width]
            ax.plot([f"{r['group']} (n={r['count']})" for r in subset],
                    [float(r["bleu4"]) for r in subset], label=LABELS[name],
                    color=COLORS[name], marker="o")
        ax.set(xlabel="German sentence length (words)", title="Greedy" if width == "1"
               else f"Beam size {width}")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("BLEU-4")
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(folder / "lengths.png", dpi=170)
    plt.close(fig)

    if "attention" in names:
        data = json.loads((folder / "attention/alignment.json").read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
        heatmap = ax.imshow(data["weights"], cmap="Blues", aspect="auto", vmin=0)
        ax.set_xticks(range(len(data["source"])), data["source"], rotation=55, ha="right")
        ax.set_yticks(range(len(data["reference"])), data["reference"])
        ax.set(xlabel="German source", ylabel="English reference (teacher forcing)", title=title)
        fig.colorbar(heatmap, ax=ax, label="Attention weight")
        fig.savefig(folder / "attention.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从实验结果重绘曲线和注意力热力图")
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
