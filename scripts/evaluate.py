import argparse
import csv
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import load_cifar10
from model import SimpleCNN


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="在 CIFAR-10 测试集上评估最佳模型")
    parser.add_argument("--out", type=Path, default=Path("results"), help="实验输出目录")
    args = parser.parse_args()

    torch.set_num_threads(4)
    testset = load_cifar10(train=False)
    test_loader = DataLoader(testset, batch_size=64, shuffle=False)

    model = SimpleCNN()
    weights = torch.load(args.out / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()

    classes = testset.classes
    confusion = torch.zeros((len(classes), len(classes)), dtype=torch.int64)
    errors = defaultdict(list)
    sample_index = 0

    for images, labels in test_loader:
        scores = model(images)
        predictions = scores.argmax(dim=1)
        confidence = scores.softmax(dim=1).gather(1, predictions[:, None]).squeeze(1)
        for actual, predicted, score in zip(labels.tolist(), predictions.tolist(), confidence.tolist()):
            confusion[actual, predicted] += 1
            if actual != predicted:
                errors[actual, predicted].append((sample_index, score))
            sample_index += 1

    accuracy = [("overall", confusion.diagonal().sum().item(), len(testset))]
    for index, name in enumerate(classes):
        accuracy.append((name, confusion[index, index].item(), confusion[index].sum().item()))

    with (args.out / "test_accuracy.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "correct", "total", "accuracy"])
        for name, correct, total in accuracy:
            label = "测试总准确率" if name == "overall" else name
            print(f"{label}: {correct / total:.2%} ({correct}/{total})")
            writer.writerow([name, correct, total, correct / total])

    with (args.out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *classes])
        for name, row in zip(classes, confusion.tolist()):
            writer.writerow([name, *row])

    # 取最频繁的四种误分，每组选出模型预测分数最高的两张。
    top_pairs = sorted(errors, key=lambda pair: (-len(errors[pair]), pair))[:4]
    with (args.out / "misclassified.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "actual", "predicted", "confidence", "pair_count"])
        for actual, predicted in top_pairs:
            samples = errors[actual, predicted]
            for index, score in sorted(samples, key=lambda sample: (-sample[1], sample[0]))[:2]:
                writer.writerow([index, classes[actual], classes[predicted], score, len(samples)])


if __name__ == "__main__":
    main()
