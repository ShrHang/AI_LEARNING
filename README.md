# 实验三 · CIFAR-10 图像分类

用 PyTorch 实现一个两层卷积网络，对 CIFAR-10 的 10 个类别进行分类。每组卷积后接 ReLU 和最大池化，最后由线性层输出类别分数。

## 实验结果

| 配置 | 最佳验证准确率 | 测试准确率 | 测试集正确数 |
| --- | ---: | ---: | ---: |
| 基线 | 61.44% | 61.99% | 6,199 / 10,000 |
| 随机水平翻转 | 60.42% | 62.23% | 6,223 / 10,000 |

两组使用相同的模型、数据划分、初始权重和训练样本顺序。水平翻转组仅在训练时以 50% 的概率翻转图像。此次对照中，测试准确率提高了 0.24 个百分点，验证准确率下降了 1.02 个百分点。

- 基线训练过程见[每轮指标](results/history.csv)、[损失曲线](results/loss_curve.png)和[准确率曲线](results/acc_curve.png)。
- 基线测试结果包括[各类准确率](results/test_accuracy.csv)、[混淆矩阵](results/confusion_matrix.png)和[误分类样本](results/misclassified.png)。
- 水平翻转对照记录了[每轮指标](results/flip/history.csv)、[各类准确率](results/flip/test_accuracy.csv)和[混淆矩阵数据](results/flip/confusion_matrix.csv)。

## 复现实验

在仓库根目录运行以下命令。实验使用 Linux x86_64、Python 3.14 和 PyTorch CPU 版。

```bash
python -m pip install -r requirements.txt
python scripts/train.py
python scripts/evaluate.py
python scripts/plot_results.py
```

训练时从 CIFAR-10 官方训练集中划出 45,000 张用于训练、5,000 张用于验证。使用交叉熵损失和 Adam 优化器，学习率为 0.001，每批 64 张，共训练 3 轮。数据划分、模型初始化和训练样本顺序都使用种子 823。评估使用验证准确率最高的权重，在官方 10,000 张测试图像上计算结果。

运行水平翻转对照时，用 `--out` 将结果写到单独的目录。

```bash
python scripts/train.py --horizontal-flip --out results/flip
python scripts/evaluate.py --out results/flip
```

## 仓库结构

| 文件或目录 | 内容 |
| --- | --- |
| [requirements.txt](requirements.txt) | CPU 版 PyTorch、torchvision 和 Matplotlib |
| [scripts/data.py](scripts/data.py) · [scripts/model.py](scripts/model.py) | 数据预处理、训练集与验证集划分、CNN 定义 |
| [scripts/inspect_data.py](scripts/inspect_data.py) | 检查数据规模和模型输出形状 |
| [scripts/train.py](scripts/train.py) · [scripts/evaluate.py](scripts/evaluate.py) · [scripts/plot_results.py](scripts/plot_results.py) | 训练、测试和绘图入口 |
| [results/](results/) | 基线实验的 CSV 和图表，以及水平翻转对照的 CSV |
