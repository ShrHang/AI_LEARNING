# 实验四 · Seq2Seq 德英翻译

用 PyTorch 在 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) 上比较双层 GRU、带 Bahdanau 注意力的 GRU 和手写 Transformer。三种模型共用分词器、数据划分和评估代码，分别用贪心解码和束搜索生成英文译文。

## 安装与运行

在项目根目录使用独立的 Python 环境。以下以 CPU 环境为例。首次运行需要联网下载语料和 BERTScore 模型。

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/verify.py
python code/experiment.py --smoke --device cpu
```

GPU 环境将第一条命令换成 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 对应的 CUDA 命令。指定 `--device cuda` 时，程序会在 CUDA 不可用时停止。

默认在 `work/` 下保存 `data/`、`cache/` 和 `results/`。可用 `--root` 或环境变量 `PROJECT4_ROOT` 指定其他目录，命令行参数优先。

### 小规模验证

`--smoke` 取训练集前 512 条和验证集前 32 条，批大小 32，训练 4 轮，最长生成 40 个子词。只在验证子集上计分，用于检查训练、评估和绘图流程。重新训练请换用新的 `--run` 编号。只重做评估和绘图可执行以下命令。

```bash
python code/experiment.py --smoke --stage evaluate
```

### 正式实验

保留原始训练、验证和测试划分，分别为 29,000、1,014 和 1,000 条。只用训练集拟合德语、英语两个 SentencePiece BPE 分词器，每个词表 4,096 项。模型初始化和数据打乱使用种子 823。训练采用教师强制、忽略 PAD 的交叉熵、Adam 和梯度裁剪，范数上限为 1。

| 模型 | 结构 | 基线初始学习率 | Dropout |
| --- | --- | ---: | ---: |
| GRU 和注意力变体 | 编解码器各 2 层，词向量 256，隐藏层 512 | 0.001 | 0.3 |
| Transformer | 编解码器各 3 层，维度 256，8 个头，前馈层 1024 | 0.0003 | 0.1 |

默认批大小 64，最多 30 轮。验证损失停滞时将学习率减半。按验证集贪心 BLEU-4 选权重，同分时取验证损失较小者，连续 5 轮未改善则早停。用 `--stage train` 比较不同配置。先按各模型的验证集结果选定学习率，再用 `--stage validate` 比较束宽 1、2、4、8。固定权重和束宽后才用 `--stage evaluate` 评估测试集。

```bash
python code/experiment.py --device cuda --stage train --run baseline
python code/experiment.py --device cuda --stage train --run lr2 --lr 0.0005
```

本次实验中，两种 GRU 选用学习率 0.0005，Transformer 选用 0.0003。以下命令分别加载对应的最佳权重。束宽 8 在三个模型上的平均验证 BLEU-4 最高，因此测试时统一比较贪心解码和束宽 8。

```bash
python code/experiment.py --device cuda --stage validate --run lr2 --models gru attention
python code/experiment.py --device cuda --stage validate --run baseline --models transformer
python code/experiment.py --device cuda --stage evaluate --run lr2 --models gru attention --beam 8
python code/experiment.py --device cuda --stage evaluate --run baseline --models transformer --beam 8
```

省略 `--stage` 会依次训练、评估并绘图。中断后在原训练命令后加 `--resume`，从最后一个完整轮次继续，保留原始批大小、学习率和 Dropout。可用 `--epochs` 增加总轮数。

评估时仅给出德语原文及开始标记，默认束宽为 1 和 4，长度惩罚指数 0.6，最多生成 80 个子词。BLEU 使用 SacreBLEU 的语料级累计 1、2、4 元分数，区分大小写，采用 13a 分词。ROUGE-L 取逐句 F1 均值。BERTScore 使用 `microsoft/deberta-large-mnli` 和默认评分参数，取平均 F1。调试时可用 `--skip-bert` 留空此项。

## 输出与复现

每次实验写入 `results/<运行编号>/`，默认编号为 `smoke` 或 `full`。

| 文件 | 内容 |
| --- | --- |
| 各模型目录下的 `config.json`、`environment.json`、`history.csv` | 超参数、源码校验值、运行环境、每轮损失、验证 BLEU-4、裁剪前梯度范数均值、用时、有效目标词元吞吐量和训练阶段 PyTorch 峰值显存分配量 |
| `training.csv`、`curves.png` | 训练结束即可取得最佳验证结果、停止原因、用时和训练曲线 |
| `validation_beams.csv` | 验证集各束宽的 BLEU-1、BLEU-2、BLEU-4 和 ROUGE-L |
| `best_model.pt`、`last.pt` | 评估权重和续训检查点 |
| `comparison.csv`、`predictions.csv` | 两种解码方式的五项指标、逐句原文、参考译文与生成译文 |
| `lengths.csv`、`attention/alignment.json` | 按德语空白分词统计的句长分组结果、首条样本在参考译文下的注意力矩阵 |
| `lengths.png`、`attention.png` | 句长分组对比、注意力热力图 |

用 `python code/plot_results.py work/results/smoke` 可单独重绘，最后一个参数替换为实际结果目录。绘图不依赖原始数据和模型权重。
