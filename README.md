# 实验四 · Seq2Seq 德英翻译

用 PyTorch 在 [Multi30k](https://huggingface.co/datasets/bentrevett/multi30k) 上比较双层 GRU、带 Bahdanau 注意力的 GRU 和手写 Transformer。三种模型共用分词器、数据划分和评估代码，分别用贪心解码和束搜索生成英文译文。

## 本地运行

在项目根目录使用独立的 Python 环境。本机验证使用 Python 3.14、PyTorch 2.15.0 CPU 版。首次运行需要联网下载语料和 BERTScore 模型。

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/verify.py
python code/experiment.py --smoke --device cpu
```

GPU 环境将第一条命令换成 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 对应的 CUDA 命令。指定 `--device cuda` 时，程序会在 CUDA 不可用时停止。

默认在 `work/` 下保存 `data/`、`cache/` 和 `results/`。可用 `--root`、环境变量 `PROJECT4_ROOT` 或本机的 `local/storage.json` 设置根目录，优先级从高到低。配置文件支持 `root` 和可选的挂载点 `mount`。根目录位于该挂载点下时，启动前会检查挂载状态。

### 小规模验证

`--smoke` 取训练集前 512 条和验证集前 32 条，批大小 32，训练 4 轮，最长生成 40 个子词。只在验证子集上计分。下表为本机使用最佳验证权重、贪心解码的试跑结果。

| 模型 | 参数量 | 4 轮训练用时 | 最佳轮次 | BLEU-4 | BERTScore F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU | 8,798,464 | 24.41 s | 3 | 2.77 | 0.5388 |
| GRU + Attention | 10,109,696 | 33.76 s | 3 | 3.19 | 0.5093 |
| Transformer | 8,679,424 | 32.98 s | 4 | 4.50 | 0.5596 |

这些数据用于检查流程。试跑时部分不同输入生成了相同译文，不能据此判断正式翻译质量。重新训练请换用新的 `--run` 编号。只重做评估和绘图可执行以下命令。

```bash
python code/experiment.py --smoke --stage evaluate
```

### 正式实验

保留原始训练、验证和测试划分，分别为 29,000、1,014 和 1,000 条。只用训练集拟合德语、英语两个 SentencePiece BPE 分词器，每个词表 4,096 项。模型初始化和数据打乱使用种子 823。训练采用教师强制、忽略 PAD 的交叉熵、Adam 和梯度裁剪，范数上限为 1。

| 模型 | 结构 | 初始学习率 | Dropout |
| --- | --- | ---: | ---: |
| GRU 和注意力变体 | 编解码器各 2 层，词向量 256，隐藏层 512 | 0.001 | 0.3 |
| Transformer | 编解码器各 3 层，维度 256，8 个头，前馈层 1024 | 0.0003 | 0.1 |

默认批大小 64，最多 30 轮。验证损失停滞时将学习率减半。按验证集贪心 BLEU-4 选权重，同分时取验证损失较小者，连续 5 轮未改善则早停。用 `--stage train` 比较不同配置。先按各模型的验证集结果选定学习率，再用 `--stage validate` 比较束宽 1、2、4、8。固定权重和束宽后才用 `--stage evaluate` 评估测试集。

```bash
python code/experiment.py --device cuda --stage train --run baseline
python code/experiment.py --device cuda --stage train --run lr2 --lr 0.0005
python code/experiment.py --device cuda --stage validate --run baseline
python code/experiment.py --device cuda --stage evaluate --run baseline
```

最后一条以选定 baseline 为例。单模型实验在评估时也要指定相同的 `--models`。省略 `--stage` 会依次训练、评估并绘图。中断后在原训练命令后加 `--resume`，从最后一个完整轮次继续，保留原始批大小、学习率和 Dropout。可用 `--epochs` 增加总轮数。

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

## 从 Arch 通过 SSH 调用 Windows GPU

双机联调时，B 机可先阅读[Windows 训练机交接文档](WINDOWS_HANDOFF.md)，核对已有接口和验收要求。

两机分别安装环境。B 机需要能从 Arch 通过 SSH 和 SCP 访问，登录后的默认目录为用户主目录。先按 [Windows OpenSSH 说明](https://learn.microsoft.com/zh-cn/windows-server/administration/openssh/openssh_install_firstuse) 配置服务器。使用同一个 Windows 用户登录桌面，在 PowerShell 中执行一次准备工作。

```powershell
Set-Location $HOME
New-Item -ItemType Directory -Force project4/jobs
python -m venv project4/.venv
.\project4\.venv\Scripts\Activate.ps1
```

在该环境中按 PyTorch 安装页安装与驱动兼容的 CUDA 版 torch。也可以直接用 `.\project4\.venv\Scripts\python.exe -m pip` 安装，无需激活。B 机的数据、缓存和结果存放在用户主目录下的 `project4/work/`。

上传源码和取回结果都使用 OpenSSH 的 `scp` 命令，按默认 SFTP 协议传输。请确认 B 机的 SFTP 子系统可用。在 Arch 项目根目录指定 SSH 别名或 `用户名@地址`，先跑短任务。

```bash
export PROJECT4_HOST=gpu-b
code/remote.sh sync trial01
code/remote.sh install trial01
code/remote.sh check trial01 --backend early
code/remote.sh smoke trial01 64 --backend early
code/remote.sh status trial01
code/remote.sh fetch trial01
```

- `sync` 只发送 Python 源码和依赖清单。每个编号独占一个目录，更新代码时换新编号。依赖不变时可略过后续的 `install`。
- `check` 检查模型逻辑，并在 CUDA 上执行小批次前向和反向传播。
- 本项目的 Windows 训练机在首次导入 torch 前调用 `cuInit(0)`，随后启用 cuDNN（`--backend early`）。`check`、`smoke` 和 `train` 分别指定相同后端。省略时使用 `off`，仅禁用 cuDNN，仍使用 CUDA。后续阶段和恢复操作沿用已保存的后端。
- 远程任务使用 Windows 任务计划程序，以已登录用户运行。训练期间让该用户保持登录，B 机保持唤醒。首次联调应断开 SSH 后重新查询日志，确认轮次仍在增加。
- `status` 查看状态和日志。出现 `done` 后用 `fetch` 取回 CSV、JSON 和图表到本机 `results/remote/<编号>/`，权重和下载缓存留在 B 机。
- `train` 只训练并记录验证结果。用新编号调整 `--lr`、`--dropout`、`--models` 等参数。`validate` 与 `evaluate` 可通过 `--models` 选择上一阶段的模型子集。`resume` 以原配置重启中断的阶段，训练从最近完整轮次恢复。

正式训练示例如下。每次启动后单独查询 `status`，等到 `done` 再取回结果或切换阶段。

```bash
code/remote.sh sync exp01
code/remote.sh train exp01 64 --backend early --epochs 30 --patience 5
code/remote.sh status exp01
code/remote.sh fetch exp01
```

选定训练配置后，在对应编号上运行 `code/remote.sh validate exp01`，取回验证结果。若最终选定束宽 4，再运行 `code/remote.sh evaluate exp01 --beam 4` 并取回测试结果。远程任务使用上传时的脚本，旧版编号请保留作记录，新的分阶段流程需重新同步到新编号。
