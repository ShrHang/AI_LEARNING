# 项目 4 Windows 训练机交接

请 B 机的 Codex 在同一局域网内提供一条通道，让 Arch 开发机（A 机）能发送代码、启动 GPU 任务、断开后查询进度并取回结果。B 机根据自己的环境选择配置方式。正式训练、验证与最终测试由 A 机分阶段发起。

## A 机已有环境

- [项目仓库的 project4 分支](https://github.com/ShrHang/AI_LEARNING/tree/project4) 包含完整代码。A 机使用 Bash、SSH、SCP 和项目内的 Python 3.14 虚拟环境，已用 CPU 跑通三种模型的训练、评估和绘图。双机小规模训练与结果回传已通过联调。
- [remote.sh](code/remote.sh) 在 A 机运行。它把环境变量 `PROJECT4_HOST` 原样传给 `ssh` 和 `scp`，可填 SSH 别名或 `用户名@主机`。非默认端口可由 A 机在 SSH 别名中指定。
- A 机发送的是当前工作区的 `code/*.py` 和 `requirements.txt`。B 机无需拉取 Git 仓库或访问 A 机磁盘。两机分别保存虚拟环境、数据和缓存。

## 现有脚本的接口

A 机调用 `code/remote.sh <操作> <运行编号> [批大小] [选项]`。上传和下载使用 `scp` 默认的 SFTP 协议。以下路径相对于 B 机登录用户的主目录，SSH 和 SFTP 需要解析到同一位置。

| 操作 | A 机预期的行为 |
| --- | --- |
| `sync` | 调用 `powershell.exe` 新建 `project4/jobs/<编号>/`，上传 `source.zip` 并用 B 机的 `project4\.venv\Scripts\python.exe` 解压。每个编号只同步一次。 |
| `install`、`check` | 沿用上述解释器安装项目依赖，检查 PyTorch 能否使用 CUDA，并对三个模型做小批次前向和反向传播。CUDA 版 PyTorch 由 B 机按显卡和驱动选择。 |
| `smoke`、`train` | 小规模验证只在验证子集计分。正式训练只训练并记录验证结果，可指定批大小、模型、学习率和早停轮数。 |
| `validate`、`evaluate` | 分别比较验证集束宽和执行最终测试。沿用原编号与后端，可用 `--models` 选择已完成的模型。 |
| `status`、`resume` | 读取任务目录中的 `status.txt` 和 `training.log` 末尾 12 行，或按原配置从最后一个完整轮次恢复。 |
| `fetch` | 状态为 `done` 后，从任务目录取回 `results.zip`。包内保留 CSV、JSON 和 PNG，根目录应有 `training.csv`，验证后增加 `validation_beams.csv`，评估后增加 `comparison.csv`。权重与缓存留在 B 机。 |

[remote.py](code/remote.py) 当前以已登录用户的身份启动 Windows 计划任务 `Project4-<编号>`，通过 [cuda_entry.py](code/cuda_entry.py) 启动 [experiment.py](code/experiment.py) 并指定 `--device cuda`。SSH 可断开，B 机保持用户登录、接通电源并避免睡眠。训练数据和缓存位于 `project4/work/`，结果位于 `project4/work/results/<编号>/`。首次运行需要取得 Multi30k 和评分模型 `microsoft/deberta-large-mnli`，也可提前准备缓存。

在 `check`、`smoke` 和 `train` 时使用 `--backend early`。启动器在首次导入 torch 前调用系统 CUDA 驱动的 `cuInit(0)`，检查返回值后启用 cuDNN。若 torch 已被预先导入或初始化失败，任务会停止。对照组可用 `--backend off` 保留 CUDA、禁用 cuDNN。不要修改共享环境或在续训时更换后端。任务目录的 `options.json` 保存当前阶段及参数，`exitcode.txt` 记录子进程退出码。

## 联调与回传

请把 A 机可用的局域网主机名或地址、SSH 端口、登录用户名和认证方式交给用户。若需要 A 机公钥，请说明。若目录、解释器或任务启动方式与上面不同，请列明 A 机需要调整的接口。

重新联调时，A 机使用新编号依次执行 `sync → install → check → smoke`，断开后重新执行 `status` 确认进度。验收以 `fetch` 成功、三种模型各有两组解码结果且五项指标完整、A 机能从结果包独立重绘图表为准。
