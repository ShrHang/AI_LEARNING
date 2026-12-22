"""训练和评估入口。小规模验证仅使用训练集和验证集。"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from pathlib import Path

import torch

from data import VERSION, encode, prepare, read_split, setup
from model import MODELS
from train import save_json, train


def options():
    parser = argparse.ArgumentParser(description="Multi30k 德语到英语翻译实验")
    parser.add_argument("--root", type=Path, help="数据、缓存和结果的根目录")
    parser.add_argument("--run", help="实验编号，默认 smoke 或 full")
    parser.add_argument("--smoke", action="store_true", help="512 条训练，32 条验证")
    parser.add_argument("--stage", choices=["train", "evaluate", "all"], default="all")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true", help="从上一轮继续训练")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--skip-bert", action="store_true", help="仅调试用，跳过语义指标")
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("同一模型只能指定一次")
    if args.epochs is None:
        args.epochs = 4 if args.smoke else 30
    if args.batch_size is None:
        args.batch_size = 32 if args.smoke else 64
    args.max_length = 40 if args.smoke else 80
    args.run = args.run or ("smoke" if args.smoke else "full")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run):
        parser.error("实验编号须以字母或数字开头，只能含字母、数字、_ 和 -")
    if min(args.epochs, args.batch_size, args.threads, args.patience) < 1 or not 2 <= args.beam <= 32:
        parser.error("训练参数须为正整数，束宽为 2 至 32")
    if (args.lr is not None and not 0 < args.lr < 1) or (
            args.dropout is not None and not 0 <= args.dropout < 1):
        parser.error("学习率或 dropout 超出范围")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请检查 NVIDIA 驱动和 PyTorch 安装版本")
    return args


def main():
    args = options()
    torch.set_num_threads(args.threads)
    root = setup(args.root)
    args.out = root / "results" / args.run
    if args.stage != "evaluate" and not args.resume:
        if any((args.out / name / "last.pt").exists() for name in args.models):
            raise FileExistsError("已有训练记录，请更换 --run 或使用 --resume")
    args.out.mkdir(parents=True, exist_ok=True)
    train_rows, de, en = prepare(root)
    args.tokenizer = [hashlib.sha256(t.serialized_model_proto()).hexdigest() for t in (de, en)]
    identity = dict(smoke=args.smoke, dataset=VERSION, tokenizer=args.tokenizer)
    manifest = args.out / "dataset.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError("运行目录的数据或分词器不一致，请更换 --run")
    save_json(manifest, identity)
    info = dict(system=platform.platform(), python=platform.python_version(),
                torch=str(torch.__version__), device=args.device, threads=args.threads,
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                packages={p: importlib.metadata.version(p) for p in (
                    "sacrebleu", "rouge-score", "sentencepiece", "transformers", "bert-score")},
                command=sys.argv[1:])
    print(f"设备 {args.device}，输出 {args.out}", flush=True)
    valid = read_split(root / "data", "val")
    if args.smoke:
        train_rows, valid = train_rows[:512], valid[:32]
    if args.stage != "evaluate":
        train_pairs, valid_pairs = encode(train_rows, de, en), encode(valid, de, en)
        for name in args.models:
            train(name, train_pairs, valid_pairs, [r["en"] for r in valid], de, en, args)
            save_json(args.out / name / "environment.json", info)
    if args.stage != "train":
        from evaluate import evaluate
        rows = valid if args.smoke else read_split(root / "data", "test")
        evaluate(rows, de, en, args)
        save_json(args.out / "evaluation.json", info)
        from plot_results import plot
        plot(args.out)


if __name__ == "__main__":
    main()
