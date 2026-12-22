"""按验证集 BLEU-4 选权重。保存每轮状态，支持在轮次边界恢复。"""
import csv
import json
import math
import os
import time

import torch
from torch import nn

from data import PAD, SEED, loader
from decode import bleu, translate
from model import make_model


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def checkpoint(path, data):
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(path)


def run_epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    total_loss = total_tokens = total_norm = 0
    with torch.set_grad_enabled(training):
        for i, (src, tgt) in enumerate(batches, 1):
            src, tgt = src.to(device), tgt.to(device)
            # 给定开头到当前词，预测下一个词。按有效目标词数计算损失。
            labels = tgt[:, 1:]
            count = labels.ne(PAD).sum().item()
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(src, tgt[:, :-1])
            loss = loss_fn(logits.flatten(0, 1), labels.flatten())
            if training:
                (loss / count).backward()
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                total_norm += norm.item()
                optimizer.step()
                if i % 100 == 0:
                    print(f"第 {i}/{len(batches)} 批，损失 {loss.item()/count:.4f}", flush=True)
            total_loss += loss.item()
            total_tokens += count
    return total_loss / total_tokens, total_norm / len(batches), total_tokens


def train(name, train_pairs, valid_pairs, references, de, en, args):
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    dropout = args.dropout if args.dropout is not None else (0.1 if name == "transformer" else 0.3)
    lr = args.lr or (0.0003 if name == "transformer" else 0.001)
    model = make_model(name, de, en, dropout).to(args.device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name} 可训练参数 {params:,}，学习率 {lr}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=0.5)
    config = dict(model=name, params=params, lr=lr, dropout=dropout, seed=SEED,
                  batch_size=args.batch_size, train_size=len(train_pairs), val_size=len(valid_pairs),
                  tokenizer=args.tokenizer, max_length=args.max_length,
                  backend=os.getenv("PROJECT4_BACKEND", args.device), patience=args.patience)
    last = folder / "last.pt"
    history = []
    if last.exists():
        if not args.resume:
            raise FileExistsError(f"{last} 已存在，请换运行编号或指定 --resume")
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if config != saved["config"]:
            raise ValueError("恢复时模型、分词器、数据和训练参数必须一致")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history = saved["history"]
        save_csv(folder / "history.csv", history)
        del saved
    save_json(folder / "config.json", config)
    valid = loader(valid_pairs, args.batch_size)
    for epoch in range(len(history) + 1, args.epochs + 1):
        if history and epoch - 1 - history[-1]["best_epoch"] >= args.patience:
            break
        torch.manual_seed(SEED + epoch)
        if args.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        loss, grad, tokens = run_epoch(model, loader(train_pairs, args.batch_size, epoch),
                               args.device, optimizer)
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None
        val_loss, _, _ = run_epoch(model, valid, args.device)
        output = translate(model, valid_pairs, en, args.device, args.batch_size,
                           max_length=args.max_length)
        score = bleu(output, references)
        if not all(map(math.isfinite, (loss, val_loss, score))):
            raise ArithmeticError("损失或验证指标异常")
        scheduler.step(val_loss)
        previous = history[history[-1]["best_epoch"] - 1] if history else None
        if not previous or (score, -val_loss) > (previous["val_bleu4"], -previous["val_loss"]):
            best = epoch
            checkpoint(folder / "best_model.pt", model.state_dict())
        else:
            best = previous["epoch"]
        history.append(dict(epoch=epoch, train_loss=loss, val_loss=val_loss, val_bleu4=score,
                            grad_norm=grad, lr=current_lr, train_seconds=elapsed,
                            tokens=tokens, tokens_per_second=tokens / elapsed, peak_mib=peak,
                            val_seconds=time.perf_counter() - start - elapsed, best_epoch=best))
        checkpoint(last, dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict(), history=history))
        save_csv(folder / "history.csv", history)
        print(f"{name} 第 {epoch}/{args.epochs} 轮，训练 {elapsed:.2f}s，损失 {loss:.4f}，"
              f"验证损失 {val_loss:.4f}，BLEU-4 {score:.3f}，最佳轮次 {best}", flush=True)
    seconds = sum(h["train_seconds"] for h in history)
    best = history[-1]["best_epoch"]
    stopped = len(history) - best >= args.patience
    return dict(model=name, params=params, epochs=len(history), best_epoch=best,
                stop_reason="early_stopping" if stopped else "max_epochs",
                val_bleu4=history[best - 1]["val_bleu4"], val_loss=history[best - 1]["val_loss"],
                train_seconds=seconds, val_seconds=sum(h["val_seconds"] for h in history),
                tokens_per_second=sum(h["tokens"] for h in history) / seconds,
                peak_mib=max(h["peak_mib"] for h in history) if args.device == "cuda" else None)
