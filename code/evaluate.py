"""统一生成译文后计分。绘图只需 CSV 和对齐矩阵。"""
import csv
import json
import time

import torch
from rouge_score.rouge_scorer import RougeScorer

from data import encode
from decode import bleu, translate
from model import make_model
from train import save_csv, save_json

BACKBONE = "microsoft/deberta-large-mnli"


@torch.no_grad()
def alignment(model, pair, de, en, device, path):
    # 固定参考译文，便于逐词检查源端和目标端对齐；与自由生成评估分开。
    src, tgt = (x[None].to(device) for x in pair)
    _, _, weights = model.decode(tgt[:, :-1], model.encode(src))
    save_json(path, dict(source=[de.id_to_piece(i) for i in src[0].tolist()],
                         reference=[en.id_to_piece(i) for i in tgt[0, 1:].tolist()],
                         weights=weights[0].cpu().tolist()))


def summarize(predictions, references):
    rouge = RougeScorer(["rougeL"], use_stemmer=False)
    scores = {f"bleu{i}": bleu(predictions, references, i) for i in (1, 2, 4)}
    scores["rougeL"] = sum(rouge.score(ref, pred)["rougeL"].fmeasure
                           for pred, ref in zip(predictions, references)) / len(predictions)
    return scores


def load_best(folder, name, de, en, args):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config["tokenizer"] != args.tokenizer:
        raise ValueError("分词器与训练配置不一致")
    model = make_model(name, de, en)
    model.load_state_dict(torch.load(folder / "best_model.pt", map_location="cpu",
                                     weights_only=True))
    model.to(args.device).eval()
    return model, config


def validate_beams(rows, de, en, args):
    pairs = encode(rows, de, en)
    refs = [row["en"] for row in rows]
    scores = []
    for name in args.models:
        model, _ = load_best(args.out / name, name, de, en, args)
        for width in (1, 2, 4, 8):
            predictions = translate(model, pairs, en, args.device,
                                    max(1, args.batch_size // width), width, args.max_length)
            scores.append(dict(model=name, beam=width, **summarize(predictions, refs)))
            print(name, width, scores[-1], flush=True)
        del model
    save_csv(args.out / "validation_beams.csv", scores)


def evaluate(rows, de, en, args):
    pairs = encode(rows, de, en)
    refs = [r["en"] for r in rows]
    samples, results, lengths = [], [], []
    for name in args.models:
        folder = args.out / name
        model, config = load_best(folder, name, de, en, args)
        with (folder / "history.csv").open(encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        if name == "attention":
            alignment(model, pairs[0], de, en, args.device, folder / "alignment.json")
        for width in (1, args.beam):
            start = time.perf_counter()
            predictions = translate(model, pairs, en, args.device,
                                     max(1, args.batch_size // width), width, args.max_length)
            elapsed = time.perf_counter() - start
            metrics = summarize(predictions, refs)
            print(f"{name} 束宽 {width}，BLEU-4 {metrics['bleu4']:.3f}，"
                  f"生成用时 {elapsed:.2f}s", flush=True)
            results.append(dict(model=name, beam=width, params=config["params"],
                                best_epoch=history[-1]["best_epoch"],
                                train_seconds=sum(float(r["train_seconds"]) for r in history),
                                decode_seconds=elapsed, **metrics, bert_f1=""))
            groups = {"1-10": [], "11-15": [], "16+": []}
            for i, (row, pred) in enumerate(zip(rows, predictions)):
                size = len(row["de"].split())
                groups["1-10" if size <= 10 else "11-15" if size <= 15 else "16+"].append(i)
                samples.append(dict(model=name, beam=width, index=i, words=size,
                                    source=row["de"], reference=row["en"], prediction=pred))
            for group, ids in groups.items():
                if ids:
                    score = bleu([predictions[i] for i in ids], [refs[i] for i in ids])
                    lengths.append(dict(model=name, beam=width, group=group, count=len(ids),
                                        bleu4=score))
        del model
    save_csv(args.out / "predictions.csv", samples)
    save_csv(args.out / "lengths.csv", lengths)
    save_csv(args.out / "comparison.csv", results)
    if not args.skip_bert:
        from bert_score import score
        print(f"计算 BERTScore，模型 {BACKBONE}", flush=True)
        _, _, f1 = score([s["prediction"] for s in samples], [s["reference"] for s in samples],
                         model_type=BACKBONE, lang="en", device=args.device)
        for row, values in zip(results, f1.split(len(rows))):
            row["bert_f1"] = values.mean().item()
        save_csv(args.out / "comparison.csv", results)
