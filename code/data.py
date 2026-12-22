"""Multi30k 德英平行语料。文件版本、划分和分词规则对三个模型保持一致。"""
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

SEED = 823
PAD, UNK, BOS, EOS = range(4)
VERSION = "4589883f3d09d4ef6361784e03f0ead219836469"
FILES = {
    "train": (29000, "de8a1bb324fcf14c44b17b2baee60304c9aba9e5f5889da8a955ffffebc71abb"),
    "val": (1014, "f23e04140ebb001299365cd1d041da54c6cdd970b6eba64b7124242580f05e52"),
    "test": (1000, "0b997c04e05614fdca57c7997bb42822db69b4177d6dc96d80a5a6af8a758588"),
}


def setup(root=None):
    # 本机可指定挂载盘。复制源码到其他机器后默认使用 work/。
    config = Path(__file__).resolve().parents[1] / "local/storage.json"
    local = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    root = Path(root or os.getenv("PROJECT4_ROOT") or local.get("root", "work"))
    root = root.expanduser().resolve()
    mount = os.getenv("PROJECT4_MOUNT")
    if mount and (not os.path.ismount(mount) or not root.is_relative_to(Path(mount).resolve())):
        raise RuntimeError(f"请检查挂载点 {mount} 和数据目录 {root}")
    if local.get("mount"):
        disk = Path(local["mount"]).resolve()
        if root.is_relative_to(disk) and not disk.is_mount():
            raise RuntimeError(f"数据盘未挂载到 {disk}")
    for name in ("data", "cache", "results"):
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK):
            raise PermissionError(path)
    os.environ["HF_HOME"] = str(root / "cache/huggingface")
    os.environ["TORCH_HOME"] = str(root / "cache/torch")
    os.environ["MPLCONFIGDIR"] = str(root / "cache/matplotlib")
    return root


def read_split(folder, split):
    count, digest = FILES[split]
    path = folder / f"{split}.jsonl"
    if not path.exists():
        base = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{base}/datasets/bentrevett/multi30k/resolve/{VERSION}/{path.name}"
        print(f"下载 {path.name}", flush=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path} 文件校验失败，请检查数据版本或重新下载")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != count:
        raise ValueError(f"{split} 样本数应为 {count}")
    if not path.exists():
        path.write_bytes(raw)
    return rows


def tokenizer(folder, train, lang):
    path = folder / f"{lang}-4096.model"
    if not path.exists():
        # 不抽样，固定句子顺序，避免验证集和测试集进入词表。
        spm.SentencePieceTrainer.train(
            sentence_iterator=(row[lang] for row in train),
            model_prefix=str(path.with_suffix("")), model_type="bpe", vocab_size=4096,
            pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
            shuffle_input_sentence=False, num_threads=1, minloglevel=2,
        )
    return spm.SentencePieceProcessor(model_file=str(path))


def prepare(root):
    folder = root / "data"
    train = read_split(folder, "train")
    return train, tokenizer(folder, train, "de"), tokenizer(folder, train, "en")


def encode(rows, de, en):
    return [(torch.tensor([BOS, *de.encode(r["de"]), EOS]),
             torch.tensor([BOS, *en.encode(r["en"]), EOS])) for r in rows]


def collate(batch):
    src, tgt = zip(*batch)
    return (pad_sequence(src, batch_first=True, padding_value=PAD),
            pad_sequence(tgt, batch_first=True, padding_value=PAD))


def loader(pairs, batch_size, epoch=None):
    generator = torch.Generator().manual_seed(SEED + (epoch or 0))
    return DataLoader(pairs, batch_size=batch_size, shuffle=epoch is not None,
                      collate_fn=collate, generator=generator)
