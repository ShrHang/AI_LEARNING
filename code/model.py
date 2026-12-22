"""德英翻译模型。源序列、目标序列和解码状态的第一个维度都是批次。"""
import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data import PAD

MODELS = ("gru", "attention", "transformer")


class BahdanauAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.query = nn.Linear(hidden, hidden, bias=False)
        self.score = nn.Linear(hidden, 1, bias=False)

    def forward(self, keys, hidden, padding):
        energy = self.score(torch.tanh(keys + self.query(hidden)[:, None])).squeeze(-1)
        return energy.masked_fill(padding, -torch.inf).softmax(-1)


class GRUTranslator(nn.Module):
    def __init__(self, src_size, tgt_size, attention=False, dim=256, hidden=512,
                 layers=2, dropout=0.3):
        super().__init__()
        self.src = nn.Embedding(src_size, dim, padding_idx=PAD)
        self.tgt = nn.Embedding(tgt_size, dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(dim, hidden, layers, batch_first=True, dropout=dropout)
        self.attention = BahdanauAttention(hidden) if attention else None
        self.decoder = nn.GRU(dim + (hidden if attention else 0), hidden, layers,
                              batch_first=True, dropout=dropout)
        # 两类架构使用相同维度的词表输出层。
        self.out = nn.Sequential(nn.Linear(hidden, dim), nn.Tanh(), nn.Linear(dim, tgt_size))

    def encode(self, src):
        padding = src.eq(PAD)
        packed = pack_padded_sequence(self.dropout(self.src(src)), (~padding).sum(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        packed, hidden = self.encoder(packed)
        state = hidden.transpose(0, 1)
        if self.attention is None:
            return (state,)
        memory, _ = pad_packed_sequence(packed, batch_first=True, total_length=src.size(1))
        return state, memory, self.attention.key(memory), padding

    def decode(self, tgt, state):
        hidden = state[0].transpose(0, 1).contiguous()
        inputs = self.dropout(self.tgt(tgt))
        weights = None
        if self.attention is None:
            output, hidden = self.decoder(inputs, hidden)
        else:
            memory, keys, padding = state[1:]
            outputs, alignments = [], []
            for token in inputs.split(1, dim=1):
                attn = self.attention(keys, hidden[-1], padding)[:, None]
                context = torch.bmm(attn, memory)
                step, hidden = self.decoder(torch.cat((token, context), -1), hidden)
                outputs.append(step)
                alignments.append(attn)
            output = torch.cat(outputs, 1)
            weights = torch.cat(alignments, 1)
        return self.out(output), (hidden.transpose(0, 1), *state[1:]), weights

    def step(self, prefix, state):
        logits, state, _ = self.decode(prefix[:, -1:], state)
        return logits[:, -1], state

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src))[0]


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def split(self, x):
        return x.reshape(x.size(0), x.size(1), self.heads, -1).transpose(1, 2)

    def forward(self, query, memory, mask):
        q = self.split(self.query(query))
        k = self.split(self.key(memory))
        v = self.split(self.value(memory))
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.size(-1))
        weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
        context = self.dropout(weights) @ v
        return self.out(context.transpose(1, 2).reshape_as(query))


class TransformerLayer(nn.Module):
    def __init__(self, dim, heads, ff, dropout, decoder=False):
        super().__init__()
        self.attn = MultiHeadAttention(dim, heads, dropout)
        self.norm1 = nn.LayerNorm(dim)
        if decoder:
            self.cross = MultiHeadAttention(dim, heads, dropout)
            self.cross_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(ff, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, memory=None, src_mask=None):
        x = self.norm1(x + self.dropout(self.attn(x, x, mask)))
        if memory is not None:
            x = self.cross_norm(x + self.dropout(self.cross(x, memory, src_mask)))
        return self.norm2(x + self.dropout(self.ff(x)))


class Transformer(nn.Module):
    def __init__(self, src_size, tgt_size, dim=256, heads=8, ff=1024,
                 layers=3, dropout=0.1):
        super().__init__()
        self.src = nn.Embedding(src_size, dim, padding_idx=PAD)
        self.tgt = nn.Embedding(tgt_size, dim, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(TransformerLayer(dim, heads, ff, dropout)
                                     for _ in range(layers))
        self.decoder = nn.ModuleList(TransformerLayer(dim, heads, ff, dropout, True)
                                     for _ in range(layers))
        self.out = nn.Linear(dim, tgt_size)
        for embedding in (self.src, self.tgt):
            nn.init.normal_(embedding.weight, std=dim ** -0.5)
            nn.init.zeros_(embedding.weight[PAD])
        position = torch.arange(1024)[:, None]
        angles = position / (10000 ** (torch.arange(0, dim, 2) / dim))
        self.register_buffer("pe", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))

    def embed(self, tokens, embedding):
        return self.dropout(embedding(tokens) * math.sqrt(self.pe.size(1))
                            + self.pe[:tokens.size(1)])

    def encode(self, src):
        x = self.embed(src, self.src)
        mask = src.eq(PAD)[:, None, None, :]
        for layer in self.encoder:
            x = layer(x, mask)
        return x, mask

    def decode(self, tgt, state):
        memory, src_mask = state
        x = self.embed(tgt, self.tgt)
        # 目标端不能关注未来位置或补齐标记。
        length = tgt.size(1)
        future = torch.ones(length, length, dtype=torch.bool, device=tgt.device).triu(1)
        mask = future | tgt.eq(PAD)[:, None, None, :]
        for layer in self.decoder:
            x = layer(x, mask, memory, src_mask)
        return x

    def step(self, prefix, state):
        return self.out(self.decode(prefix, state)[:, -1]), state

    def forward(self, src, tgt):
        return self.out(self.decode(tgt, self.encode(src)))


def make_model(name, de, en, dropout=None):
    options = {} if dropout is None else {"dropout": dropout}
    if name == "transformer":
        return Transformer(len(de), len(en), **options)
    if name not in MODELS:
        raise ValueError(name)
    return GRUTranslator(len(de), len(en), attention=name == "attention", **options)
