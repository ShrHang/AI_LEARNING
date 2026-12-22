"""批量自回归解码。束宽为 1 时即贪心解码。"""
import torch
from sacrebleu.metrics import BLEU

from data import BOS, EOS, PAD, loader


def bleu(predictions, references, order=4):
    metric = BLEU(max_ngram_order=order, tokenize="13a", lowercase=False)
    return metric.corpus_score(predictions, [references]).score


@torch.no_grad()
def generate(model, src, width=1, max_length=80):
    model.eval()
    batch = src.size(0)
    state = model.encode(src)
    tokens = src.new_full((batch, 1), BOS)
    scores = torch.zeros(batch, 1, device=src.device)
    finished = torch.zeros_like(scores, dtype=torch.bool)
    lengths = torch.zeros_like(scores)
    for _ in range(max_length):
        logits, state = model.step(tokens, state)
        logp = logits.log_softmax(-1)
        logp[:, [BOS, PAD]] = -torch.inf
        # 完成的候选只追加 PAD，不再累加得分和长度。
        done = finished.flatten()
        logp = logp.masked_fill(done[:, None], -torch.inf)
        logp[:, PAD] = torch.where(done, 0.0, -torch.inf)
        vocab = logits.size(-1)
        candidates = scores[:, :, None] + logp.view(batch, -1, vocab)
        lengths = lengths + (~finished).float()
        penalty = ((5 + lengths) / 6).pow(0.6)
        rank = candidates / penalty[:, :, None]
        indices = rank.flatten(1).topk(width, dim=1).indices
        scores = candidates.flatten(1).gather(1, indices)
        parent, word = indices // vocab, indices % vocab
        rows = (parent + torch.arange(batch, device=src.device)[:, None] * finished.size(1)).flatten()
        state = tuple(x.index_select(0, rows) for x in state)
        tokens = torch.cat((tokens.index_select(0, rows), word.reshape(-1, 1)), 1)
        lengths = lengths.gather(1, parent)
        finished = finished.gather(1, parent) | word.eq(EOS)
        if finished.all():
            break
    return tokens[::width, 1:]


def translate(model, pairs, en, device, batch_size, width=1, max_length=80):
    predictions = []
    for src, _ in loader(pairs, batch_size):
        tokens = generate(model, src.to(device), width, max_length)
        predictions.extend(en.decode(tokens.tolist()))
    return predictions
