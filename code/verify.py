"""核验模型与解码逻辑，使用人工序列，不下载数据。"""
import argparse

import torch

from data import BOS, EOS, PAD, SEED
from decode import bleu, generate
from model import MODELS, make_model


def check_model(name):
    vocab = range(4096)
    model = make_model(name, vocab, vocab).eval()
    src = torch.tensor([[BOS, 5, 6, EOS], [BOS, 7, EOS, PAD]])
    tgt = torch.tensor([[BOS, 5, 6], [BOS, 7, 8]])
    with torch.no_grad():
        output = model(src, tgt)
        assert output.shape == (2, 3, len(vocab))
        # 更改未来词或在源端补齐，已有位置的预测不应改变。
        changed = tgt.clone()
        changed[:, -1] = 10
        torch.testing.assert_close(model(src, changed)[:, :-1], output[:, :-1])
        padded = torch.nn.functional.pad(src, (0, 2), value=PAD)
        torch.testing.assert_close(model(padded, tgt), output, atol=1e-5, rtol=1e-5)
        state = model.encode(src)
        if name == "attention":
            _, _, weights = model.decode(tgt, state)
            assert weights[1, :, -1].eq(0).all()
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(tgt).float())
        for i in range(tgt.size(1)):
            logits, state = model.step(tgt[:, :i+1], state)
            torch.testing.assert_close(logits, output[:, i], atol=1e-5, rtol=1e-5)
        for width in (1, 3):
            batch = generate(model, src, width, 6)
            for i in range(len(src)):
                single = generate(model, src[i:i+1], width, 6)
                assert batch[i].tolist()[:single.size(1)] == single[0].tolist()
    model.train()
    torch.nn.functional.cross_entropy(model(src, tgt)[:, -1], tgt[:, -1]).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    return sum(p.numel() for p in model.parameters())


class Example:
    """贪心会选 4，保留两个候选时最优序列是 5、EOS。"""
    def eval(self):
        return self

    def encode(self, src):
        return (src,)

    def step(self, prefix, state):
        scores = torch.full((len(prefix), 7), -20.0)
        if prefix.size(1) == 1:
            scores[:, 4:6] = torch.tensor([0.2, 0.0])
        else:
            scores[:, EOS] = 0
            scores[prefix[:, -1] == 4, 4:6] = -0.1
        return scores, state


def main():
    parser = argparse.ArgumentParser(description="核验模型、解码与指标")
    parser.add_argument("--cuda", action="store_true", help="额外执行 GPU 前向和反向传播")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    params = {name: check_model(name) for name in MODELS}
    print("可训练参数", params)
    assert abs(params["gru"] / params["transformer"] - 1) < 0.1
    src = torch.tensor([[BOS, EOS]])
    assert generate(Example(), src, 1).tolist() == [[4, EOS]]
    assert generate(Example(), src, 2).tolist() == [[5, EOS]]
    for n in (1, 2, 4):
        assert abs(bleu(["one two three four"], ["one two three four"], n) - 100) < 1e-6
    print("模型形状、因果性、补齐、梯度、逐步解码、束搜索和 BLEU 核验通过")
    if args.cuda:
        for name in MODELS:
            model = make_model(name, range(4096), range(4096)).cuda()
            batch = torch.tensor([[BOS, 5, 6, EOS], [BOS, 7, EOS, PAD]], device="cuda")
            loss = model(batch, batch[:, :-1]).square().mean()
            loss.backward()
            assert torch.isfinite(loss)
            print(name, "CUDA 小批次通过")


if __name__ == "__main__":
    main()
