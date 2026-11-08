"""Train a tiny decoder-only transformer LM on a small character corpus.

Usage: uv run python examples/train_tiny_lm.py
"""

import math
import os
import random

from mu.nn import CrossEntropyLoss, SGD, TransformerLM
from mu.tensor import Tensor, no_grad


def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def build_vocab(text):
    chars = sorted(set(text))
    return chars, {c: i for i, c in enumerate(chars)}


def make_batch(ids, batch, seq):
    xs, ts = [], []
    for _ in range(batch):
        i = random.randrange(0, len(ids) - seq)
        xs.append(ids[i : i + seq])
        ts.append(ids[i + 1 : i + seq + 1])
    return Tensor(xs), Tensor(ts)


def main():
    random.seed(0)
    here = os.path.dirname(os.path.abspath(__file__))
    text = load_corpus(os.path.join(here, "data", "tiny.txt"))
    chars, stoi = build_vocab(text)
    data = [stoi[c] for c in text]
    vocab = len(chars)

    split = int(len(data) * 0.9)
    train, valid = data[:split], data[split:]
    print(f"corpus chars: {len(data)}, vocab: {vocab}")

    model = TransformerLM(vocab, d_model=32, heads=4, d_ff=64, blocks=2, max_seq=64)
    opt = SGD(model.parameters(), lr=0.05)
    loss_fn = CrossEntropyLoss()
    seq, batch, steps = 32, 4, 60

    first = None
    for step in range(steps):
        opt.zero_grad()
        x, t = make_batch(train, batch, seq)
        loss = loss_fn(model(x), t)
        val = loss.item()
        loss.backward()
        opt.step()
        first = val if first is None else first
        if step % 10 == 0:
            print(f"step {step}: loss {val:.4f} ({val / math.log(2):.2f} bits/char)")

    with no_grad():
        losses = []
        for i in range(0, len(valid) - seq, seq):
            x = Tensor([valid[i : i + seq]])
            t = Tensor([valid[i + 1 : i + seq + 1]])
            losses.append(loss_fn(model(x), t).item())
    valid_loss = sum(losses) / len(losses)
    print(f"done: train {first:.4f} -> {val:.4f}, valid {valid_loss:.4f}")

    with no_grad():
        ids = [stoi[c] for c in "the little model "]
        for _ in range(80):
            logits = model(Tensor([ids[-seq:]])).tolist()[0][-1]
            ids.append(max(range(vocab), key=lambda i: logits[i]))
    print("sample: " + "".join(chars[i] for i in ids))


if __name__ == "__main__":
    main()
