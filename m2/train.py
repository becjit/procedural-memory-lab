"""Train from synthetic phrases only. Never overwrite the pinned runtime weights."""

import argparse
import hashlib
import json
from pathlib import Path

from .embedding import DATA, tokens

SEED = 7331


def train(target: Path) -> None:
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    raw = (DATA / "training.json").read_bytes()
    groups = json.loads(raw).values()
    texts = [tokens(s) for group in groups for s in group]
    vocab = sorted({word for words in texts for word in words})
    inputs = torch.tensor([[row.count(w) / len(row) for w in vocab] for row in texts])
    labels = torch.tensor([i for i, group in enumerate(groups) for _ in group])
    # Learn word vectors and a projection with supervised contrastive loss.
    words = nn.Parameter(torch.randn(len(vocab), 24) * 0.1)
    projection = nn.Linear(24, 16, bias=False)
    optimizer = torch.optim.Adam([words, *projection.parameters()], lr=0.02)
    same = labels[:, None] == labels[None, :]
    same.fill_diagonal_(False)
    targets = same.float() / same.sum(1, keepdim=True)
    for _ in range(100):
        optimizer.zero_grad()
        vectors = F.normalize(torch.tanh(projection(inputs @ words)))
        logits = (vectors @ vectors.T) / 0.15
        logits.fill_diagonal_(-1e4)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
    model = {
        "version": "retail-contrastive-v1",
        "seed": SEED,
        "training_sha256": hashlib.sha256(raw).hexdigest(),
        "words": dict(zip(vocab, words.detach().tolist(), strict=True)),
        "projection": projection.weight.detach().tolist(),
    }
    with target.open("x") as out:
        json.dump(model, out, sort_keys=True)
    print(len(texts), "training phrases,", len(vocab), "words, CPU", torch.__version__)
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    train(parser.parse_args().output)
