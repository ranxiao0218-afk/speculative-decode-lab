"""A trained character GRU verifier and an inexpensive suffix-count draft."""

from collections import Counter, defaultdict

import torch
from torch import nn
from torch.nn import functional as F


class SuffixDraft:
    def __init__(self, corpus, vocab, order=3):
        if order < 0:
            raise ValueError("nonnegative order required")
        self.order = order
        counts = defaultdict(Counter)
        for i, token in enumerate(corpus):
            for width in range(min(i, order) + 1):
                counts[tuple(corpus[i - width : i])][token] += 1
        self.table = {}
        for key, row in counts.items():
            weights = torch.zeros(vocab, dtype=torch.float64)
            for token, count in row.items():
                weights[token] = count
            self.table[key] = weights / weights.sum()

    def __call__(self, prefix):
        for width in range(min(len(prefix), self.order), 0, -1):
            row = self.table.get(tuple(prefix[-width:]))
            if row is not None:
                return row
        return self.table[()]


class TinyLM(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, 24)
        self.gru = nn.GRU(24, 48, batch_first=True)
        self.head = nn.Linear(48, vocab)

    def forward(self, ids):
        return self.head(self.gru(self.embed(ids))[0])


def verifier(model):
    @torch.inference_mode()
    def score(prefix, proposals):
        # Logits at the final prompt position predict the first proposed token.
        ids = torch.tensor([prefix + proposals])
        rows = model(ids)[0, len(prefix) - 1 :]
        return torch.softmax(rows.double(), dim=-1)

    return score


def train(steps):
    if steps < 1:
        raise ValueError("training steps must be positive")
    lines = [
        f'{{"tool":"{tool}","zone":"{zone}"}}\n'
        for tool in ("weather", "traffic", "hotels")
        for zone in ("east", "west", "north", "south")
    ]
    text = "".join(lines)
    chars = sorted(set(text))
    ids = [chars.index(c) for c in text]
    torch.manual_seed(17)
    model = TinyLM(len(chars))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    corpus = torch.tensor(ids * 2)
    for _ in range(steps):
        starts = torch.randint(len(ids), (16, 1))
        chunks = corpus[starts + torch.arange(41)]
        logits = model(chunks[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), chunks[:, 1:].reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval(), ids, chars
