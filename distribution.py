"""Compare a two-token joint distribution with its analytic reference."""

import json
import torch
from decode import decode

P = torch.tensor([[0.8, 0.2], [0.35, 0.65]], dtype=torch.float64)
Q = torch.tensor([[0.1, 0.9], [1.0, 0.0]], dtype=torch.float64)


def verify(prefix, proposals):
    return P[[prefix[-1], *proposals]]


def compare(n=8192):
    torch.set_num_threads(1)
    expected = P[0, :, None] * P
    counts = torch.zeros(2, 2, dtype=torch.long)
    for seed in range(n):
        a, b = decode(verify, lambda x: Q[x[-1]], [0], 2, block=2, seed=seed).tokens
        counts[a, b] += 1
    empirical = counts.double() / n
    return {
        "samples": n,
        "expected": expected.tolist(),
        "counts": counts.tolist(),
        "observed": empirical.tolist(),
        "total_variation": float((empirical - expected).abs().sum() / 2),
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
