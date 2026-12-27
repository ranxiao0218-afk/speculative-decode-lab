"""Single-sequence speculative sampling, CPU reference implementation."""

from dataclasses import dataclass, field

import torch


@dataclass
class Output:
    tokens: list = field(default_factory=list)
    target_calls: int = 0
    proposed: int = 0
    accepted: int = 0
    rejected: int = 0
    bonus: int = 0


def normalize(x):
    if x.ndim != 1 or x.numel() == 0:
        raise ValueError("expected vocabulary vector")
    x = x.to(dtype=torch.float64, device="cpu")
    total = x.sum()
    if not torch.isfinite(total) or total <= 0 or (x < 0).any():
        raise ValueError("invalid probability mass")
    return x / total


def residual(target, draft):
    """Correction distribution after a rejection. Inputs must be normalized."""
    return normalize((target - draft).clamp_min(0))


def sample(probs, rng):
    return int(torch.multinomial(probs, 1, generator=rng))


def probabilities(weights, greedy):
    p = normalize(weights)
    if greedy:
        return torch.zeros_like(p).scatter_(0, p.argmax().view(1), 1.0)
    return p


@torch.inference_mode()
def decode(target, draft, prompt, limit, *, block=4, seed=7, greedy=False, eos=None):
    """target(prefix, proposals) must return one predictive row per proposal plus a bonus row."""
    if not prompt or limit < 0 or block < 0:
        raise ValueError("nonempty prompt and nonnegative lengths required")
    if block and draft is None:
        raise ValueError("a proposal model is required")
    out = Output()
    rng = torch.Generator().manual_seed(seed)
    while len(out.tokens) < limit:
        prefix = list(prompt) + out.tokens
        proposals = []
        qs = []
        for _ in range(min(block, limit - len(out.tokens))):
            q = probabilities(draft(prefix + proposals), greedy)
            token = sample(q, rng)
            qs.append(q)
            proposals.append(token)
            if token == eos:
                break
        out.proposed += len(proposals)
        scores = target(prefix, proposals)
        out.target_calls += 1
        if scores.ndim != 2 or len(scores) != len(proposals) + 1:
            raise ValueError("verifier must return K+1 rows")
        for i, token in enumerate(proposals):
            p = probabilities(scores[i], greedy)
            q = qs[i]
            if p.shape != q.shape:
                raise ValueError("draft and target must share vocabulary")
            # The proposed token has positive q mass by construction.
            accept = min(1.0, float(p[token] / q[token]))
            if torch.rand((), generator=rng, dtype=torch.float64).item() < accept:
                out.tokens.append(token)
                out.accepted += 1
                if token == eos:
                    return out
            else:
                corrected = sample(residual(p, q), rng)
                out.rejected += 1
                out.tokens.append(corrected)
                if corrected == eos:
                    return out
                # Later rows condition on a prefix that did not survive verification.
                break
        else:
            if len(out.tokens) < limit:
                extra = sample(probabilities(scores[-1], greedy), rng)
                out.tokens.append(extra)
                out.bonus += 1
                if extra == eos:
                    return out
    return out
