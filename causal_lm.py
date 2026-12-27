"""Adapters for local causal LMs that return an object with a logits tensor."""

import math
import torch


def as_verifier(model, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    if model.training:
        raise ValueError("call model.eval() before sampling")

    @torch.inference_mode()
    def score(prefix, proposals):
        device = next(model.parameters()).device
        ids = torch.tensor([prefix + proposals], device=device)
        logits = model(input_ids=ids, use_cache=False).logits
        if logits.ndim != 3 or logits.shape[:2] != ids.shape:
            raise ValueError("expected logits for all positions [1,T,V]")
        return (logits[0, len(prefix) - 1 :].float() / temperature).softmax(-1).cpu()

    return score


def as_draft(model, temperature=1.0):
    score = as_verifier(model, temperature)
    return lambda prefix: score(prefix, [])[0]
