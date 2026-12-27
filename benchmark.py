"""Time single-request CPU generation with fixed token budgets."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import torch

from decode import decode
from models import SuffixDraft, train, verifier


def bench(steps, limit, repeats):
    torch.set_num_threads(1)
    model, ids, chars = train(steps)
    target = verifier(model)
    draft = SuffixDraft(ids, len(chars))
    prompt = ids[:9]
    rows = []
    for greedy in (True, False):
        for k in (0, 1, 2, 4, 8):
            decode(target, draft, prompt, 8, block=k, greedy=greedy)
            samples = []
            for seed in range(repeats):
                t = perf_counter()
                out = decode(
                    target, draft, prompt, limit, block=k, seed=seed, greedy=greedy
                )
                ms = 1000 * (perf_counter() - t)
                if greedy:
                    if not k:
                        reference = out.tokens
                    elif out.tokens != reference:
                        raise AssertionError("greedy paths diverged")
                samples.append(
                    dict(
                        seed=seed,
                        calls=out.target_calls,
                        ms=round(ms, 3),
                        accepted=out.accepted,
                        proposed=out.proposed,
                        rejections=out.rejected,
                        bonus=out.bonus,
                    )
                )
            rows.append(
                dict(
                    mode="greedy" if greedy else "sample",
                    block=k,
                    median_ms=median(x["ms"] for x in samples),
                    mean_calls=sum(x["calls"] for x in samples) / repeats,
                    example="".join(chars[i] for i in prompt + out.tokens),
                    samples=samples,
                )
            )
    return dict(
        torch=torch.__version__,
        platform=platform.system(),
        arch=platform.machine(),
        threads=1,
        train_steps=steps,
        tokens=limit,
        repeats=repeats,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.steps, args.tokens, args.repeats) < 1:
        parser.error("positive budgets required")
    print(json.dumps(bench(args.steps, args.tokens, args.repeats), indent=2))
