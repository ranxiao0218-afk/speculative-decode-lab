import unittest

import torch

from decode import decode, normalize, residual
from distribution import compare
from models import SuffixDraft, TinyLM, verifier


def constant(p):
    return lambda prefix, proposals: torch.tensor([p] * (1 + len(proposals)))


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_one_step_identity(self):
        # Enumerate probabilities exactly without using sample frequencies.
        for a, b in (
            ([1, 3, 0], [4, 0, 2]),
            ([3, 1, 2], [1, 1, 4]),
            ([0, 1, 0], [1, 0, 0]),
        ):
            p = normalize(torch.tensor(a))
            q = normalize(torch.tensor(b))
            accepted = torch.minimum(p, q)
            total = accepted + (1 - accepted.sum()) * residual(p, q)
            torch.testing.assert_close(total, p, atol=1e-14, rtol=0)

    def test_two_step_joint_distribution(self):
        self.assertLess(compare(2048)["total_variation"], 0.055)

    def test_rejection_discards_later_predictions(self):
        seen = []

        def target(prefix, proposed):
            seen.append(list(prefix))
            return torch.tensor([[0.0, 1.0]] + [[1.0, 0.0]] * len(proposed))

        out = decode(target, lambda _: torch.tensor([1.0, 0.0]), [0], 3, block=3)
        self.assertEqual(seen, [[0], [0, 1], [0, 1, 1]])
        self.assertEqual(out.tokens, [1, 1, 1])
        self.assertEqual(out.rejected, 3)

    def test_identical_distributions_bonus_and_cap(self):
        out = decode(constant([3, 1]), lambda _: torch.tensor([3, 1]), [1], 7, block=2)
        self.assertEqual(
            (len(out.tokens), out.target_calls, out.accepted, out.bonus), (7, 3, 5, 2)
        )

    def test_eos_on_accept_reject_and_bonus(self):
        for k, q in ((0, None), (2, torch.tensor([0, 1])), (2, torch.tensor([1, 0]))):
            out = decode(constant([0, 1]), lambda _: q, [0], 6, block=k, eos=1)
            self.assertEqual(out.tokens, [1])

    def test_context_rows_are_aligned(self):
        torch.manual_seed(9)
        scorer = verifier(TinyLM(5).eval())
        prefix, proposals = [1, 2, 3], [3, 2, 1]
        batch = scorer(prefix, proposals)
        for i in range(4):
            separate = scorer(prefix + proposals[:i], [])[0]
            torch.testing.assert_close(batch[i], separate, rtol=1e-5, atol=1e-7)

    def test_greedy_matches_baseline_across_lengths(self):
        torch.manual_seed(42)
        target = verifier(TinyLM(5).eval())
        draft = SuffixDraft([0, 1, 2, 3, 4] * 5, 5)
        for n in (0, 1, 2, 5, 21):
            expected = decode(target, None, [3], n, block=0, greedy=True)
            for k in (1, 2, 8):
                actual = decode(target, draft, [3], n, block=k, greedy=True)
                self.assertEqual(actual.tokens, expected.tokens)
                self.assertEqual(actual.accepted + actual.rejected + actual.bonus, n)

    def test_invalid_inputs(self):
        for weights in ([0, 0], [1, -1], [1, float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                normalize(torch.tensor(weights))
        with self.assertRaises(ValueError):
            decode(constant([1, 0]), lambda _: torch.ones(3), [0], 3)
        with self.assertRaises(ValueError):
            decode(lambda x, y: torch.ones(1, 2), lambda _: torch.ones(2), [0], 3)
        with self.assertRaises(ValueError):
            decode(constant([1, 0]), None, [0], -1)
