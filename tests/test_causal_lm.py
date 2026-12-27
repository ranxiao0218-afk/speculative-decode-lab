import unittest
from types import SimpleNamespace

import torch
from torch import nn

from causal_lm import as_draft, as_verifier
from decode import decode


class LocalTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 16)
        self.layer = nn.TransformerEncoderLayer(
            16, 2, 32, dropout=0.0, batch_first=True
        )
        self.head = nn.Linear(16, 8)

    def forward(self, input_ids, use_cache):
        n = input_ids.shape[1]
        mask = torch.ones(n, n, dtype=torch.bool).triu(1)
        out = self.layer(self.embed(input_ids), src_mask=mask)
        return SimpleNamespace(logits=self.head(out))


class AdapterTests(unittest.TestCase):
    def test_causal_transformer(self):
        torch.set_num_threads(1)
        torch.manual_seed(27)
        model = LocalTransformer().eval()
        target = as_verifier(model)
        draft = as_draft(model)
        prefix = [1, 2, 3]
        proposed = [4, 3, 5]
        for i, row in enumerate(target(prefix, proposed)):
            torch.testing.assert_close(row, draft(prefix + proposed[:i]))
        result = decode(target, draft, prefix, 20, block=3, greedy=True)
        self.assertEqual(
            result.tokens, decode(target, None, prefix, 20, block=0, greedy=True).tokens
        )
        self.assertEqual(result.target_calls, 5)

    def test_refuse_training_mode_and_bad_temperature(self):
        with self.assertRaises(ValueError):
            as_verifier(LocalTransformer())
        with self.assertRaises(ValueError):
            as_draft(LocalTransformer().eval(), 0)
