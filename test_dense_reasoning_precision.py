import copy
import io
import itertools
import unittest

import torch
from torch import nn

import dense_reasoning_components as groups
import dense_reasoning_mixed as mixed
import dense_reasoning_trade as trade

c = mixed.c


class Trades(unittest.TestCase):
    def test_minimum(self):
        rng = torch.Generator().manual_seed(321)
        for n in range(1, 8):
            possibilities = [
                p for p in itertools.product(range(3), repeat=n) if sum(p) == n
            ]
            for _ in range(5):
                raw = torch.randint(0, 20, (3, n), generator=rng).double()
                convex = raw.clone()
                convex[0] = raw[0] + 2 * raw[1]
                for loss in (raw, convex, torch.ones_like(raw)):
                    best = min(
                        sum(loss[p[i], i].item() for i in range(n))
                        for p in possibilities
                    )
                    for solve in (trade.exact, trade.exchange):
                        order, k = solve(loss)
                        self.assertEqual(order.sort().values.tolist(), list(range(n)))
                        self.assertEqual(trade.cost(loss, order, k), best)

    def test_layout(self):
        for n in (14, 128, 9216, 16384):
            ids = torch.randperm(n)
            for k in (0, 1, n // 2):
                raw = mixed.pack_order(ids, k)
                decoded, num = mixed.parse_order(raw)
                self.assertEqual(k, num)
                self.assertTrue(torch.equal(decoded, ids))
            if n > 14:
                raw[14] |= 16384
                with self.assertRaises(ValueError):
                    mixed.parse_order(raw)
        with self.assertRaises(ValueError):
            mixed.pack_order(torch.zeros(16, dtype=torch.long), 0)
        with self.assertRaises(ValueError):
            mixed.pack_order(torch.arange(16), 9)

    def test_groups(self):
        self.assertEqual(len({groups.label(s) for s in groups.SOURCES}), 12)
        for original, attn, arm in groups.SOURCES:
            values = original, attn, arm
            self.assertEqual(
                groups.donor("embed_tokens.weight", values),
                groups.UNIFORM if original else groups.BASE,
            )
            self.assertEqual(
                groups.donor("layers.0.self_attn.v_proj.weight", values),
                groups.UNIFORM if attn else groups.BASE,
            )
            self.assertEqual(groups.donor("layers.0.mlp.up_proj.weight", values), arm)
            self.assertEqual(
                groups.donor("layers.0.input_layernorm.weight", values), groups.BASE
            )
        with self.assertRaises(ValueError):
            groups.bucket("unclassified")

    @torch.no_grad()
    def test_output_only(self):
        base = nn.Module()
        base.embed_tokens = nn.Embedding(10, 64)
        base.norm = nn.RMSNorm(64)
        block = nn.Module()
        base.layers = nn.ModuleList([block])
        block.input_layernorm, block.post_attention_layernorm = (
            nn.RMSNorm(64),
            nn.RMSNorm(64),
        )
        block.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(block.self_attn, name, nn.Linear(64, 64, bias=False))
        block.mlp = nn.Module()
        block.mlp.gate_proj = nn.Linear(64, 128, bias=False)
        block.mlp.up_proj = nn.Linear(64, 128, bias=False)
        block.mlp.down_proj = nn.Linear(128, 64, bias=False)
        base.bfloat16()
        ids = torch.randperm(128)
        flat, decoded = copy.deepcopy(base), copy.deepcopy(base)
        reference = io.BytesIO()
        size = c.transform(base, reference, ids[None, :], c.FLAT)
        reference.seek(0)
        self.assertEqual(c.transform(flat, reference), size)
        for k in (0, 1, 29, 64):
            data = io.BytesIO()
            self.assertEqual(mixed.transform(base, data, [(ids, k)], c.MIXED), size)
            self.assertEqual(len(data.getvalue()), len(reference.getvalue()))
            data.seek(0)
            self.assertEqual(mixed.transform(decoded, data), size)
            for (key, x), y in zip(
                flat.named_parameters(), decoded.parameters(), strict=True
            ):
                if k == 0 or not key.endswith("down_proj.weight"):
                    self.assertTrue(torch.equal(x, y), key)
            x, y = (c.ordered(m.layers[0].mlp)[-1] for m in (base, decoded))
            for idx, bits in ((ids[:k], 5), (ids[k : 128 - k], 4), (ids[128 - k :], 3)):
                if len(idx):
                    scale, values = c.codes(x[idx], bits)
                    expected = (
                        scale.float() * (values.float() - ((1 << (bits - 1)) - 1))
                    ).bfloat16()
                    self.assertTrue(torch.equal(y[idx], expected))
            for invalid in (
                data.getvalue()[:-1],
                data.getvalue() + b"a",
                reference.getvalue(),
            ):
                with self.assertRaises(ValueError):
                    mixed.transform(decoded, io.BytesIO(invalid))
