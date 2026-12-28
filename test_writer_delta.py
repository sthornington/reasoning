"""Test the signed response objective and intervention data boundaries."""

import unittest
from functools import partial
from types import SimpleNamespace

import torch

import writer_delta as d


class Response(unittest.TestCase):
    def test_leave_one_pair_out(self):
        a = [[0, 0, 0], [1, 1, 9], [1, 1, 2]]
        b = [[0, 0, 0], [4, 1, 1], [1, 1, 2]]
        wins, losses, share, low, high = d.sensitivity(a, b)
        self.assertEqual((wins, losses, share), (1, 1, 0.5))
        self.assertAlmostEqual(low, 1 - (5 / 2) ** 0.5)
        self.assertAlmostEqual(high, (10 / 3) ** 0.5 - (2 / 3) ** 0.5)
        self.assertRaises(ValueError, d.sensitivity, a, [b[0], b[1], [1, 1, 1]])

    def test_direction(self):
        true = torch.tensor([[[0.8, 0.2]], [[0.1, 0.9]]])
        other = true.flip(0)
        scores = torch.cat([true, other]).log().requires_grad_()
        normalizer = (true.sqrt() - other.sqrt()).square().sum(-1).mean().item()
        for sign, excess in [(1, 0), (0, d.COEF), (-1, d.COEF * 4)]:
            value = d.loss(scores, true, other, sign, normalizer)
            self.assertAlmostEqual(value.item(), excess, places=6)
        gradient = torch.autograd.grad(
            d.loss(scores, true, other, 0, normalizer), scores
        )[0]
        self.assertTrue(gradient[2:].abs().sum() > 0)
        self.assertRaises(ValueError, d.loss, scores, true, other, 2, normalizer)
        self.assertRaises(ValueError, d.loss, scores, true, other, 1, 0)

    def test_train_only(self):
        p = torch.tensor([[[0.7, 0.3]]]).expand(d.w.FIT, 1, 2)
        self.assertGreater(d.power(p, 1 - p), 0)
        self.assertRaises(ValueError, d.power, p, p)
        self.assertRaises(ValueError, d.power, p[:-2], 1 - p[:-2])
        values = [list(range(d.w.HOLD))] * 3
        self.assertFalse(set(d.section(values, 0)[0]) & set(d.section(values, 1)[0]))

    def test_signed_training(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(728)
            cfg = Ministral3Config(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=48,
                num_hidden_layers=3,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                pad_token_id=11,
            )
            model = Ministral3ForCausalLM(cfg).eval().requires_grad_(False)
            engine = SimpleNamespace(model=model)
            qs = [[1, 3 + i, 34] for i in range(d.w.BATCH)]
            work = [[7, 20 + i, 5] for i in range(d.w.BATCH)]
            get = lambda flip: d.w.logits(
                engine, d.w.prepare(qs, work, flip, "cpu")
            ).softmax(-1)
            true, other = get(False), get(True)
            power = float((true.sqrt() - other.sqrt()).square().sum(-1).mean())
            fitted = []
            for sign in d.SIGNS.values():
                objective = partial(
                    d.objective, other=other, sign=sign, normalizer=power
                )
                delta, losses = d.w.train(
                    engine, qs, work, true, "cpu", objective=objective
                )
                self.assertTrue(torch.isfinite(delta).all())
                self.assertAlmostEqual(losses[0], (1 - sign) ** 2 * d.COEF, places=5)
                self.assertTrue(torch.equal(get(False), true))
                fitted.append(delta)
            self.assertFalse(torch.equal(fitted[0], fitted[2]))

    def test_plan(self):
        import campaign

        plan = list(campaign.plan())
        pos = {j.key: i for i, j in enumerate(plan)}
        self.assertEqual(len(pos), len(plan))
        self.assertEqual(set(d.SIGNS), set(d.t.RESPONSES))
        self.assertEqual(len(d.fresh()), 32)
        for n in d.t.WIDTHS:
            job = d.job(n)
            self.assertLess(pos[d.w.job(n).key], pos[job.key])
            for k in d.keys(n):
                self.assertEqual(d.t.receipt(k), job.marker)
                self.assertLess(pos[job.key], pos["state-tool-direct-" + k])
                self.assertLess(pos[job.key], pos["layer-reserve-" + k])
