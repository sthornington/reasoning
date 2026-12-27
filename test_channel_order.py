"""Check full residual equivalence, matched interventions and transfer scoring."""

import re
import unittest

import torch

import channel_order as order
import order_deploy as deploy
import order_report
import order_storage
import order_transfer as transfer


class ChannelTest(unittest.TestCase):
    def test_tool_comparison_distinguishes_pending_and_zero(self):
        from publish import channel_comparison

        header = "| Model | Original | Original + | Compact | Compact + | Kept | Missed | Additional | All four |"
        item = "| Digit interaction | 5 | 14 | 14 | 5 | 9 | 8 | 5 | 0 |"
        self.assertEqual(channel_comparison(header), "")
        grid = channel_comparison(header + "\n" + item)
        self.assertEqual(grid.count("<td "), 5)
        self.assertIn(">0</td>", grid)
        with self.assertRaises(ValueError):
            channel_comparison(header + "\n" + item.replace("0 |", "6 |"))

    def test_symmetry_including_tied_head(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
            pad_token_id=0,
        )
        model = Ministral3ForCausalLM(cfg).eval()
        x = torch.randint(1, 127, (4, 9))
        p = torch.randperm(32).tolist()
        with torch.inference_mode():
            for layer in model.model.layers:
                layer.input_layernorm.weight.uniform_(0.25, 1.1)
                layer.post_attention_layernorm.weight.uniform_(0.3, 1.5)
            model.model.norm.weight.uniform_(0.1, 1.2)
            state = {k: v.clone() for k, v in model.named_parameters()}
            y = model(x, use_cache=False, output_hidden_states=True)
            order.permute(model, p)
            z = model(x, use_cache=False, output_hidden_states=True)
            torch.testing.assert_close(y.logits, z.logits, rtol=1e-5, atol=1e-6)
            for before, after in zip(y.hidden_states, z.hidden_states, strict=True):
                torch.testing.assert_close(before[..., p], after, rtol=1e-5, atol=1e-6)
            order.permute(model, order.inverse(p))
            self.assertTrue(
                all(torch.equal(state[k], v) for k, v in model.named_parameters())
            )
            with self.assertRaises(ValueError):
                order.permute(model, [0] * 32)
            model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.clone())
            with self.assertRaises(ValueError):
                order.axes(model)

    def test_change_cancels(self):
        energy, score = order.moments(
            torch.tensor([[2.0, 1.0], [5.0, 2.0], [4.0, 8.0], [7.0, 7.0]])
        )
        self.assertTrue(energy.min() > 0)
        self.assertEqual(score.tolist(), [0.0, 4.0])
        with self.assertRaises(ValueError):
            order.moments(torch.ones(7, 2))

    def test_swap_locations(self):
        x = torch.arange(8 * 5 * 6).reshape(8, 5, 6)
        last = torch.tensor([4, 4, 2, 2, 0, 0, 1, 1])
        indices = torch.tensor([0, 2, 5])
        expected = x.clone()
        for i in range(len(last)):
            expected[i, last[i], indices] = x[i ^ 1, last[i ^ 1], indices]
        got = order.exchange(x, last, indices)
        self.assertTrue(torch.equal(got, expected))
        self.assertTrue(torch.equal(x, order.exchange(got, last, indices)))

    def test_no_regrouping_control(self):
        seq = list(range(96))
        ranks = order.rank(seq, seq[::-1], block=8)
        self.assertEqual(ranks["contrast"], seq)
        self.assertEqual(ranks["energy"], seq[::-1])
        for r in ranks.values():
            self.assertEqual(sorted(r), seq)
        groups = [ranks["blocks"][k : k + 8] for k in range(0, 96, 8)]
        self.assertEqual(sorted(groups), [seq[k : k + 8] for k in range(0, 96, 8)])
        with self.assertRaises(ValueError):
            order.rank([1] * 9, [1] * 9, 8)

    def test_new_questions(self):
        groups = transfer.groups()
        self.assertEqual(len(groups), 128)
        pred = []
        for g in groups:
            a, b, c, d = [v["gold"] for v in g["rows"]]
            self.assertNotEqual(a, b)
            self.assertEqual(c, d)
            for r in g["rows"]:
                stem, opts = r["user"].split("\n")
                numbers = list(map(int, re.findall("[0-9]+", stem)))
                if g["kind"] == "capacity":
                    total, used, bound = numbers
                    yes = (
                        total - used < bound
                        if "fewer" in stem
                        else total - used >= bound
                    )
                else:
                    _old, now, other, bound = numbers
                    choice = now if "Does the amber" in stem else other
                    yes = choice < bound if "less" in stem else choice > bound
                self.assertIn(r["gold"] + " = " + ("yes." if yes else "no."), opts)
                pred.append([r["gold"], 2, True])
        self.assertEqual(len(transfer.solved(pred)), 64)
        pred[-1] = ["", 8, False]
        self.assertEqual(transfer.solved(pred), set(range(63)))
        pred[0] = ["invalid", 2, True]
        self.assertEqual(len(transfer.solved(pred)), 62)
        with self.assertRaises(ValueError):
            transfer.solved(pred[1:])

    def test_dependencies(self):
        jobs = list(deploy.jobs())
        self.assertEqual(len(jobs), 14)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for job in jobs:
            self.assertIn(order.MAP, job.requires)
        for arm in deploy.NAMES:
            q = next(j for j in jobs if j.marker == deploy.marker(arm, deploy.FMT))
            self.assertIn(deploy.marker("parent", "BF16"), q.requires)
            self.assertIn(deploy.conversion(arm), q.requires)
        self.assertEqual(deploy.tag("parent", deploy.FMT), deploy.earlier.tag("mass"))

    def test_packed_bytes_and_controls(self):
        import numpy as np

        x = np.arange(30, dtype=np.uint8).reshape(3, 10)
        y = x.reshape(3, 2, 5)[:, ::-1, :].reshape(x.shape).copy()
        order = [2, 3, 0, 1]
        self.assertTrue(order_storage.blocks_equal(y, x, order, 2))
        y[2, 4] += 1
        self.assertFalse(order_storage.blocks_equal(y, x, order, 2))
        with self.assertRaises(ValueError):
            order_storage.blocks_equal(y, x, [2, 0, 1, 3], 2)
        self.assertEqual(
            order_report.difference({2, 3, 7}, {3, 7, 8, 11})[:3], (2, 1, 2)
        )
        with self.assertRaises(ValueError):
            order_report.difference(set(), {64})
