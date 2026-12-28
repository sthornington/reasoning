"""Check the subtraction sign, channel identity and physical replay."""

import unittest
from types import SimpleNamespace

import torch

import trajectory_cut as t


class Trajectory(unittest.TestCase):
    def test_projection_and_signed_selection(self):
        x = torch.tensor([[1.0, 0, 1, 0, 1, 0, 0, 0], [0, 1, 0, 1, 0, 1, 0, 0]])
        w = torch.tensor([[1.0, 0, 0, 5, 3, 0, 0, 0]])
        parts = t.contributions(x, w, 2)
        torch.testing.assert_close(parts.sum(0), x @ w.T)
        err = parts[2].clone()
        for method, removed in (("local", 0), ("match", 2), ("rotate", 1)):
            selected = t.select(parts, err, 2, method, [1, 0])
            self.assertEqual(selected, [removed, 3])
            target = {"local": 0 * err, "match": err, "rotate": err.flip(0)}[method]
            losses = [
                (target - parts[j] - parts[3]).square().sum().item() for j in range(3)
            ]
            self.assertEqual(losses.index(min(losses)), removed)
        self.assertRaises(ValueError, t.select, parts, err, 2, "rotate", [0, 1])

    def test_calibration_rotation(self):
        order = t.permute()
        self.assertEqual(sorted(order), list(range(200)))
        for i, j in enumerate(order):
            self.assertNotEqual(i, j)
            self.assertEqual(i % 2, j % 2)
            if i < 128:
                self.assertEqual(i // 8, j // 8)
            else:
                self.assertEqual((i - 128) // 24, (j - 128) // 24)

    def test_physical_selection_is_reversible(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(61678)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            seq = torch.randint(3, 60, (10, 20))
            payload = (
                seq,
                (torch.arange(10).repeat(2), torch.tensor([7] * 10 + [18] * 10)),
            )
            before = {k: v.clone() for k, v in engine.model.state_dict().items()}
            reference = t.capture(engine, payload)[0]
            first = []
            for method in t.METHODS:
                with t.rollback(engine) as originals:
                    states, drops = t.capture(
                        engine,
                        payload,
                        originals,
                        reference,
                        5,
                        method,
                        8,
                        list(range(1, 20)) + [0],
                    )
                    first.append(drops[0])
                    replay = t.capture(engine, payload)[0]
                    for i, (w, initial) in enumerate(
                        zip(t.core.remember(engine), originals, strict=True)
                    ):
                        self.assertTrue(torch.equal(states[i], replay[i]))
                        self.assertEqual(drops[i][-1], 7)
                        self.assertEqual(w[0].shape, (40, 16))
                        kept = [j for j in range(64) if j // 8 not in drops[i]]
                        self.assertTrue(torch.equal(w[0], initial[0][kept]))
                        self.assertTrue(torch.equal(w[1], initial[1][kept]))
                        self.assertTrue(torch.equal(w[2], initial[2][:, kept]))
                for k, v in engine.model.state_dict().items():
                    self.assertTrue(torch.equal(before[k], v))
            self.assertTrue(all(v == first[0] for v in first))

    def test_control_and_scheduled_measurements(self):
        import campaign
        import layer_reserve as z
        import route_revision as rev

        plan = list(campaign.plan())
        order = {w.key: i for i, w in enumerate(plan)}
        self.assertEqual(len(plan), len(order))
        for k in t.FILES:
            n, _ = t.role(k)
            self.assertEqual(rev.student_file(k), t.path(k))
            self.assertNotIn(k, z.EDITS)
            self.assertIn(k, z.FILES)
            self.assertLess(order[t.job(n).key], order["state-tool-direct-" + k])
            self.assertLess(order[t.job(n).key], order["layer-reserve-" + k])
            self.assertLess(order["layer-reserve-" + k], order["work-repeat-" + k])
            self.assertLess(
                order["independent-direct-" + k], order["independent-deliberating-" + k]
            )
