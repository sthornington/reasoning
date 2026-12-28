"""Matched control, weighting invariants, held-out design and fit replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import stream_balance as b


class Balance(unittest.TestCase):
    def test_scales_and_rotation(self):
        torch.manual_seed(9921)
        x = torch.randn(64, 32)
        y = torch.randn(64, 16)
        for factor in (1, 2.5, 8):
            design, target = b.weighted(x, y, factor, "weighted")
            control, rotated = b.weighted(x, y, factor, "rotated")
            torch.testing.assert_close(design, control)
            a, c = b.p.split_error(y)
            torch.testing.assert_close(target, a + factor * c)
            torch.testing.assert_close(rotated.norm(), target.norm())
            torch.testing.assert_close(
                b.p.split_error(rotated)[0], a, atol=1e-6, rtol=1e-5
            )
            for j in range(0, 64, 16):
                torch.testing.assert_close(rotated[j], a[j] + factor * c[j + 14])
                torch.testing.assert_close(rotated[j + 3], a[j + 3] + factor * c[j + 1])
            if factor == 1:
                torch.testing.assert_close(design, x)
                torch.testing.assert_close(target, y)
        self.assertEqual(b.emphasis(torch.tensor([[1.0], [-1.0]])), 1.0)
        self.assertEqual(b.emphasis(torch.tensor([[4.0], [2.0]])), 3.0)
        self.assertEqual(b.emphasis(torch.ones(8, 2)), 8.0)
        self.assertRaises(ValueError, b.weighted, x, y, 1, "bad")
        self.assertRaises(ValueError, b.weighted, x[:-2], y[:-2], 5, "weighted")

    def test_shared_prefix_hides_differing_token(self):
        cases = b.fresh()
        self.assertEqual(len(cases), 128)
        self.assertEqual(
            [sum(q.domain == k for q in cases) for k in b.s.lessons.KINDS], [32] * 4
        )
        tok = SimpleNamespace(
            encode=lambda s, add_special_tokens: list(map(ord, s)),
            pad_token_id=0,
            eos_token_id=2,
        )
        prompts = [[1, 8, i + 7] for i in range(len(cases))]
        with patch.object(b.s.live.pr, "tokenize", return_value={"direct": prompts}):
            ids, (rows, points), labels = b.direct(tok, "cpu")
        self.assertTrue(
            torch.equal(ids[rows[:128], points[:128]], torch.arange(7, 135))
        )
        for i, q in enumerate(cases):
            actual = tok.encode(" " + q.answer, False) + [2]
            pos = points[len(cases) + i].item()
            prefix = ids[i, len(prompts[i]) : pos + 1].tolist()
            self.assertEqual(prefix, actual[: len(prefix)])
            self.assertEqual(labels[i, 0], actual[len(prefix)])
            self.assertNotEqual(labels[i, 0], labels[i, 1])
            self.assertEqual(labels[i ^ 1, 1], labels[i, 0])

    def test_conditioned_fit_replays(self):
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
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        cases = [([1, i + 3, 34], [10, 11 + i], [i + 9, 2]) for i in range(16)]
        payload = b.p.batch(cases, 0, "cpu")
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(7345)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            before, original, _ = b.p.run_layers(engine, payload)
            target = [v + 0.01 * torch.randn_like(v) for v in before]
            for mode in ("weighted", "rotated"):
                _, pred, pairs = b.p.run_layers(
                    engine,
                    payload,
                    reference=target,
                    arm=mode,
                    solver=b.balanced_solver([2, 3, 4]),
                )
                self.assertFalse(torch.equal(pred, original))
                with b.d.install(engine, pairs):
                    self.assertTrue(
                        torch.equal(pred, b.p.run_layers(engine, payload)[1])
                    )
                self.assertTrue(
                    torch.equal(original, b.p.run_layers(engine, payload)[1])
                )

    def test_deployment_artifacts_are_independent(self):
        import campaign
        import layer_reserve as z
        import state_tools as st
        import work_repeat

        jobs = list(campaign.plan())
        order = {w.key: i for i, w in enumerate(jobs)}
        self.assertEqual(len(order), len(jobs))
        self.assertEqual(len({w.marker for w in jobs}), len(jobs))
        for folded in (False, True):
            reference = b.source(folded)
            for key in b.files(folded):
                self.assertEqual(
                    st.adapter_files(key), (z.adapter_base(reference), b.path(key))
                )
                self.assertNotEqual(z.marker(key), z.marker(reference))
                self.assertNotEqual(
                    work_repeat.marker(key), work_repeat.marker(reference)
                )
                self.assertLess(order[b.job(folded).key], order["layer-reserve-" + key])
                self.assertLess(
                    order["state-tool-direct-" + key],
                    order["independent-direct-" + key],
                )


if __name__ == "__main__":
    unittest.main()
