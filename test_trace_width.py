"""Check prompt versus generated activation matching and the physical edit."""

import unittest
from types import SimpleNamespace

import torch

import trace_width as w
from reasoning_guard import questions as guard


class TraceWidths(unittest.TestCase):
    def test_alignment(self):
        n = torch.tensor([6, 9, 7])
        k = torch.tensor([2, 4, 0])
        a, b = w.masks(n, k, 13)
        self.assertEqual(a.sum(1).tolist(), k.tolist())
        self.assertEqual(b.sum(1).tolist(), k.tolist())
        self.assertFalse((a & b).any())
        self.assertEqual(a[0].nonzero().flatten().tolist(), [4, 5])
        self.assertEqual(b[0].nonzero().flatten().tolist(), [6, 7])
        with self.assertRaises(ValueError):
            w.masks(n, k, 12)
        self.assertEqual(w.span([6, 4, 35, 12, 2]), [6, 4])
        self.assertEqual(w.span([2, 4, 35]), [])
        self.assertEqual(w.span([12, 11]), [12, 11])

    def test_separation(self):
        fit, probe, retention = [
            {q.prompt for q in x}
            for x in (w.questions("fit"), w.questions("check"), guard())
        ]
        self.assertEqual([len(fit), len(probe)], [128, 32])
        self.assertFalse((fit & probe) | (probe & retention) | (fit & retention))
        self.assertEqual(
            sum((v for k, v in w.BLOCKS.items() if k != "all"), ()), tuple(range(26))
        )

    def test_causal_replay_equals_physical_edit(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        config = Ministral3Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            pad_token_id=0,
        )
        model = Ministral3ForCausalLM(config).eval()
        engine = SimpleNamespace(model=model)
        original = w.remember(engine)
        tests = [
            (
                torch.randint(1, 127, (4, 10)),
                torch.tensor([5] * 4),
                torch.tensor([5] * 4),
            )
        ]
        with torch.inference_mode():
            baseline = w.probs(engine, tests)
            cut = [
                (a[:32].contiguous(), b[:32].contiguous(), c[:, :32].contiguous())
                for a, b, c in original
            ]
            with w.patch(engine, cut, [0, 1]):
                patched = w.probs(engine, tests)
            self.assertTrue(torch.equal(w.probs(engine, tests), baseline))
            self.assertFalse(torch.equal(patched, baseline))
            for layer, weights in zip(w.layers_of(engine), cut, strict=True):
                w.assign(layer, weights)
            self.assertTrue(torch.equal(w.probs(engine, tests), patched))
            w.restore(engine, original)
            self.assertTrue(torch.equal(w.probs(engine, tests), baseline))

    def test_gguf_dependencies(self):
        import trace_deploy as d
        from reserved_replay import variants

        jobs = {job.key: job for job in d.jobs()}
        for arm in w.ARMS:
            self.assertIn(w.name(arm), variants())
            conv = jobs["trace-convert-" + arm]
            direct = jobs["trace-direct-" + arm]
            self.assertIn(w.done(arm), conv.requires)
            self.assertIn(conv.marker, direct.requires)
            self.assertIn(direct.marker, jobs["trace-long-" + arm].requires)

    def test_within_pair_effects(self):
        from trace_deploy import difference_cells, differences

        x = [[0.5, 0.25], [0.0, 0.75]] * 16
        y = [[0, 0.75], [0, 0.75]] * 16
        self.assertEqual(differences(x, y, 0), [25.0] * 16)
        self.assertEqual(differences(x, y, 1), [-25.0] * 16)
        self.assertEqual(difference_cells(x, y)[-1], 0)
        self.assertEqual(difference_cells(x, [[0, 0]] * 32)[-1], 16)
        with self.assertRaises(ValueError):
            differences(x, y[1:], 0)

    def test_pool_preserves_shared_prior(self):
        g = torch.eye(4)
        a = torch.tensor([[1.0, 2, 3, 4]])
        b = torch.tensor([[0.0, 1, 0, 1]])
        merged = w.pool(g + a.T @ a, g + b.T @ b)
        torch.testing.assert_close(merged, g + 0.5 * (a.T @ a + b.T @ b))
        self.assertIn(w.job().marker, w.followup().requires)
        self.assertFalse(w.ORIGINAL_ARMS.keys() & w.MIXED.keys())

    def test_pairwise_changes(self):
        from trace_deploy import transfer_counts

        base = [{"a", "b"}, {"e", "g"}, {"m"}]
        edit = [{"b", "c"}, {"f", "g"}, set()]
        self.assertEqual(transfer_counts(base, edit), [1, 1, 1, 1, 1, 1, 0, 1, 0])
        self.assertRaises(ValueError, transfer_counts, base, edit[:1])

    def test_matched_long_routes(self):
        import long_routes as route

        trials = list(route.jobs())
        self.assertEqual(len(trials), 8)
        self.assertLessEqual({"mixed_5120", *w.CONTRAST}, set(route.ARMS))
        self.assertEqual(len(set(route.prompts())), 288)
        self.assertEqual(route.pr.MODES[route.MODE], 768)
        for arm, task in zip(route.ARMS, trials[1:], strict=True):
            self.assertIn(route.INPUTS, task.requires)
            self.assertIn(route.study.tool.done(route.study.tag(arm)), task.requires)
            self.assertIn(route.path("teacher", route.FINAL, route.MODE), task.requires)
