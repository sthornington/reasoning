"""Single-site responses, exact budget and control selection."""

from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import rule_width_mix as m


class WidthMix(TestCase):
    def test_four_background_partition(self):
        from rule_width_mix_report import reversals, stability

        data = [[1, -1, x, 1, 0, 0] for x in (-1, 0, 1, 1)]
        data[0][3] = 0
        data[0][4] = -1
        self.assertEqual(stability(data)[-4:], [1, 1, 1, 3])
        self.assertEqual(reversals(data, data), [1, 5, 4, 2, 1, 1])
        self.assertEqual(
            reversals([[v[2] * 0.125] for v in data], [[v[2]] for v in data]),
            [0, 1, 1, 0, 0, 1],
        )
        self.assertRaises(ValueError, stability, data[:3])
        self.assertRaises(ValueError, stability, [*data[:3], [1]])

    def test_width_bins(self):
        x = [0, 0, 18, 18, 0, 18]
        y = [18, 18, 0, 0, 18, 0]
        choices = m.layouts(x, y, {0, 1, 2, 3})
        self.assertEqual(len(set(map(tuple, choices))), 10)
        for row in choices:
            self.assertEqual(Counter(row[:4]), Counter(x[:4]))
            self.assertEqual(Counter(row[4:]), Counter(x[4:]))
            self.assertNotIn(row, (x, y))
        self.assertRaises(ValueError, m.layouts, x, [9] * 6, [])
        self.assertRaises(ValueError, m.layouts, x, y, {0})

    def test_endpoint_interpolation_includes_interactions(self):
        def val(v):
            return {"one": [[v, v > 0]]}

        # First site's effect averages (2+3)/2 and the second averages (1+2)/2.
        f = m.predict(
            val(-1), val(3), {"a": val(1), "b": val(0)}, {"a": val(0), "b": val(1)}
        )
        self.assertEqual(f([]), val(-1))
        self.assertEqual(f(["a"]), val(1.5))
        self.assertEqual(f(["b"]), val(0.5))
        self.assertEqual(f(["a", "b"]), val(3))
        self.assertRaises(ValueError, f, ["b", "b"])
        g = m.predict(
            val(0), val(6), {"a": val(1), "b": val(0)}, {"a": val(3), "b": val(6)}
        )
        self.assertEqual(g(["a"]), val(4))
        self.assertEqual(g(["a", "b"]), val(6))

    def test_protect_paths_and_prioritize_retention(self):
        v = {k: [[1.0, True] for _ in range(n)] for k, n in m.SIZES.items()}
        ref = m.group(v)
        v["both"][0] = [-1.0, False]
        v["product"][3] = [-2.0, False]
        g = m.group(v)
        self.assertEqual(tuple(g), m.SKILLS)
        self.assertEqual(g["Card"][0], [-1.0, False])
        self.assertEqual(g["Products"][1], [-2.0, False])
        self.assertEqual(m.score(g, ref)[0], 11 / 12)
        self.assertLess(m.score(g, ref), m.score(ref, ref))
        v["both"][0] = [1.0, False]
        self.assertRaises(ValueError, m.validate, v)

    def test_seeded_distance_control_and_reproducible_choice(self):
        lo = [18, 18, 0, 0, 18, 0]
        hi = [0, 0, 18, 18, 0, 18]

        def values(x):
            return {k: [[x, x > 0] for _ in range(n)] for k, n in m.SIZES.items()}

        def scan(sign):
            return {
                "base": values(0),
                "changes": {str(i): values(sign * (-1) ** i) for i in range(6)},
            }

        with patch.object(m.old.r.a, "SITES", [0, 1, 2, 3]):
            args = (hi, lo, [scan(1), scan(-1)], values(1), "depth")
            choices = m.select(*args)
            self.assertEqual(choices, m.select(*args))
        a, c = (v["layout"] for v in choices.values())
        self.assertNotEqual(a, c)
        self.assertEqual(len(m.different(a, hi)), len(m.different(c, hi)))
        self.assertEqual(
            m.score(m.group(choices["ranked"]["predicted"]), m.group(values(1)))[0], 1.0
        )

    def test_full_vocabulary_including_stop(self):
        import torch

        batch = m.q.m.nt.transfer.batch([([3, 4], [0, 1, 2]), ([4], [1, 2])], 0, "cpu")
        z = torch.tensor(
            [[3, 2, 0], [0, 2, 0], [0, 2, 1], [1, 2, 1], [0, 0, 1.0]],
            dtype=torch.float32,
        )
        self.assertEqual(m.margins(z.clone(), batch), [[-1.0, False], [1.0, True]])
        z[-1, 1] = 1
        self.assertEqual(m.margins(z.clone(), batch)[1], [0.0, False])
        z[2, 1] = float("nan")
        self.assertRaises(ValueError, m.margins, z, batch)

    def test_hook_matches_alternate_width_with_and_without_adapter(self):
        import torch
        from torch.nn import functional as F

        rng = torch.Generator().manual_seed(187)

        def draw(*size):
            return torch.randn(size, generator=rng)

        layer = SimpleNamespace(act_fn=F.silu)
        x = draw(3, 4, 8)
        wide = (draw(12, 8), draw(12, 8), draw(8, 12))
        for adapter in [None, (draw(4, 12), draw(8, 4))]:
            trio, factors = m.b.slice_layer(wide, adapter, [0, 3], 3)
            gate, up, down = trio
            z = F.silu(F.linear(x, gate)) * F.linear(x, up)
            expected = F.linear(z, down)
            if factors is not None:
                expected += 2 * F.linear(F.linear(z, factors[0]), factors[1])
            actual = m.patch((trio, factors))(layer, (x,), x)
            self.assertTrue(torch.equal(actual, expected))

    def test_activation_replay_agrees_with_true_edits_in_both_orders(self):
        import torch
        from transformers import MistralConfig, MistralForCausalLM

        cfg = MistralConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=3,
            max_position_embeddings=64,
            head_dim=8,
            pad_token_id=0,
            attn_implementation="eager",
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2345)
            engine = SimpleNamespace(model=MistralForCausalLM(cfg).eval())
            layers = m.b.core.remember(engine)
            book = []
            for i, w in enumerate(layers):
                adapter = (
                    (torch.randn(4, 24) * 0.4, torch.randn(16, 4) * 0.4)
                    if i == 1
                    else None
                )
                book.append({0: (w, adapter), 1: m.b.slice_layer(w, adapter, [2], 8)})
        split = {
            "product": [([5, 6, 7, 8], [9, 2]), ([3, 7], [4, 5, 2])],
            "missing": [([10, 5, 6], [4, 2])],
        }

        def pack(engine, items):
            return m.q.m.nt.transfer.batch(items, 0, "cpu")

        x = [0, 1, 0]
        y = [1, 0, 0]
        with (
            torch.no_grad(),
            patch.object(m.b.anchor, "SITES", [1]),
            patch.object(m, "SIZES", {"product": 2, "missing": 1}),
            patch.object(m.q, "pack", pack),
        ):
            original = m.measure(engine, split)
            for a, c in ((x, y), (y, x)):
                data = m.scan(engine, split, book, a, c)
                self.assertEqual(set(data["changes"]), {"0", "1"})
                for i in (0, 1):
                    with m.b.change(engine, book, m.flip(a, c, [i])):
                        self.assertEqual(
                            m.measure(engine, split), data["changes"][str(i)]
                        )
                self.assertEqual(m.measure(engine, split), original)
            for layer in m.b.core.layers_of(engine):
                self.assertFalse(layer.mlp._forward_hooks)
                self.assertFalse(layer.mlp.down_proj._forward_hooks)

    def test_schedule_keeps_real_deployment_and_matched_replay(self):
        import campaign
        import rule_anchor_trial as t
        import rule_budget_panel as p
        import rule_product_alone as products

        jobs = list(campaign.sequence_jobs())
        index = {j.marker: i for i, j in enumerate(jobs)}
        self.assertEqual(len(index), len(jobs))
        self.assertLess(index[m.DONE], index[t.mix.DONE])
        for arm in t.mix.ARMS:
            self.assertEqual(t.family(arm), (t.mix, t.mix.reset))
            self.assertIn(t.mix.DONE, jobs[index[products.marker(arm)]].requires)
            for panel in t.live.PANELS:
                self.assertLess(
                    index[t.marker(arm, panel)], index[t.marker(t.mix.reset, panel)]
                )
                self.assertLess(
                    index[t.marker(t.mix.reset, panel)], index[p.marker(arm)]
                )
            self.assertLess(
                index[t.marker(arm, "fresh")], index[t.marker(arm, "locked")]
            )

    def test_report_preserves_same_case_losses(self):
        import rule_width_mix_report as report

        self.assertEqual(
            report.matched([[0, True], [-1, False]], [[0, False], [0, True]]),
            [1, 0, 1, 1],
        )
        self.assertRaises(ValueError, report.matched, [], [[0, True]])
