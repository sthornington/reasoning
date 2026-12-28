"""Separate and replay shared and changing residual responses on a tiny decoder."""

import unittest
from types import SimpleNamespace

import torch

import paired_stream as s
import stream_geometry as geometry


class Paired(unittest.TestCase):
    def test_resampling_holds_family_sizes_fixed(self):
        groups = {"a": [0, 1], "b": [2]}
        self.assertEqual(s.gain_distribution(groups, {1}, {0, 2}), {-1: 1, 1: 2, 3: 1})
        self.assertEqual(s.gain_interval(groups, {1}, {0, 2}), (-1, 3))
        self.assertEqual(s.gain_interval(groups, {0, 1}, {2}), (-1, -1))
        self.assertEqual(s.gain_interval(groups, {2}, {2}), (0, 0))
        for invalid in ({"a": [1, 1]}, {"a": []}, {"a": [2], "b": [2]}):
            self.assertRaises(ValueError, s.gain_distribution, invalid, set(), set())
        self.assertRaises(ValueError, s.gain_interval, groups, {3}, set())

    def test_campaign_checks_each_control_before_its_repaired_files(self):
        import campaign

        jobs = list(campaign.plan())
        indices = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(indices), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for mode in ("direct", "deliberating"):
            start = "independent-" + mode + "-"
            for key in s.native.STREAM:
                self.assertLess(indices[start + s.native.b.BASE], indices[start + key])

    def test_omitting_one_layer_changes_which_correction_aligns(self):
        average = [[1, 0, 1], [0, 1, 0], [1, 0, 1]]
        contrast = [[1, 0, 0], [0, 1, 1], [0, 1, 1]]
        self.assertEqual(
            geometry.stability([average, contrast]), [1, 0.0, 1.0, 0.0, 1.0]
        )
        self.assertRaises(ValueError, geometry.stability, [average])

    def test_composed_weights_are_invariant_to_the_factor_basis(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7283)
            a = torch.randn(8, 19, dtype=torch.double)
            b = torch.randn(16, 8, dtype=torch.double)
            c = torch.randn_like(a)
            q = torch.linalg.qr(torch.randn(8, 8, dtype=torch.double)).Q
            rotated = (q @ a, b @ q.T)
            norm = float((b @ a).norm()) * s.d.ALPHA / s.d.RANK
            self.assertAlmostEqual(geometry.product((a, b), rotated), norm**2)
            layers = geometry.measure(
                {"common": [rotated], "change": [(c, b)], "both": [(a + c, b)]}
            )
            norms = geometry.summarize(layers)
            self.assertAlmostEqual(norms[0], norm)
            self.assertLess(norms[-1], 1e-6)
            self.assertRaises(ValueError, geometry.product, (a, b), (c, b.T))

    def test_each_width_uses_its_own_deployment_and_receipt(self):
        import layer_reserve as z
        import state_tools as tools
        import work_repeat as repeat

        for keys, base in (
            (s.FILES, s.f.model(next(iter(s.FILES)))),
            (s.native.STREAM, s.native.b.path(s.native.b.BASE)),
        ):
            self.assertEqual(len({z.marker(k) for k in keys}), 3)
            self.assertEqual(len({repeat.marker(k) for k in keys}), 3)
            for k in keys:
                self.assertEqual(tools.adapter_files(k)[0], base)
                self.assertEqual(z.adapter_base(k), base)
        for folded in (True, False):
            self.assertIn(s.job(folded=folded).marker, geometry.job(folded).requires)

    def test_recovery_categories(self):
        self.assertEqual(
            s.shared_recovery(
                set("abcdefg"), set("abc"), {"a"}, {"b"}, set("acdex"), set("bcdfx")
            ),
            [5, 1, 1, 1, 1, 1],
        )
        self.assertEqual(
            s.recoveries(set("abcd"), set("cde"), set("abdefg"), set("abdfh")),
            [5, 2, 1, 2, 2],
        )

    def test_center_and_response(self):
        x = torch.eye(24)
        y = torch.arange(24 * 16).view(24, 16).float() / 100
        means, change = s.split_error(y)
        torch.testing.assert_close(means + change, y)
        torch.testing.assert_close(means[::2], means[1::2])
        torch.testing.assert_close(change[::2], -change[1::2])
        for mode, target in zip(
            ("common", "change", "both"), (means, change, y), strict=True
        ):
            update = s.d.adapter(x, *s.solve(x, y, mode))
            torch.testing.assert_close(
                update, target * s.GAIN / (1 + s.RIDGE), atol=0.002, rtol=0.002
            )
        self.assertRaises(ValueError, s.split_error, y[:-1])

    def test_actual_prefix_pairs(self):
        train, test = s.panels()
        self.assertEqual((len(train), len(test)), (64, 32))
        a = ([1, 14, 34], [19, 20], [12, 13, 2])
        b = ([1, 16, 17, 34], [19, 21], [12, 16, 2])
        ids, (rows, pos), labels = s.batch([a, b], 0, "cpu")
        self.assertEqual(ids[rows, pos].tolist(), [34, 34, 12, 12])
        self.assertEqual(labels.tolist(), [[13, 16], [16, 13]])
        self.assertRaises(ValueError, s.batch, [a, a], 0, "cpu")

    def test_install_and_remove(self):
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
        payload = s.batch(cases, 0, "cpu")
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(6412)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            before, original, _ = s.run_layers(engine, payload)
            target = [v + 0.01 * torch.randn_like(v) for v in before]
            for arm in ("change", "common", "both"):
                states, scores, params = s.run_layers(
                    engine, payload, reference=target, arm=arm
                )
                self.assertFalse(torch.equal(scores, original))
                with s.d.install(engine, params):
                    replay, checked, _ = s.run_layers(engine, payload)
                    self.assertTrue(torch.equal(checked, scores))
                    self.assertTrue(
                        all(
                            torch.equal(a, b)
                            for a, b in zip(states, replay, strict=True)
                        )
                    )
                self.assertTrue(torch.equal(original, s.run_layers(engine, payload)[1]))


if __name__ == "__main__":
    unittest.main()
