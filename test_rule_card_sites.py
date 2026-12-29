"""Test selection independence, the intervention point, and sign controls."""

from types import SimpleNamespace
from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_card_sites as s

try:
    import torch
except ImportError:
    torch = None


def panel(gap):
    return [
        [-gap, gap, int(gap > 0)] if j in s.TARGET else [1, 1, 1] for j in range(48)
    ]


class Sites(TestCase):
    def test_higher_margin_can_leave_every_target_wrong(self):
        import rule_card_sites_report as report

        base = panel(-2)
        after = panel(-1)
        after[3] = base[3]
        after[0] = [0, -1, 0]
        result = report.opening("test", "check", base, after)
        self.assertEqual(result.split(" | ")[6:10], ["0", "1", "0", "11"])

    def test_ranking_uses_the_difference_both_ways(self):
        responses = {
            str(i): {"add": panel(-2), "subtract": panel(-2)} for i in s.p.SITES
        }
        for i, d in ((2, -1), (18, 1), (20, -4), (25, 2)):
            responses[str(i)] = {"add": panel(d - 2), "subtract": panel(-d - 2)}
        selected = s.choose(responses)
        self.assertEqual(selected, [[20, -1], [25, 1], [2, -1], [18, 1]])
        self.assertEqual(
            [list(s.signs(selected, k).values()) for k in s.ARMS],
            [[-1, 1, -1, 1], [1, -1, 1, -1], [-1, -1, -1, -1]],
        )
        responses.pop("20")
        self.assertRaises(ValueError, s.choose, responses)

    def test_no_gain_from_breaking_the_other_openings(self):
        results = {str(v): panel(v / 100) for v in s.GAINS}
        results["64"][0] = [0, -1, 0]
        self.assertEqual(s.select_gain(panel(-1), results), 16)
        results["4"] = results["16"]
        self.assertEqual(s.select_gain(panel(-1), results), 4)
        results.pop("4")
        self.assertRaises(ValueError, s.select_gain, panel(-1), results)

    @skipIf(torch is None, "requires torch")
    def test_sign_and_storage_limits(self):
        a = torch.ones(4, 5, dtype=torch.float16)
        for sign in (1, -1):
            out, n = s.replace(a, 2 * a, sign, 64)
            self.assertAlmostEqual(n, 0.5)
            self.assertTrue(torch.equal(out, a * (1 + 0.5 * sign)))
        self.assertRaises(ValueError, s.replace, a, a, 1, 1)
        self.assertRaises(ValueError, s.replace, a, 2 * a, -1, 2)
        self.assertRaises(ValueError, s.replace, a, 2 * a, 0, 1)

    @skipIf(torch is None, "requires torch")
    def test_mute_removes_the_local_adapter_at_the_opening_only(self):
        layer = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(3))
        data = torch.arange(18, dtype=torch.float32).view(2, 3, 3)
        raw = data.clone()
        u, v = torch.tensor([0, 1]), torch.tensor([1, 2])
        gold = torch.tensor([1, 0])
        body = SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=layer))]
        )
        engine = SimpleNamespace(model=SimpleNamespace(lm_head=lambda x: x))
        shift = torch.tensor([[2.0, 1.0, -1.0], [1.0, -1.0, 0.0]])

        def suffix(body, saved, pos, site):
            return layer(data)

        with (
            torch.no_grad(),
            patch.object(s.q.core, "backbone_of", return_value=body),
            patch.object(s.c.h.replay, "suffix", side_effect=suffix),
            patch.object(s.c, "metric", side_effect=lambda y, g: y),
            layer.register_forward_hook(lambda mod, args, out: out + 3),
        ):
            for mode, change in (("add", shift), ("subtract", -shift), ("mute", -3)):
                value = s.probe(engine, (None, (u, v, gold)), [], 0, shift, mode)
                expected = raw + 3
                expected[u, v] += change
                self.assertTrue(torch.equal(expected, value))
                self.assertTrue(torch.equal(layer(data), raw + 3))
        self.assertTrue(torch.equal(data, raw))

    def test_schedule_and_control_dependencies(self):
        import campaign
        import rule_anchor_trial as t
        import rule_product_alone as a
        import rule_transfer_work as w

        jobs = list(campaign.sequence_jobs())
        self.assertEqual(sum(j.marker == s.DONE for j in jobs), 1)
        self.assertIn(s.p.DONE, s.job().requires)
        for arm in s.ARMS:
            self.assertEqual(t.family(arm), (s, s.reset))
            self.assertEqual(w.files(arm), (s.model(arm), s.path(arm)))
            self.assertIn(s.DONE, next(a.jobs([arm])).requires)
            self.assertIn(w.marker(s.p.ARMS[0]), w.job(arm).requires)
            for token in ("direct", "year", "fresh", "locked"):
                self.assertEqual(sum(j.marker == t.marker(arm, token) for j in jobs), 1)
