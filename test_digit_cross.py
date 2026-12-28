"""Independent cases, intervention boundaries and local MLP replay."""

import unittest
from types import SimpleNamespace

import digit_cross as c


class Cross(unittest.TestCase):
    def test_width_effect_uses_equal_references(self):
        import digit_report as report

        def block(a, b, s):
            return {
                key: {"full": [value] * 4}
                for key, value in zip(
                    ("unaltered", "matched", "shuffled"), (a, b, s), strict=True
                )
            }

        data = {
            "small": block((10, 1), (17, 2), (8, 0)),
            "wide": block((20, 2), (48, 16), (7, 1)),
        }
        self.assertEqual(report.width_effect(data, "unaltered", 0), [21] * 4)
        self.assertEqual(report.width_effect(data, "unaltered", 1), [13] * 4)
        self.assertEqual(report.width_effect(data, "shuffled", 0), [32] * 4)
        data["wide"]["matched"]["full"].pop()
        self.assertRaises(ValueError, report.width_effect, data, "unaltered", 0)

    def test_repeated_interventions_share_only_calibration_with_earlier_sets(self):
        import digit_align as a

        rerun = c.prompts(True)
        c.f.verify(rerun)
        self.assertEqual(rerun, a.panel(True))
        for panel in (c.f.cases(), c.prompts(), a.panel()):
            self.assertEqual(panel[:400], rerun[:400])
            self.assertFalse({q for q, _, _ in panel} & {q for q, _, _ in rerun[400:]})
        for module in (a, c):
            trial = module.job(True)
            self.assertEqual(trial.requires, (module.DONE,))
            self.assertNotEqual(trial.marker, module.DONE)
            self.assertEqual(trial.command[-1], "--repeat")

    def test_cases_and_control(self):
        old = c.f.cases()
        rows = c.prompts()
        c.f.verify(rows)
        self.assertEqual(old[:400], rows[:400])
        self.assertFalse({q for q, _, _ in old} & {q for q, _, _ in rows[400:]})
        for i, (q, work, ans) in enumerate(rows):
            case = SimpleNamespace(
                prompt=q,
                uid="cross-fit-only",
                answer=ans,
                domain="balance" if i // 100 % 2 == 0 else "grid",
            )
            self.assertEqual(c.s.lessons.calculate(case), work)

    def test_reconstruct_with_adapter(self):
        import torch
        import torch.nn.functional as F

        rng = torch.Generator().manual_seed(402)

        def matrix(rows, cols):
            return torch.randn(rows, cols, generator=rng)

        x = matrix(16, 6)
        g, u, down = matrix(7, 6), matrix(7, 6), matrix(6, 7)
        a, b = matrix(3, 7), matrix(6, 3)
        parts = c.components(x, (g, u, down), F.silu)
        h = F.silu(x @ g.T) * (x @ u.T)
        torch.testing.assert_close(parts["product"], h)
        torch.testing.assert_close(
            c.response(parts, (g, u, down), (a, b)),
            h @ down.T + c.s.d.ALPHA / c.s.d.RANK * ((h @ a.T) @ b.T),
        )

    def test_final_position_and_rollback(self):
        import torch

        layer = torch.nn.Identity()
        goes = torch.arange(6).reshape(3, 2)
        ends = torch.tensor([2, 0, 1])
        x = torch.zeros((3, 3, 2), dtype=torch.long)
        with c.replace_output(layer, goes, ends):
            result = torch.cat([layer(x[:2]), layer(x[2:])])
        expected = x.clone()
        expected[torch.arange(3), ends] = goes
        self.assertTrue(torch.equal(result, expected))
        with self.assertRaises(ValueError), c.replace_output(layer, goes, ends):
            layer(x[:2])
        self.assertFalse(layer._forward_hooks)

    def test_full_vocab_and_constrained(self):
        examples = [([0], 1, i % 10) for i in range(400)]
        correct = [q[-1] for q in examples]
        top = correct.copy()
        top[0] = 35
        out = c.score_predictions(top, correct, examples)
        self.assertEqual(out["nondigits"], 1)
        self.assertEqual(out["full"][0], [99, 49])
        self.assertEqual(out["digits"][0], [100, 50])


class SuffixTests(unittest.TestCase):
    def test_suffix_removes_exactly_the_requested_digits(self):
        import digit_completion as dc

        sample = ([1, 2, 3, 4, 5, 6, 7], (1, 4, 6), 8)
        self.assertEqual(dc.split(sample, "last"), (list(range(1, 8)), [8, 2]))
        self.assertEqual(dc.split(sample, "two"), (list(range(1, 7)), [7, 8, 2]))
        self.assertEqual(dc.split(sample, "whole"), (list(range(1, 6)), [6, 7, 8, 2]))
        self.assertRaises(ValueError, dc.split, sample, "unknown")

    def test_suffix_counts_do_not_reward_partial_output(self):
        from unittest.mock import patch

        import digit_completion as dc

        rows = [([1, 2, 3, 4, 5, 6, 7], (1, 4, 6), 8)] * 400
        data = {
            m: {"seconds": 1.0, "tokens": [dc.split(v, m)[1] for v in rows]}
            for m in dc.MODES
        }
        with patch.object(dc, "cached", return_value=rows):
            data["whole"]["tokens"][0] = [6, 7, 2]
            data["whole"]["tokens"][3] = [5, 7, 8, 2]
            data["whole"]["tokens"][6] = [6] * dc.LIMIT
            self.assertEqual(dc.trajectory(data), (398, 397, 397, 2, 0))
            a, b, p, n = dc.score(data)["whole"]
            self.assertEqual((len(a), len(b), len(p), n), (399, 397, 197, 2))
            data["last"]["tokens"][0] = [8]
            self.assertRaises(ValueError, dc.score, data)

    def test_generated_cases_cached_independently(self):
        import rolling_tasks as t

        levels = dict.fromkeys(t.KINDS, 3)
        sample = t.panel(717, "fit", levels)
        n = len(sample)
        first = sample.pop(0)
        self.assertEqual(t.panel(717, "fit", levels)[0], first)
        self.assertEqual(len(t.panel(717, "fit", levels)), n)
        levels[t.KINDS[0]] = 4
        self.assertNotEqual(t.panel(717, "fit", levels)[0], first)


class Align(unittest.TestCase):
    def test_affine_change_is_folded_before_the_nonlinearity(self):
        import torch

        import digit_align as a

        rng = torch.Generator().manual_seed(148)
        x = torch.randn((20, 6), generator=rng)
        expected = x @ torch.randn((6, 6), generator=rng)
        d = a.correction(x, expected, torch.zeros(40, 6))
        self.assertLess((x + x @ d - expected).norm(), (x - expected).norm())
        g, u, down = [
            torch.randn(size, generator=rng) for size in ((8, 6), (8, 6), (6, 8))
        ]
        f, h, k = a.fold((g, u, down), d)
        torch.testing.assert_close(x @ f.T, (x + x @ d) @ g.T)
        torch.testing.assert_close(x @ h.T, (x + x @ d) @ u.T)
        self.assertIs(k, down)
        unchanged = a.correction(x, x, torch.zeros(40, 6))
        self.assertEqual(float(unchanged.norm()), 0)
        self.assertRaises(ValueError, a.correction, x, x, x)

    def test_alignment_controls_and_holdout(self):
        import digit_align as a

        self.assertEqual(a.panel()[:400], c.prompts()[:400])
        c.f.verify(a.panel())
        ids = a.shuffled()
        self.assertEqual(ids, a.shuffled())
        self.assertEqual(sorted(ids), list(range(400)))
        self.assertTrue(
            all(i // 100 == j // 100 and i // 2 != j // 2 for i, j in enumerate(ids))
        )
