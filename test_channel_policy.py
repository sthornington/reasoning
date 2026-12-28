"""Check conditional adapter interventions and the physical recipient."""

import unittest
from unittest.mock import patch

import torch

import channel_policy as c
import exchange_answers as e
import gate_trial as g
import state_tools as s
import work_repeat as repeat


class Transfer(unittest.TestCase):
    def test_reconstructs_a_missing_correlated_input(self):
        gen = torch.Generator().manual_seed(543)
        values = torch.randn(70, 12, generator=gen)
        values[:, 5] = values[:, 4] + values[:, 3]
        keep = torch.arange(12)[torch.arange(12) != 5]
        factors = torch.randn(8, 12, generator=gen)
        shared, fitted, shuffle = c.transfer(values[:50], factors, keep, 42)
        self.assertTrue(torch.equal(shared, factors[:, keep]))
        self.assertTrue(torch.equal(fitted.sort().values, shuffle.sort().values))
        self.assertFalse(torch.equal(fitted, shuffle))
        self.assertTrue(
            torch.equal(c.transfer(values[:50], factors, keep, 42)[2], shuffle)
        )
        ref = values[50:] @ factors.T
        err = [
            torch.linalg.vector_norm(ref - values[50:, keep] @ m.T)
            for m in [shared, fitted, shuffle]
        ]
        self.assertLess(err[1], err[0] * 0.2)
        self.assertLess(err[1], err[2])
        self.assertRaises(ValueError, c.transfer, values, factors, keep.flip(0), 15)

    def test_last_only_leaves_prior_positions_intact(self):
        gen = torch.Generator().manual_seed(42)
        x = torch.randn(2, 3, 7, generator=gen)
        a = torch.randn(8, 7, generator=gen)
        b = torch.randn(5, 8, generator=gen)
        y = torch.randn(2, 3, 5, generator=gen)
        orig = y.clone()
        pos = (torch.arange(2), torch.tensor([2, 1]))
        full = c.condition((a, b))(None, [x], y)
        last = c.condition((a, b), pos)(None, [x], y)
        torch.testing.assert_close(full, orig + 2 * ((x @ a.T) @ b.T))
        orig[pos] = full[pos]
        self.assertTrue(torch.equal(orig, last))
        self.assertFalse(torch.equal(last, y))

    def test_delivery(self):
        main = list(e.z.jobs(c.FILES))
        direct = list(s.jobs("direct", c.FILES))
        independent = {j.key: j for j in g.jobs()}
        answers = {j.key: j for j in e.jobs()}
        for k, m, t, r in zip(
            c.FILES, main, direct, repeat.trials(c.FILES), strict=True
        ):
            self.assertIn(c.DONE, m.requires)
            self.assertIn(c.DONE, t.requires)
            self.assertIn(c.DONE, answers["exchange-answer-" + k].requires)
            self.assertIn(t.marker, independent["independent-direct-" + k].requires)
            self.assertIn(m.marker, r.requires)
            self.assertEqual(s.adapter_files(k), (c.t.path(c.BASE), c.path(k)))
            self.assertEqual(e.z.adapter_base(k), c.t.path(c.BASE))
            with patch.object(c, "checked", return_value={"sha256": "test"}):
                self.assertEqual(e.z.adapter_info(k)[0], c.path(k))

    def test_retention_counts_new_and_lost_teacher_successes(self):
        import channel_policy_report as r

        self.assertEqual(
            r.retention({1, 2, 3, 4}, {1, 2, 5}, {2, 3, 6}), [4, 2, 2, 1, 1, 2]
        )
        self.assertEqual(
            r.scores(
                {
                    "first": {
                        ("a", "wrong", True),
                        ("a", "mismatch", False),
                        ("a", "measurement", False),
                    },
                    "minimal": {("a", "wrong", True)},
                    "reading": set(),
                }
            ),
            [2, 1, 1, 0, 1, 0],
        )

    def test_database_conditions_keep_unobserved_requests_separate(self):
        import channel_policy_report as r

        scores = {
            "first": {
                ("a", "neither", True),
                ("a", "wrong", True),
                ("a", "wrong", False),
                ("a", "card", True),
            },
            "minimal": {("a", "wrong", False)},
        }
        self.assertEqual(r.database_calls(scores), [1, 2, 0, 0, 1, 0])
