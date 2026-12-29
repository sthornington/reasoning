"""Check centered hidden targets and that independent evaluations stay sealed."""

import unittest
from unittest.mock import patch

import torch

import campaign
import channel_finish
import rule_center as a
import rule_quartet as q


class PairedProjection(unittest.TestCase):
    def test_scale_cancels_before_subtracting_opposite(self):
        links = [(0, 2), (1, 3), (2, 0), (3, 1)]
        s = torch.tensor([1.0, 2.0, 3.0, 4.0])
        raw = torch.tensor([[3.0, 4.0], [5.0, 4.0], [0.0, 4.0], [-2.0, 4.0]])
        x = raw * s[:, None]
        ids, out = a.targets(x, s, links)
        self.assertEqual(ids.tolist(), [0, 1, 2, 3])
        torch.testing.assert_close(
            out[a.CENTER] / s[:, None],
            torch.tensor([[5.0, 0.0], [5.0, 0.0], [-5.0, 0.0], [-5.0, 0.0]]),
        )
        torch.testing.assert_close(
            out[a.COMMON] / s[:, None], torch.tensor([[3.0, 8.0]] * 4)
        )
        torch.testing.assert_close(out[a.SELF], x * 2)
        torch.testing.assert_close(out[a.OPEN], out[a.CENTER])
        self.assertRaises(ValueError, a.targets, x, s, links[:-1])
        self.assertRaises(ValueError, a.targets, x, s, [(0, 1), (1, 0)])
        self.assertRaises(ValueError, a.targets, x, -s, links)

    def test_anchor_and_after_prefix_have_fixed_targets(self):
        gen = torch.Generator().manual_seed(73)
        x, after, anchor = [torch.randn((8, 13), generator=gen) for _ in range(3)]
        w = torch.randn((6, 13), generator=gen)
        calls = []

        def fit(inputs, weights, wanted):
            calls.append((inputs, weights, wanted))
            return weights

        links = [(i, i ^ 2) for i in range(8)]
        with patch.object(a.r.cp.d.r, "fit", side_effect=fit):
            a.solve(x, after, anchor, w, torch.ones(8), links)
        self.assertEqual([len(v[0]) for v in calls], [24, 16])
        for inputs, weights, wanted in calls:
            torch.testing.assert_close(inputs[8:] @ weights.T, wanted[8:])
        result, _, _ = a.solve(x, after, anchor, w, torch.ones(8), links)
        self.assertEqual(set(result), set(a.FILES))
        self.assertLess(
            torch.linalg.norm(after @ (result[a.CENTER] - w).T),
            torch.linalg.norm(after @ (result[a.OPEN] - w).T),
        )

    def test_held_out_names_and_export_dependencies(self):
        def groups(cases):
            return {
                frozenset(a.f.names.roles(z.prompt))
                for z in cases
                if z.domain == "logic"
            }

        excluded = set()
        for bench in a.m.PANELS.values():
            excluded.update(groups(bench.questions()))
        for cases in a.r.validate_cases().values():
            excluded.update(groups(cases))
        self.assertEqual(len(q.questions()), 144)
        self.assertEqual(len(groups(q.questions()) - excluded), 12)
        self.assertRaises(ValueError, q.verified, {"direct": []})
        self.assertRaises(ValueError, q.job, "teacher", 24)
        tasks = list(campaign.plan())
        self.assertEqual(len({t.marker for t in tasks}), len(tasks))
        self.assertLess(tasks.index(a.job()), tasks.index(q.prepare()))
        for k in a.FILES:
            self.assertEqual(a.t.receipt(k), a.DONE)
            self.assertIn(a.DONE, q.s.direct.job(k).requires)
            self.assertLess(tasks.index(a.job()), tasks.index(q.s.direct.job(k)))
        for k in q.FILES:
            long = q.job(k, 768)
            self.assertIn(a.DONE, long.requires)
            self.assertIn(q.INPUTS, long.requires)
            self.assertLess(tasks.index(q.prepare()), tasks.index(long))
            if k != "teacher":
                self.assertIn(q.marker("teacher", 768), long.requires)
                self.assertIn(q.marker(k, 24), long.requires)

    def test_first_action_difference_has_one_cause(self):
        data = [("a", 4, True), ("a", 5, True), ("b", 4, True), ("c", 4, True)]
        actions = [{"actions": [["facts", "a", 4]]}] * 4
        replay = [("a", "facts right", i == 0) for i in range(4)]
        with patch.object(
            channel_finish.replay.g.e,
            "parse",
            side_effect=lambda v, *args: ("facts" if v != "c" else "web", v),
        ):
            self.assertEqual(
                channel_finish.compare_actions(data, replay, actions), [1, 1, 1, 1]
            )
            self.assertRaises(
                ValueError, channel_finish.compare_actions, data, replay[::-1], actions
            )
