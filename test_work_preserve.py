"""Verify separate tool and plain targets and timing of protected positions."""

import unittest

import torch

import gate_trial
import layer_reserve as z
import state_tools as st
import work_preserve as v


class CalculationGuard(unittest.TestCase):
    def test_four_positions(self):
        prefix = [500, 501]
        work = [1, 2, 3, 4, 5, 6, 7]
        positions = v.points([(prefix, work, [9])])
        for i, (context, label) in zip((0, 2, 4, 7), positions, strict=True):
            self.assertEqual(context, prefix + work[:i])
            self.assertEqual(label, [work[i] if i < 7 else v.s.END[0]])
        self.assertRaises(ValueError, v.points, [(prefix, [1, 2], [])])

    def test_targets_in_orthogonal_subspaces(self):
        inputs = torch.eye(10)
        tools, plain = inputs[:4], inputs[4:9]
        a = torch.arange(30.0).reshape(3, 10)
        x = v.solve(a, tools, plain, False)
        y = v.solve(a, tools * 2, plain * 3, True)
        torch.testing.assert_close(x[:, :4], a[:, :4] / (1 + v.RIDGE))
        self.assertFalse(x[:, 4:].count_nonzero())
        torch.testing.assert_close(y[:, :9], a[:, :9] / (1 + v.RIDGE))
        self.assertFalse(y[:, -1].count_nonzero())
        self.assertRaises(ValueError, v.solve, a, tools, plain * 0, True)
        self.assertRaises(ValueError, v.solve, a, tools, plain[:, :5], True)

    def test_deployment_files(self):
        self.assertEqual(tuple(map(len, v.examples())), (256, 64, 192))
        self.assertEqual(len(v.FILES), 3)
        for k in v.FILES:
            self.assertIn(k, gate_trial.FILES)
            self.assertEqual(st.adapter_files(k), (v.f.l.MODEL, v.f.path(k)))
            self.assertEqual(z.adapter_base(k), v.f.l.MODEL)
            self.assertIn(v.DONE, next(st.jobs("direct", (k,))).requires)
            self.assertIn(v.DONE, next(z.jobs((k,))).requires)

    def test_closing_margin(self):
        x = torch.zeros(64, 4, 2)
        x[:, 3, 1] = 1
        x[:, 1, 0] = -4.0
        self.assertEqual(
            v.summary(x), {"closed": [0, 0, 0, 64], "margin": [0.0, -4.0, 0.0]}
        )
        self.assertRaises(ValueError, v.summary, x[:-1])

    def test_aligned_stopping(self):
        def sample(values):
            return {
                "rows": [
                    {"uid": str(i), "length": n, "correct": ok}
                    for i, (n, ok, _) in enumerate(values)
                ],
                "calls": [(None, [(n, tag) for n, _, tag in values])],
            }

        a = sample([(50, True, "limit"), (40, True, "closed"), (30, False, "closed")])
        b = sample([(20, True, "closed"), (60, False, "closed"), (30, True, "closed")])
        self.assertEqual(
            v.stopping_changes(a, b),
            [
                (1, 1, "50", "20", 0, 1),
                (1, 0, "40", "60", 1, 0),
                (1, 0, "30", "30", 1, 0),
                (0, 0, "–", "–", 0, 0),
            ],
        )
        b["rows"][1]["uid"] = "other"
        self.assertRaises(ValueError, v.stopping_changes, a, b)

    def test_repair_distinguishes_restored_wins_from_new_ones(self):
        base = {1, 2, 3, 4, 5}
        parent = {1, 3, 6}
        edited = {1, 2, 4, 7}
        teacher = {1, 2, 6, 7}
        self.assertEqual(
            v.repair_counts(base, parent, edited, teacher), (3, 2, 1, 1, 2, 1, 4)
        )

    def test_weight_difference_preserves_unseen_components(self):
        import work_delta as delta

        # The final coordinate is absent from both fits.
        x = torch.eye(7)
        tools, plain = x[:3], x[3:6]
        a = torch.arange(14.0).reshape(2, -1)
        b = torch.ones(4, 2)
        guard = v.solve(a, tools, plain, False)
        replay = v.solve(a, tools, plain, True)
        args = ([(a, b)], [(guard, b)], [(replay, b)])
        values = {}
        for scale in (-1.0, 0.5, 1.0):
            pairs, _ = delta.change(*args, scale)
            values[scale] = pairs[0][0]
            torch.testing.assert_close(values[scale][:, :3], a[:, :3])
            torch.testing.assert_close(values[scale][:, -1], a[:, -1])
            self.assertTrue(torch.equal(pairs[0][1], b))
        torch.testing.assert_close((values[1.0] + values[-1.0]) / 2, a)
        torch.testing.assert_close((values[1.0] + a) / 2, values[0.5])
        self.assertLess((plain @ values[1.0].T).norm(), 0.03 * (plain @ a.T).norm())
        self.assertRaises(ValueError, delta.change, *args, 0.0)
        for k in delta.FILES:
            self.assertIn(delta.DONE, next(st.jobs("direct", (k,))).requires)
            self.assertIn(delta.DONE, next(z.jobs((k,))).requires)
