from unittest import TestCase, skipIf
from unittest.mock import patch

import rule_margin_trace as t
import rule_margin_trace_report as r

try:
    import torch
except ImportError:
    torch = None


class Trace(TestCase):
    @skipIf(torch is None, "requires torch")
    def test_weakest_token_and_new_competitor(self):
        batch = (
            torch.zeros(2, 4),
            (torch.tensor([0, 0, 1]), torch.tensor([2, 3, 3]), torch.tensor([1, 2, 2])),
        )
        ref, rows = t.frame(
            torch.tensor([[1.0, 3.0, 0.0], [0.0, 1.0, 3.0], [0.0, 3.0, 4.0]]), batch
        )
        self.assertEqual([x.tolist() for x in ref], [[0, 2], [0, 1]])
        self.assertEqual(rows, [[2.0, 2.0, 2.0, True], [1.0, 1.0, 1.0, True]])
        _, new = t.frame(
            torch.tensor([[1.0, 4.0, 5.0], [9.0, 1.0, 5.0], [3.0, 1.0, 3.0]]),
            batch,
            ref,
        )
        self.assertEqual(new, [[3.0, -1.0, -4.0, False], [2.0, 0.0, 0.0, False]])
        self.assertEqual(r.reasons([[2.0, True], [1.0, True]], new), [0, 1, 0, 1])
        self.assertRaises(
            ValueError, t.frame, torch.ones(3, 3), batch, (ref[0], torch.tensor([1, 1]))
        )

    def test_error_identity(self):
        base = [[3, True], [2, True]]
        end = [[4, 2, -1, False], [0, 0, 0, True]]
        singles = [
            [[5, 4, 4, True], [2, 2, 2, True]],
            [[3, 2, 2, True], [1, 1, 1, True]],
        ]
        result = r.breakdown(base, [1, 2], end, singles)
        self.assertEqual(result, [1.5, -1, -1, -1, -1.5, -3])
        self.assertEqual(sum(result[:-1]), result[-1])
        self.assertRaises(ValueError, r.breakdown, base, [1], end, singles)

    def test_each_loss_counted_once(self):
        base = [[4, True]] * 5 + [[0, False]]
        after = [
            [-1, -2, -3, False],
            [0, -2, -2, False],
            [3, 1, -4, False],
            [1, 0, 0, False],
            [3, 0, 0, True],
            [-2, -2, -2, False],
        ]
        self.assertEqual(r.reasons(base, after), [1] * 4)
        with patch.object(t.mix, "SIZES", {"a": 6}):
            self.assertEqual(t.margins({"a": after})["a"][4], [0, True])
            after[1][2] = 1
            self.assertRaises(ValueError, t.margins, {"a": after})

    def test_recovery_and_cost_have_separate_denominators(self):
        base = [[1, True], [2, True], [-1, False]]
        dropped = [[-1] * 3 + [False], [2] * 3 + [True], [-1] * 3 + [False]]
        reduced = [[-1] * 3 + [False], [-1] * 3 + [False], [2] * 3 + [True]]
        restored = [[1] * 3 + [True], [1] * 3 + [True], [-2] * 3 + [False]]
        self.assertEqual(
            r.site_table(base, reduced, dropped, restored)[:4], [1, 2, 1, 1]
        )
        self.assertEqual(
            r.overlap(base, reduced, [dropped, restored], [restored, dropped]),
            [2, 2, 1, 3, 1, "0.50"],
        )
        self.assertRaises(ValueError, r.overlap, base, reduced, [dropped], [])

    def test_arms_locked(self):
        self.assertEqual(t.job().requires, (t.s.DONE,))
        self.assertEqual(t.PATH, "slope-path")

    def test_action_loss_can_break_a_whole_route(self):
        panel = {k: [[1.0, True] for _ in range(n)] for k, n in t.mix.SIZES.items()}
        actions, routes = r.successes(panel)
        self.assertEqual((len(actions), len(routes)), (156, 60))
        panel["found"][1] = [-1.0, False]
        panel["reading"][1] = [-1.0, False]
        now, remaining = r.successes(panel)
        self.assertEqual(actions - now, {("reading", 1), ("found", 1)})
        self.assertEqual(routes - remaining, {("Card", 1)})
