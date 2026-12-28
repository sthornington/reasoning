"""Check order-only contrasts, supervisory actions, ranking and exported file routing."""

import unittest
from unittest.mock import patch

import card_order_fit as f
import layer_reserve
import state_tools as st


class OrderTraining(unittest.TestCase):
    def test_same_targets_and_control(self):
        self.assertFalse(set(f.e.task.TOPICS) & set(f.t.book.TOPICS))
        a, b = f.training(), f.training(True)
        self.assertEqual(a, f.training())
        self.assertEqual(len(a), 24)
        for x, y in zip(a, b, strict=True):
            self.assertEqual(len(x), 8)
            self.assertEqual([i for i in range(8) if x[i] != y[i]], [0, 4])
            for i, (left, right) in enumerate(zip(x, y, strict=True)):
                self.assertEqual(left["system"], right["system"])
                self.assertEqual(left["gold"], right["gold"])
                self.assertCountEqual(
                    left["user"].splitlines(), right["user"].splitlines()
                )
                self.assertIn(
                    left["gold"].split()[0],
                    ("YES", "NO")
                    if i in (0, 1, 3, 7)
                    else (("WEB",) if i in (4, 6) else ("FACT",)),
                )

    def test_pairs(self):
        for name in f.LAYOUTS:
            prompts = f.panel(name)
            self.assertEqual(len(prompts), 24)
            for (a, x), (b, y) in zip(prompts[::2], prompts[1::2], strict=True):
                self.assertEqual(a, b)
                self.assertNotEqual(x, y)
                self.assertCountEqual(x.splitlines(), y.splitlines())
        self.assertFalse(set(f.panel("changed")) & set(f.panel("reverse")))

    def test_order_gap(self):
        import torch

        logits = torch.zeros(24, 6)
        logits[1::2, :2] = 3
        logits[::2, 2:4] = 1
        with patch.object(f.h, "WEB", (2, 3)):
            self.assertEqual(f.gaps(logits, [0, 1]), [4.0] * 12)
            self.assertEqual(f.gaps(logits.flip(0), [0, 1]), [-4.0] * 12)
            self.assertRaises(ValueError, f.gaps, logits, [0, 2])
            self.assertRaises(ValueError, f.gaps, logits[1:], [0, 1])

    def test_exports(self):
        for kind, base in (("intact", f.l.MODEL), ("cut", f.l.cut.path(f.l.DONOR))):
            self.assertEqual(len(f.arms(kind)), 3)
            for key in f.arms(kind):
                self.assertEqual(st.adapter_files(key), (base, f.path(key)))
                self.assertEqual(layer_reserve.adapter_base(key), base)
                self.assertEqual(f.family(key), kind)
        self.assertRaises(ValueError, f.path, "unregistered")

    def test_matched_changes(self):
        import card_order_report as report

        a = report.collapse({"changed": [4.0] * 12, "reverse": [-2.0] * 12})
        self.assertEqual(a, [1.0] * 12)
        self.assertEqual(
            report.contrast(a, [0.0] * 12), ("+1.000", 12, "+1.000 to +1.000")
        )
        self.assertEqual(report.contrast(a, a), ("+0.000", 0, "+0.000 to +0.000"))
        self.assertRaises(ValueError, report.contrast, a[:-1], a[:-1])

    def test_exhibits_are_resampled_as_units(self):
        import card_order_report as report

        groups = [{i, i + 12} for i in range(12)]
        base = set(range(12))
        self.assertEqual(
            report.breakdown(groups, base, set(range(24))),
            ("+50.000", "+50.000 to +50.000", 12, 0),
        )
        swapped = base - {1, 2} | {13, 15}
        self.assertEqual(report.breakdown(groups, base, swapped)[2:], (1, 1))
        self.assertRaises(ValueError, report.breakdown, groups, base, {24})
        self.assertRaises(ValueError, report.breakdown, groups[:-1], base, base)
        self.assertRaises(
            ValueError, report.breakdown, groups[:-1] + [groups[0]], base, base
        )

    def test_grounded_with_extra_calls(self):
        import card_order_report as report

        t = f.t
        cat = f.read(t.x.h.SNAPSHOT)
        rows = []
        for q in t.panel():
            answer = f"{t.e.target(q, cat)} {q['card']} {cat[q['month']]['magnitude']}"
            commands = [["facts", q["name"], 3], ["web", q["month"], 3]]
            if q["need"] == "both":
                commands.reverse()
            if q["need"] == "read":
                commands = []
            rows.append(
                {"uid": q["uid"], "actions": [*commands, ["answer", answer, 10]]}
            )
        expected = t.score(rows, "direct", cat)
        values = report.outcomes(rows, expected)
        # Only the 24 "present" cases need a single lookup. The 48 other
        # tool cases have both calls in reverse order.
        self.assertEqual(list(map(len, values)), [72, 24, 0, 24])
        self.assertRaises(ValueError, report.outcomes, rows[::-1], expected)

    def test_return_to_cut(self):
        import torch

        import card_order_cut as cut
        import card_order_report as report

        ids = [torch.tensor([0, 2, 3])]
        donor = [(torch.tensor([[1.0, 2.0, 3.0]]), torch.ones(4, 1))]
        lifted = [(torch.tensor([[1.0, 0.0, 2.0, 3.0]]), donor[0][1])]
        refit = [(torch.tensor([[1.0, 3.0, 6.0, 3.0]]), donor[0][1])]
        rows, fraction = cut.gather(donor, lifted, refit, ids, [0])
        self.assertAlmostEqual(fraction, 16 / 25)
        self.assertTrue(torch.equal(rows[0][0], torch.tensor([[1.0, 6.0, 3.0]])))
        self.assertRaises(ValueError, cut.gather, donor, lifted, refit, ids, [])
        self.assertRaises(
            ValueError, cut.gather, donor, lifted, refit, [ids[0].flip(0)], [0]
        )
        self.assertEqual(report.pair_counts({1, 2, 3}, {2, 4}), "2 / 1 / 1")
        for k in f.RETURNED:
            self.assertEqual(st.adapter_files(k), (f.l.cut.path(f.l.DONOR), f.path(k)))
            self.assertEqual(f.receipt(k), cut.DONE)
            self.assertIn(cut.DONE, next(st.jobs("direct", (k,))).requires)
            self.assertIn(cut.DONE, next(layer_reserve.jobs((k,))).requires)
