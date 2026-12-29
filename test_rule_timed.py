"""Check that timing leaves prompts and the first free choice unchanged."""

import unittest

import campaign
import rule_timed as t


class Timed(unittest.TestCase):
    def test_all_modes_share_first_token_with_static_equivalent(self):
        groups = {
            "Fourth": [([1, 2], "Ann"), ([2, 1], "Bob")],
            "Requests": [([1, 2], "FACT X")],
        }
        inputs = []
        for n in (0, 3, 2, 1, 0):
            inputs.extend(
                [
                    f"MODE {n} 0.22 0.002 83072",
                    f"2 {11 if n > 1 else 9} 1 20416e6e",
                    "24 31 0 -",
                    "4 12 1 464143542058",
                ]
            )

        def parse(rows):
            return t.parse("\n".join(rows), groups)

        results = parse(inputs)
        self.assertEqual(results["10"]["scores"]["Fourth"], ["correct", "timeout"])
        self.assertEqual(results["10"]["scores"]["Requests"], ["correct"])
        self.assertEqual(results["00"]["tokens"], 30)
        wrong = inputs.copy()
        wrong[9] = wrong[1]
        self.assertRaises(ValueError, parse, wrong)
        wrong = inputs.copy()
        wrong[-3] = "3 9 1 57524f4e47"
        self.assertRaises(ValueError, parse, wrong)
        wrong = inputs.copy()
        wrong[2] = "20 31 0 -"
        self.assertRaises(ValueError, parse, wrong)

    def test_has_all_pinned_inputs_and_no_fourth_panel_outcome_dependency(self):
        tasks = list(campaign.plan())
        batch = t.job()
        self.assertEqual(tasks.count(batch), 1)
        self.assertLess(tasks.index(t.prepare()), tasks.index(batch))
        self.assertLess(tasks.index(t.q.prepare()), tasks.index(batch))
        self.assertIn(t.e.DONE, batch.requires)
        self.assertIn(t.q.INPUTS, batch.requires)
        self.assertTrue(all(t.q.marker(k, 24) not in batch.requires for k in t.q.FILES))

    def test_student_short_overlap_excludes_teacher_timeouts(self):
        from timed_report import overlap

        values = overlap({0, 1}, {0, 2, 3}, {0, 2, 4}, {0, 3, 4, 5})
        self.assertEqual(values[:9], [2, 3, 2, 1, 2, 2, 1, 1, 1])
        self.assertEqual(values[-2:], [1, 2])
        self.assertRaises(ValueError, overlap, {72}, set(), set(), set())
